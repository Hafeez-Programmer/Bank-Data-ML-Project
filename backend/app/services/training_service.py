"""Raw dataset upload, automatic train/test splitting, model training, and versioning service."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import HTTPException
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import (
    MODEL_PATHS,
    RAW_DATA_DIR,
    SAVED_MODELS_DIR,
    TEST_DATA_DIR,
    TRAIN_DATA_DIR,
    UPLOAD_DATA_DIR,
    VERSION_HISTORY_PATH,
)
from app.db.database import SessionLocal
from app.db.repository import (
    clear_all_db_records,
    clear_dataset_runs,
    get_history_for_dataset,
    get_versions_for_dataset,
    next_version_label,
    save_evaluation_run,
)
from app.services.inference_service import (
    FRAUD_CAT_FEATURES,
    FRAUD_NUM_FEATURES,
    Fraud1DCNN,
    _parse_emp_length,
    _read_clean_csv,
    build_db_test_records,
    build_fraud_preprocessor,
    build_supervised_prediction_summary,
    build_supervised_preview_rows,
    load_fraud_features,
    model_registry,
    predict_fraud_probs,
)
from app.services.metrics_service import compute_binary_metrics
from ml_pipeline.train_fraud_cnn import derive_unusual_pattern_labels
from sqlalchemy.orm import Session

RANDOM_STATE = 42


def get_versions(dataset_id: str, db: Session | None = None) -> list[dict[str, Any]]:
    """Return all recorded training versions (v1, v2, ...) for a dataset from SQLite."""
    if db is not None:
        return get_versions_for_dataset(db, dataset_id)
    with SessionLocal() as session:
        return get_versions_for_dataset(session, dataset_id)


def get_history(dataset_id: str, db: Session | None = None) -> list[dict[str, Any]]:
    """Return all training and prediction runs for a dataset from SQLite."""
    if db is not None:
        return get_history_for_dataset(db, dataset_id)
    with SessionLocal() as session:
        return get_history_for_dataset(session, dataset_id)


def clear_versions(dataset_id: str, db: Session | None = None) -> None:
    """Clear recorded SQLite history for a dataset."""
    if db is not None:
        clear_dataset_runs(db, dataset_id)
        return
    with SessionLocal() as session:
        clear_dataset_runs(session, dataset_id)


def reset_all_datasets_and_versions(db: Session | None = None) -> None:
    """Delete all uploaded/split CSV datasets and clear all SQLite records."""
    for folder in (RAW_DATA_DIR, TRAIN_DATA_DIR, TEST_DATA_DIR, UPLOAD_DATA_DIR):
        if folder.exists():
            for csv_file in folder.glob("*.csv"):
                csv_file.unlink(missing_ok=True)
    if VERSION_HISTORY_PATH.exists():
        VERSION_HISTORY_PATH.unlink(missing_ok=True)
    if db is not None:
        clear_all_db_records(db)
        return
    with SessionLocal() as session:
        clear_all_db_records(session)


def _next_version_label(dataset_id: str, db: Session) -> str:
    return next_version_label(db, dataset_id)


def _train_clustering_from_raw(
    df_raw: pd.DataFrame,
    version: str,
    raw_name: str,
    test_size: float,
    start: float,
) -> dict[str, Any]:
    required = {"home_ownership", "loan_amnt", "int_rate", "annual_inc", "term"}
    missing = required - set(df_raw.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns for clustering: {sorted(missing)}",
        )

    df = df_raw.copy()
    df["home_ownership"] = df["home_ownership"].astype(str).str.strip().str.upper()
    has_status = "loan_status" in df.columns
    df["loan_status"] = df["loan_status"].astype(str).str.strip() if has_status else ""
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    for col in ("loan_amnt", "int_rate", "annual_inc"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["mortgage_two_installments_pending"] = (
        (df["home_ownership"] == "MORTGAGE") & (df["loan_status"] == "Charged Off")
    ).astype(int)

    if len(df) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 valid rows to split and train.")

    stratify_arg = df["mortgage_two_installments_pending"] if df["mortgage_two_installments_pending"].nunique() > 1 else None
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify_arg
    )

    TRAIN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_file = f"loan_data_unsupervised_{version}_train.csv"
    test_file = f"loan_data_unsupervised_{version}_test.csv"
    train_df.to_csv(TRAIN_DATA_DIR / train_file, index=False)
    test_df.to_csv(TEST_DATA_DIR / test_file, index=False)

    feature_cols = [
        "home_ownership",
        "loan_amnt",
        "int_rate",
        "annual_inc",
        "term_months",
        "mortgage_two_installments_pending",
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                ["home_ownership"],
            ),
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                ["loan_amnt", "int_rate", "annual_inc", "term_months", "mortgage_two_installments_pending"],
            ),
        ]
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("kmeans", KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10))])

    X_train = train_df[feature_cols]
    y_train = train_df["mortgage_two_installments_pending"].to_numpy()
    raw_train = pipeline.fit_predict(X_train)
    flip = has_status and accuracy_score(y_train, 1 - raw_train) > accuracy_score(y_train, raw_train)
    y_train_pred = (1 - raw_train) if flip else raw_train
    train_acc = round(float(accuracy_score(y_train, y_train_pred)), 4)

    X_test = test_df[feature_cols]
    y_test = test_df["mortgage_two_installments_pending"].to_numpy()
    raw_test = pipeline.predict(X_test)
    y_test_pred = (1 - raw_test) if flip else raw_test

    X_test_trans = pipeline.named_steps["preprocessor"].transform(X_test)
    distances = pipeline.named_steps["kmeans"].transform(X_test_trans)
    sorted_dist = np.sort(distances, axis=1)
    confidences = 1.0 - (sorted_dist[:, 0] / (sorted_dist[:, 0] + sorted_dist[:, 1] + 1e-8))

    sample_n = min(10_000, len(test_df))
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(test_df), size=sample_n, replace=False)
    sil = (
        float(silhouette_score(X_test_trans[sample_idx], y_test_pred[sample_idx]))
        if len(np.unique(y_test_pred[sample_idx])) > 1
        else 0.0
    )

    metrics, matrix = compute_binary_metrics(y_test, y_test_pred)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATHS["loan_clustering"])
    model_registry.kmeans_pipeline = pipeline

    test_df = test_df.copy()
    test_df["assigned_cluster"] = y_test_pred
    total_test = len(test_df)

    cluster_meta = [
        (0, "General Home Ownership (RENT / OWN / Paid)", "#2563eb"),
        (1, "Mortgage + 2 Installments Pending", "#0d9488"),
    ]
    cluster_counts = []
    for cid, label, color in cluster_meta:
        sub = test_df[test_df["assigned_cluster"] == cid]
        cnt = int(len(sub))
        avg_amt = float(sub["loan_amnt"].mean()) if cnt > 0 and sub["loan_amnt"].notna().any() else 0.0
        flags = int(sub["mortgage_two_installments_pending"].sum())
        cluster_counts.append(
            {
                "cluster": f"Cluster {cid}",
                "label": label,
                "count": cnt,
                "percentage": round((cnt / total_test) * 100, 1) if total_test else 0.0,
                "avg_loan_amount": round(avg_amt, 2),
                "pending_2yr_flags": flags,
                "color": color,
            }
        )

    ct = pd.crosstab(test_df["home_ownership"], test_df["assigned_cluster"])
    segment_profiles = [
        {"ownership": str(ownership), "cluster0": int(row.get(0, 0)), "cluster1": int(row.get(1, 0))}
        for ownership, row in ct.iterrows()
    ]

    preview_rows = []
    for idx in range(min(50, total_test)):
        r = test_df.iloc[idx]
        pred_c = int(y_test_pred[idx])
        is_flagged = int(r["mortgage_two_installments_pending"]) == 1
        amt = r["loan_amnt"]
        preview_rows.append(
            {
                "row_id": idx + 1,
                "actual": int(y_test[idx]),
                "predicted": pred_c,
                "label": f"Cluster {pred_c}",
                "confidence": round(float(confidences[idx]), 2),
                "home_ownership": str(r["home_ownership"]),
                "amount": f"${amt:,.0f}" if pd.notna(amt) else "N/A",
                "flag": "2yr Pending" if is_flagged else "Normal",
            }
        )

    db_records = build_db_test_records(
        test_df,
        y_test_pred,
        confidences,
        label_fn=lambda c: f"Cluster {c}",
        y_actual=y_test if has_status else None,
    )

    return {
        "dataset_name": "loan_data_unsupervised",
        "model_used": "K-Means Clustering (2 Clusters)",
        "task_type": "clustering",
        "evaluated_file": test_file,
        "is_simulated": False,
        "version": version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_file": raw_name,
        "train_file": train_file,
        "test_file": test_file,
        "train_rows": int(len(train_df)),
        "test_rows": int(total_test),
        "train_accuracy": train_acc,
        "summary": {
            "total_test_records": int(total_test),
            "feature_count": len(feature_cols),
            "processing_time_ms": int((time.perf_counter() - start) * 1000),
        },
        "metrics": metrics,
        "confusion_matrix": matrix,
        "silhouette_score": round(sil, 4),
        "flagged_pending_installments_2yr": int(test_df["mortgage_two_installments_pending"].sum()),
        "cluster_counts": cluster_counts,
        "segment_profiles": segment_profiles,
        "predictions_preview": preview_rows,
        "_test_records": db_records,
    }


def _split_supervised_version_fold(
    df: pd.DataFrame,
    version: str,
    test_size: float,
    has_target: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select a disjoint test fold for each version (v1, v2, ...) of the same dataset."""
    try:
        version_idx = max(0, int(version.lstrip("v")) - 1)
    except ValueError:
        version_idx = 0

    n_splits = max(2, int(round(1.0 / test_size)))
    fold_idx = version_idx % n_splits
    cycle_idx = version_idx // n_splits
    split_seed = RANDOM_STATE + cycle_idx

    if len(df) >= n_splits:
        use_stratified = (
            has_target
            and df["approved_status"].nunique() > 1
            and int(df["approved_status"].value_counts().min()) >= n_splits
        )
        splitter = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
            if use_stratified
            else KFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
        )
        splits = list(splitter.split(df, df["approved_status"] if use_stratified else None))
        train_idx, test_idx = splits[fold_idx]
        return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

    stratify_arg = (
        df["approved_status"]
        if has_target and df["approved_status"].nunique() > 1
        else None
    )
    return train_test_split(
        df, test_size=test_size, random_state=RANDOM_STATE + version_idx, stratify=stratify_arg
    )


def _train_supervised_from_raw(
    df_raw: pd.DataFrame,
    version: str,
    raw_name: str,
    test_size: float,
    start: float,
) -> dict[str, Any]:
    required_features = {"home_ownership", "loan_amnt", "int_rate", "annual_inc", "term", "emp_length"}
    missing = required_features - set(df_raw.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns for Decision Tree: {sorted(missing)}",
        )

    df = df_raw.copy()
    df["home_ownership"] = df["home_ownership"].astype(str).str.strip().str.upper()
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    df["emp_length_years"] = _parse_emp_length(df["emp_length"])
    for col in ("loan_amnt", "int_rate", "annual_inc"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    has_target = "approved_status" in df.columns
    if has_target:
        df["approved_status"] = pd.to_numeric(df["approved_status"], errors="coerce")
        df = df.dropna(subset=["approved_status"]).copy()
        df["approved_status"] = df["approved_status"].astype(int)

    if len(df) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 valid rows to split and process.")

    feature_cols = ["emp_length_years", "annual_inc", "loan_amnt", "int_rate", "term_months", "home_ownership"]

    if not has_target:
        if model_registry.dt_pipeline is None and MODEL_PATHS["loan_supervised"].exists():
            model_registry.dt_pipeline = joblib.load(MODEL_PATHS["loan_supervised"])
        if model_registry.dt_pipeline is None:
            raise HTTPException(
                status_code=400,
                detail="Missing 'approved_status' column and no saved Decision Tree model exists yet to run inference.",
            )

    train_df, test_df = _split_supervised_version_fold(df, version, test_size, has_target)

    TRAIN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_file = f"loan_data_supervised_{version}_train.csv"
    test_file = f"loan_data_supervised_{version}_test.csv"
    train_df.to_csv(TRAIN_DATA_DIR / train_file, index=False)
    test_df.to_csv(TEST_DATA_DIR / test_file, index=False)

    if has_target:
        numeric_features = ["emp_length_years", "annual_inc", "loan_amnt", "int_rate", "term_months"]
        categorical_features = ["home_ownership"]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
            ]
        )
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", DecisionTreeClassifier(max_depth=15, min_samples_leaf=20, random_state=RANDOM_STATE)),
            ]
        )

        X_train, y_train = train_df[feature_cols], train_df["approved_status"].to_numpy()
        X_test, y_test = test_df[feature_cols], test_df["approved_status"].to_numpy()
        pipeline.fit(X_train, y_train)

        train_acc = round(float(accuracy_score(y_train, pipeline.predict(X_train))), 4)
        y_test_pred = pipeline.predict(X_test)
        y_test_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics, matrix = compute_binary_metrics(y_test, y_test_pred)
        metrics_source = "uploaded_csv"

        SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, MODEL_PATHS["loan_supervised"])
        with open(MODEL_PATHS["loan_supervised_metrics"], "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dataset_path": raw_name,
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                    "train_accuracy": train_acc,
                    "metrics": metrics,
                    "confusion_matrix": matrix,
                },
                fh,
                indent=2,
            )
        model_registry.dt_pipeline = pipeline
    else:
        pipeline = model_registry.dt_pipeline
        X_test = test_df[feature_cols]
        y_test = None
        y_test_pred = pipeline.predict(X_test)
        y_test_prob = pipeline.predict_proba(X_test)[:, 1]

        train_acc, metrics, matrix, metrics_source = None, None, None, None
        metrics_path = MODEL_PATHS["loan_supervised_metrics"]
        if metrics_path.exists():
            try:
                with open(metrics_path, "r", encoding="utf-8") as fh:
                    saved = json.load(fh)
                train_acc = saved.get("train_accuracy")
                metrics = saved.get("metrics")
                matrix = saved.get("confusion_matrix")
                metrics_source = "saved_training_benchmark"
            except Exception:
                pass

    total_test = len(test_df)
    preview_rows = build_supervised_preview_rows(test_df, y_test_pred, y_test_prob, y_actual=y_test)
    prediction_summary = build_supervised_prediction_summary(test_df, y_test_pred, y_test_prob)
    confidences = np.where(np.asarray(y_test_pred, dtype=int) == 1, y_test_prob, 1.0 - y_test_prob)
    db_records = build_db_test_records(
        test_df,
        y_test_pred,
        confidences,
        label_fn=lambda p: "Approved" if p == 1 else "Non-Approved",
        y_actual=y_test,
    )

    return {
        "dataset_name": "loan_data_supervised",
        "model_used": "Decision Tree Classifier",
        "task_type": "classification",
        "evaluated_file": test_file,
        "is_simulated": False,
        "version": version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_file": raw_name,
        "train_file": train_file,
        "test_file": test_file,
        "train_rows": int(len(train_df)),
        "test_rows": int(total_test),
        "train_accuracy": train_acc,
        "metrics_source": metrics_source,
        "prediction_summary": prediction_summary,
        "summary": {
            "total_test_records": int(total_test),
            "feature_count": len(feature_cols),
            "processing_time_ms": int((time.perf_counter() - start) * 1000),
        },
        "metrics": metrics,
        "confusion_matrix": matrix,
        "predictions_preview": preview_rows,
        "_test_records": db_records,
    }


def _train_fraud_from_raw(
    raw_path: Path,
    version: str,
    raw_name: str,
    test_size: float,
    start: float,
) -> dict[str, Any]:
    try:
        df = load_fraud_features(raw_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse fraud dataset: {exc}") from exc

    if len(df) < 20:
        raise HTTPException(status_code=400, detail="Need at least 20 valid rows to split and train 1D-CNN.")

    target_col = next((c for c in ("is_fraud", "fraud_label", "Class", "class") if c in df.columns), None)
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=RANDOM_STATE)

    if target_col is not None:
        y_all = df[target_col].to_numpy(dtype=np.int64)
    else:
        y_all, _ = derive_unusual_pattern_labels(df, train_idx)
        df["is_fraud"] = y_all

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    TRAIN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_file = f"credit_card_fraud_detection_{version}_train.csv"
    test_file = f"credit_card_fraud_detection_{version}_test.csv"
    train_df.to_csv(TRAIN_DATA_DIR / train_file, index=False)
    test_df.to_csv(TEST_DATA_DIR / test_file, index=False)

    feature_cols = FRAUD_NUM_FEATURES + FRAUD_CAT_FEATURES
    preprocessor = build_fraud_preprocessor()
    X_train = preprocessor.fit_transform(train_df[feature_cols]).astype(np.float32)
    X_test = preprocessor.transform(test_df[feature_cols]).astype(np.float32)
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    device = model_registry.device
    num_features = X_train.shape[1]
    model = Fraud1DCNN(num_features=num_features).to(device)
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    pos_weight = torch.tensor([min(10.0, neg_count / pos_count)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=512,
        shuffle=True,
    )
    model.train()
    for _epoch in range(5):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    train_probs = predict_fraud_probs(model, X_train, batch_size=2048, device=device)
    test_probs = predict_fraud_probs(model, X_test, batch_size=2048, device=device)
    threshold = 0.5
    y_train_pred = (train_probs >= threshold).astype(int)
    y_test_pred = (test_probs >= threshold).astype(int)

    train_acc = round(float(accuracy_score(y_train, y_train_pred)), 4)
    metrics, matrix = compute_binary_metrics(y_test, y_test_pred)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "num_features": num_features,
        "threshold": threshold,
        "numeric_features": FRAUD_NUM_FEATURES,
        "categorical_features": FRAUD_CAT_FEATURES,
    }
    torch.save(checkpoint, MODEL_PATHS["fraud_cnn"])
    joblib.dump(preprocessor, MODEL_PATHS["fraud_cnn_preprocessor"])
    model_registry.fraud_model = model
    model_registry.fraud_checkpoint = checkpoint
    model_registry.fraud_preprocessor = preprocessor

    total_test = len(test_df)
    preview_rows = []
    for idx in range(min(50, total_test)):
        r = test_df.iloc[idx]
        pred_val = int(y_test_pred[idx])
        prob_val = float(test_probs[idx])
        conf = prob_val if pred_val == 1 else 1.0 - prob_val
        amt = r.get("transaction_amount", 0.0)
        preview_rows.append(
            {
                "row_id": idx + 1,
                "actual": int(y_test[idx]),
                "predicted": pred_val,
                "label": "Fraud" if pred_val == 1 else "Legitimate",
                "confidence": round(conf, 2),
                "amount": f"${float(amt):,.2f}" if pd.notna(amt) else "N/A",
            }
        )

    fraud_confidences = np.where(y_test_pred == 1, test_probs, 1.0 - test_probs)
    db_records = build_db_test_records(
        test_df,
        y_test_pred,
        fraud_confidences,
        label_fn=lambda p: "Fraud" if p == 1 else "Legitimate",
        y_actual=y_test,
    )

    return {
        "dataset_name": "credit_card_fraud_detection",
        "model_used": "1D-CNN (PyTorch Fraud Detector)",
        "task_type": "classification",
        "evaluated_file": test_file,
        "is_simulated": False,
        "version": version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_file": raw_name,
        "train_file": train_file,
        "test_file": test_file,
        "train_rows": int(len(train_df)),
        "test_rows": int(total_test),
        "train_accuracy": train_acc,
        "summary": {
            "total_test_records": int(total_test),
            "feature_count": int(num_features),
            "processing_time_ms": int((time.perf_counter() - start) * 1000),
        },
        "metrics": metrics,
        "confusion_matrix": matrix,
        "predictions_preview": preview_rows,
        "_test_records": db_records,
    }


def train_from_raw_upload(
    dataset_id: str,
    file_bytes: bytes,
    filename: str,
    test_size: float = 0.2,
    db: Session | None = None,
) -> dict[str, Any]:
    """Save raw upload to data/raw/, split into data/train/ & data/test/, train model, and store in SQLite."""
    if dataset_id not in ("loan_data_unsupervised", "loan_data_supervised", "credit_card_fraud_detection"):
        raise HTTPException(status_code=400, detail=f"Unsupported dataset_id: {dataset_id}")

    if db is None:
        with SessionLocal() as session:
            return train_from_raw_upload(
                dataset_id, file_bytes, filename, test_size=test_size, db=session
            )

    start = time.perf_counter()
    version = _next_version_label(dataset_id, db)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    raw_filename = f"{dataset_id}_{version}_{safe_name}"
    raw_path = RAW_DATA_DIR / raw_filename
    raw_path.write_bytes(file_bytes)

    if dataset_id == "loan_data_unsupervised":
        df_raw = _read_clean_csv(file_bytes)
        result = _train_clustering_from_raw(df_raw, version, raw_filename, test_size, start)
    elif dataset_id == "loan_data_supervised":
        df_raw = _read_clean_csv(file_bytes)
        result = _train_supervised_from_raw(df_raw, version, raw_filename, test_size, start)
    else:
        result = _train_fraud_from_raw(raw_path, version, raw_filename, test_size, start)

    test_records = result.pop("_test_records", None)
    total_rows = int((result.get("train_rows") or 0) + (result.get("test_rows") or 0))
    saved_run = save_evaluation_run(
        db,
        upload_type="train",
        original_filename=safe_name,
        stored_filename=raw_filename,
        file_path=raw_path,
        file_size_bytes=len(file_bytes),
        row_count=total_rows,
        payload=result,
        test_records=test_records,
    )
    versions_snapshot = get_versions_for_dataset(db, dataset_id)
    return {**saved_run, "versions": versions_snapshot}
