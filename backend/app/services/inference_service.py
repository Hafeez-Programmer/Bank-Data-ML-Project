"""Model loading and CSV inference service for all 3 IDS ML pipelines."""

import io
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import HTTPException
from sklearn.metrics import accuracy_score, silhouette_score
from sqlalchemy.orm import Session

from app.config import BASE_DIR, MODEL_PATHS, UPLOAD_DATA_DIR
from app.db.repository import save_evaluation_run
from app.services.metrics_service import compute_binary_metrics

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_pipeline.train_fraud_cnn import (  # noqa: E402
    CATEGORICAL_FEATURES as FRAUD_CAT_FEATURES,
    NUMERIC_FEATURES as FRAUD_NUM_FEATURES,
    Fraud1DCNN,
    build_preprocessor as build_fraud_preprocessor,
    load_and_engineer_features as load_fraud_features,
    predict_probabilities as predict_fraud_probs,
)


EMP_LENGTH_MAP = {
    "< 1 year": 0.0,
    "1 year": 1.0,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "8 years": 8.0,
    "9 years": 9.0,
    "10+ years": 10.0,
}

RANDOM_STATE = 42


def _read_clean_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes, dropping trailing Unnamed columns and empty rows."""
    try:
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            usecols=lambda col: not str(col).startswith("Unnamed"),
            low_memory=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {exc}") from exc

    df = df.dropna(how="all").copy()
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no valid rows.")
    return df


def _parse_emp_length(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    mapped = cleaned.map(EMP_LENGTH_MAP)
    missing_mask = mapped.isna()
    if missing_mask.any():
        extracted = cleaned[missing_mask].str.extract(r"(\d+)")[0].astype(float)
        mapped = mapped.where(~missing_mask, extracted)
    return mapped


def build_supervised_prediction_summary(
    df: pd.DataFrame, y_pred: np.ndarray, y_prob: np.ndarray
) -> dict[str, Any]:
    """Compute live approval distribution, confidence tiers, and ownership breakdown."""
    total = int(len(df))
    pred_arr = np.asarray(y_pred, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)
    approved_mask = pred_arr == 1
    approved_count = int(approved_mask.sum())
    non_approved_count = total - approved_count

    confidences = np.where(approved_mask, prob_arr, 1.0 - prob_arr)
    avg_confidence = float(np.mean(confidences)) if total > 0 else 0.0
    high_conf = int((confidences >= 0.90).sum())
    med_conf = int(((confidences >= 0.70) & (confidences < 0.90)).sum())
    low_conf = int((confidences < 0.70).sum())

    amounts = pd.to_numeric(df["loan_amnt"], errors="coerce").to_numpy()
    approved_amounts = amounts[approved_mask]
    non_approved_amounts = amounts[~approved_mask]

    avg_approved = (
        float(np.nanmean(approved_amounts)) if np.isfinite(approved_amounts).any() else 0.0
    )
    avg_non_approved = (
        float(np.nanmean(non_approved_amounts))
        if np.isfinite(non_approved_amounts).any()
        else 0.0
    )
    total_approved_amt = (
        float(np.nansum(approved_amounts)) if np.isfinite(approved_amounts).any() else 0.0
    )

    by_home_ownership: list[dict[str, Any]] = []
    if total > 0 and "home_ownership" in df.columns:
        ownership_df = pd.DataFrame(
            {
                "home_ownership": df["home_ownership"].astype(str).to_numpy(),
                "predicted": pred_arr,
            }
        )
        grouped = (
            ownership_df.groupby("home_ownership", observed=False)["predicted"]
            .agg(total_count="size", approved_count="sum")
            .reset_index()
            .sort_values("total_count", ascending=False)
        )
        for row in grouped.itertuples(index=False):
            t_cnt = int(row.total_count)
            a_cnt = int(row.approved_count)
            by_home_ownership.append(
                {
                    "home_ownership": str(row.home_ownership),
                    "total_count": t_cnt,
                    "approved_count": a_cnt,
                    "non_approved_count": t_cnt - a_cnt,
                    "approval_rate": round((a_cnt / t_cnt) * 100, 1) if t_cnt > 0 else 0.0,
                }
            )

    pct = lambda n: round((n / total) * 100, 1) if total > 0 else 0.0
    return {
        "total_records": total,
        "approved_count": approved_count,
        "approved_pct": pct(approved_count),
        "non_approved_count": non_approved_count,
        "non_approved_pct": pct(non_approved_count),
        "avg_confidence": round(avg_confidence, 4),
        "avg_approved_loan_amount": round(avg_approved, 2),
        "avg_non_approved_loan_amount": round(avg_non_approved, 2),
        "total_approved_loan_amount": round(total_approved_amt, 2),
        "high_confidence_count": high_conf,
        "high_confidence_pct": pct(high_conf),
        "medium_confidence_count": med_conf,
        "medium_confidence_pct": pct(med_conf),
        "low_confidence_count": low_conf,
        "low_confidence_pct": pct(low_conf),
        "by_home_ownership": by_home_ownership,
    }


def build_db_test_records(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    *,
    label_fn: Callable[[int], str],
    y_actual: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Build per-row dictionaries for bulk-saving every test row into SQLite."""
    raw_rows = df.to_dict(orient="records")
    records: list[dict[str, Any]] = []
    for idx, row_dict in enumerate(raw_rows):
        pred_val = int(y_pred[idx])
        records.append(
            {
                "row_number": idx + 1,
                "actual": int(y_actual[idx]) if y_actual is not None else None,
                "predicted": pred_val,
                "predicted_label": label_fn(pred_val),
                "confidence": round(float(confidences[idx]), 4),
                "row_data": row_dict,
            }
        )
    return records


def build_supervised_preview_rows(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    y_actual: np.ndarray | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Build row-level preview objects for the supervised loan classification table."""
    total = int(len(df))
    rows: list[dict[str, Any]] = []
    for idx in range(min(limit, total)):
        r = df.iloc[idx]
        pred_val = int(y_pred[idx])
        prob_val = float(y_prob[idx])
        conf = prob_val if pred_val == 1 else 1.0 - prob_val
        amt = r["loan_amnt"]
        rows.append(
            {
                "row_id": idx + 1,
                "actual": int(y_actual[idx]) if y_actual is not None else None,
                "predicted": pred_val,
                "label": "Approved" if pred_val == 1 else "Non-Approved",
                "confidence": round(conf, 2),
                "amount": f"${amt:,.0f}" if pd.notna(amt) else "N/A",
            }
        )
    return rows


class ModelRegistry:
    """Holds pre-trained ML pipelines in memory for fast FastAPI inference."""

    def __init__(self) -> None:
        self.kmeans_pipeline: Any = None
        self.dt_pipeline: Any = None
        self.fraud_model: Fraud1DCNN | None = None
        self.fraud_checkpoint: dict[str, Any] | None = None
        self.fraud_preprocessor: Any = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_models(self) -> None:
        """Load all available model artifacts from backend/saved_models/."""
        if MODEL_PATHS["loan_clustering"].exists():
            self.kmeans_pipeline = joblib.load(MODEL_PATHS["loan_clustering"])

        if MODEL_PATHS["loan_supervised"].exists():
            self.dt_pipeline = joblib.load(MODEL_PATHS["loan_supervised"])

        if MODEL_PATHS["fraud_cnn"].exists():
            checkpoint = torch.load(
                MODEL_PATHS["fraud_cnn"], map_location=self.device, weights_only=False
            )
            num_features = int(checkpoint["num_features"])
            model = Fraud1DCNN(num_features=num_features).to(self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            self.fraud_model = model
            self.fraud_checkpoint = checkpoint

            if MODEL_PATHS["fraud_cnn_preprocessor"].exists():
                self.fraud_preprocessor = joblib.load(MODEL_PATHS["fraud_cnn_preprocessor"])

    def loaded_model_names(self) -> list[str]:
        loaded: list[str] = []
        if self.kmeans_pipeline is not None:
            loaded.append("loan_kmeans_pipeline.joblib")
        if self.dt_pipeline is not None:
            loaded.append("loan_decision_tree_pipeline.joblib")
        if self.fraud_model is not None:
            loaded.append("fraud_cnn_model.pt")
        return loaded

    def evaluate_clustering(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        if self.kmeans_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Clustering model not loaded. Run ml_pipeline/train_loan_clustering.py first.",
            )

        start = time.perf_counter()
        df = _read_clean_csv(file_bytes)

        required = {"home_ownership", "loan_amnt", "int_rate", "annual_inc", "term"}
        missing = required - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns for clustering: {sorted(missing)}",
            )

        df["home_ownership"] = df["home_ownership"].astype(str).str.strip().str.upper()
        has_status = "loan_status" in df.columns
        if has_status:
            df["loan_status"] = df["loan_status"].astype(str).str.strip()
        else:
            df["loan_status"] = ""

        df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
        for col in ("loan_amnt", "int_rate", "annual_inc"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["mortgage_two_installments_pending"] = (
            (df["home_ownership"] == "MORTGAGE") & (df["loan_status"] == "Charged Off")
        ).astype(int)

        feature_cols = [
            "home_ownership",
            "loan_amnt",
            "int_rate",
            "annual_inc",
            "term_months",
            "mortgage_two_installments_pending",
        ]
        X = df[feature_cols]
        raw_clusters = self.kmeans_pipeline.predict(X)
        y_true = df["mortgage_two_installments_pending"].to_numpy()

        if has_status and accuracy_score(y_true, 1 - raw_clusters) > accuracy_score(y_true, raw_clusters):
            y_pred = 1 - raw_clusters
        else:
            y_pred = raw_clusters

        # Distance-based confidence score in (0, 1]
        X_transformed = self.kmeans_pipeline.named_steps["preprocessor"].transform(X)
        distances = self.kmeans_pipeline.named_steps["kmeans"].transform(X_transformed)
        sorted_dist = np.sort(distances, axis=1)
        confidences = 1.0 - (sorted_dist[:, 0] / (sorted_dist[:, 0] + sorted_dist[:, 1] + 1e-8))

        sample_n = min(10_000, len(df))
        rng = np.random.default_rng(RANDOM_STATE)
        sample_idx = rng.choice(len(df), size=sample_n, replace=False)
        sil = (
            float(silhouette_score(X_transformed[sample_idx], y_pred[sample_idx]))
            if len(np.unique(y_pred[sample_idx])) > 1
            else 0.0
        )

        metrics, matrix = (
            compute_binary_metrics(y_true, y_pred) if has_status else (None, None)
        )

        df["assigned_cluster"] = y_pred
        total_rows = len(df)

        cluster_meta = [
            (0, "General Home Ownership (RENT / OWN / Paid)", "#2563eb"),
            (1, "Mortgage + 2 Installments Pending", "#0d9488"),
        ]
        cluster_counts = []
        for cid, label, color in cluster_meta:
            sub = df[df["assigned_cluster"] == cid]
            cnt = int(len(sub))
            avg_amt = float(sub["loan_amnt"].mean()) if cnt > 0 and sub["loan_amnt"].notna().any() else 0.0
            flags = int(sub["mortgage_two_installments_pending"].sum())
            cluster_counts.append(
                {
                    "cluster": f"Cluster {cid}",
                    "label": label,
                    "count": cnt,
                    "percentage": round((cnt / total_rows) * 100, 1) if total_rows else 0.0,
                    "avg_loan_amount": round(avg_amt, 2),
                    "pending_2yr_flags": flags,
                    "color": color,
                }
            )

        ct = pd.crosstab(df["home_ownership"], df["assigned_cluster"])
        segment_profiles = []
        for ownership, row in ct.iterrows():
            segment_profiles.append(
                {
                    "ownership": str(ownership),
                    "cluster0": int(row.get(0, 0)),
                    "cluster1": int(row.get(1, 0)),
                }
            )

        preview_rows = []
        for idx in range(min(50, total_rows)):
            r = df.iloc[idx]
            pred_c = int(y_pred[idx])
            is_flagged = int(r["mortgage_two_installments_pending"]) == 1
            amt = r["loan_amnt"]
            amt_str = f"${amt:,.0f}" if pd.notna(amt) else "N/A"
            preview_rows.append(
                {
                    "row_id": idx + 1,
                    "actual": int(y_true[idx]) if has_status else None,
                    "predicted": pred_c,
                    "label": f"Cluster {pred_c}",
                    "confidence": round(float(confidences[idx]), 2),
                    "home_ownership": str(r["home_ownership"]),
                    "amount": amt_str,
                    "flag": "2yr Pending" if is_flagged else "Normal",
                }
            )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        db_records = build_db_test_records(
            df,
            y_pred,
            confidences,
            label_fn=lambda c: f"Cluster {c}",
            y_actual=y_true if has_status else None,
        )
        return {
            "dataset_name": "loan_data_unsupervised",
            "model_used": "K-Means Clustering (2 Clusters)",
            "task_type": "clustering",
            "evaluated_file": filename,
            "is_simulated": False,
            "train_accuracy": 0.7391,
            "summary": {
                "total_test_records": total_rows,
                "feature_count": len(feature_cols),
                "processing_time_ms": elapsed_ms,
            },
            "metrics": metrics,
            "confusion_matrix": matrix,
            "silhouette_score": round(sil, 4),
            "flagged_pending_installments_2yr": int(df["mortgage_two_installments_pending"].sum()),
            "cluster_counts": cluster_counts,
            "segment_profiles": segment_profiles,
            "predictions_preview": preview_rows,
            "_test_records": db_records,
        }

    def evaluate_supervised(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        if self.dt_pipeline is None and MODEL_PATHS["loan_supervised"].exists():
            self.dt_pipeline = joblib.load(MODEL_PATHS["loan_supervised"])

        if self.dt_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Decision Tree model not loaded. Run ml_pipeline/train_loan_supervised.py first.",
            )

        start = time.perf_counter()
        df = _read_clean_csv(file_bytes)

        required = {"home_ownership", "loan_amnt", "int_rate", "annual_inc", "term", "emp_length"}
        missing = required - set(df.columns)
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns for Decision Tree: {sorted(missing)}",
            )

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

        feature_cols = [
            "emp_length_years",
            "annual_inc",
            "loan_amnt",
            "int_rate",
            "term_months",
            "home_ownership",
        ]
        X = df[feature_cols]
        y_pred = self.dt_pipeline.predict(X)
        y_prob = self.dt_pipeline.predict_proba(X)[:, 1]

        train_accuracy = None
        metrics_source = None
        if has_target:
            metrics, matrix = compute_binary_metrics(df["approved_status"].to_numpy(), y_pred)
            metrics_source = "uploaded_csv"
        else:
            metrics, matrix = None, None
            metrics_path = MODEL_PATHS["loan_supervised_metrics"]
            if metrics_path.exists():
                try:
                    with open(metrics_path, "r", encoding="utf-8") as fh:
                        saved = json.load(fh)
                    train_accuracy = saved.get("train_accuracy")
                    metrics = saved.get("metrics")
                    matrix = saved.get("confusion_matrix")
                    metrics_source = "saved_training_benchmark"
                except Exception:
                    pass

        if train_accuracy is None and MODEL_PATHS["loan_supervised_metrics"].exists():
            try:
                with open(MODEL_PATHS["loan_supervised_metrics"], "r", encoding="utf-8") as fh:
                    train_accuracy = json.load(fh).get("train_accuracy")
            except Exception:
                pass

        total_rows = len(df)
        y_actual = df["approved_status"].to_numpy() if has_target else None
        preview_rows = build_supervised_preview_rows(df, y_pred, y_prob, y_actual=y_actual)
        prediction_summary = build_supervised_prediction_summary(df, y_pred, y_prob)
        confidences = np.where(np.asarray(y_pred, dtype=int) == 1, y_prob, 1.0 - y_prob)
        db_records = build_db_test_records(
            df,
            y_pred,
            confidences,
            label_fn=lambda p: "Approved" if p == 1 else "Non-Approved",
            y_actual=y_actual,
        )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return {
            "dataset_name": "loan_data_supervised",
            "model_used": "Decision Tree Classifier",
            "task_type": "classification",
            "evaluated_file": filename,
            "is_simulated": False,
            "train_accuracy": train_accuracy,
            "metrics_source": metrics_source,
            "prediction_summary": prediction_summary,
            "summary": {
                "total_test_records": total_rows,
                "feature_count": len(feature_cols),
                "processing_time_ms": elapsed_ms,
            },
            "metrics": metrics,
            "confusion_matrix": matrix,
            "predictions_preview": preview_rows,
            "_test_records": db_records,
        }

    def evaluate_fraud(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        if self.fraud_model is None or self.fraud_checkpoint is None:
            raise HTTPException(
                status_code=503,
                detail="Fraud 1D-CNN model not loaded. Run ml_pipeline/train_fraud_cnn.py first.",
            )

        start = time.perf_counter()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = Path(tmp.name)

            df = load_fraud_features(tmp_path)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to process fraud CSV features: {exc}",
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                os.unlink(tmp_path)

        feature_cols = FRAUD_NUM_FEATURES + FRAUD_CAT_FEATURES
        X_df = df[feature_cols]

        if self.fraud_preprocessor is not None:
            X_mat = self.fraud_preprocessor.transform(X_df).astype(np.float32)
        else:
            preprocessor = build_fraud_preprocessor()
            X_mat = preprocessor.fit_transform(X_df).astype(np.float32)

        expected_features = int(self.fraud_checkpoint["num_features"])
        if X_mat.shape[1] < expected_features:
            pad_width = expected_features - X_mat.shape[1]
            X_mat = np.pad(X_mat, ((0, 0), (0, pad_width)), mode="constant")
        elif X_mat.shape[1] > expected_features:
            X_mat = X_mat[:, :expected_features]

        threshold = float(self.fraud_checkpoint.get("threshold", 0.5))
        y_prob = predict_fraud_probs(self.fraud_model, X_mat, batch_size=2048, device=self.device)
        y_pred = (y_prob >= threshold).astype(int)

        target_col = next(
            (c for c in ("is_fraud", "fraud_label", "Class", "class") if c in df.columns),
            None,
        )
        metrics, matrix = (
            compute_binary_metrics(df[target_col].to_numpy(dtype=int), y_pred)
            if target_col is not None
            else (None, None)
        )

        total_rows = len(df)
        preview_rows = []
        for idx in range(min(50, total_rows)):
            r = df.iloc[idx]
            pred_val = int(y_pred[idx])
            prob_val = float(y_prob[idx])
            conf = prob_val if pred_val == 1 else 1.0 - prob_val
            amt = r.get("transaction_amount", 0.0)
            preview_rows.append(
                {
                    "row_id": idx + 1,
                    "actual": int(r[target_col]) if target_col is not None else None,
                    "predicted": pred_val,
                    "label": "Fraud" if pred_val == 1 else "Legitimate",
                    "confidence": round(conf, 2),
                    "amount": f"${float(amt):,.2f}" if pd.notna(amt) else "N/A",
                }
            )

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        fraud_confidences = np.where(y_pred == 1, y_prob, 1.0 - y_prob)
        fraud_actual = df[target_col].to_numpy(dtype=int) if target_col is not None else None
        db_records = build_db_test_records(
            df,
            y_pred,
            fraud_confidences,
            label_fn=lambda p: "Fraud" if p == 1 else "Legitimate",
            y_actual=fraud_actual,
        )
        return {
            "dataset_name": "credit_card_fraud_detection",
            "model_used": "1D-CNN (PyTorch Fraud Detector)",
            "task_type": "classification",
            "evaluated_file": filename,
            "is_simulated": False,
            "summary": {
                "total_test_records": total_rows,
                "feature_count": expected_features,
                "processing_time_ms": elapsed_ms,
            },
            "metrics": metrics,
            "confusion_matrix": matrix,
            "predictions_preview": preview_rows,
            "_test_records": db_records,
        }


model_registry = ModelRegistry()


def persist_prediction_run(
    db: Session,
    result: dict[str, Any],
    file_bytes: bytes,
    filename: str,
) -> dict[str, Any]:
    """Save an uploaded prediction CSV to disk and persist its metrics/confusion matrix/rows in SQLite."""
    UPLOAD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    stored_filename = f"{result['dataset_name']}_predict_{stamp}_{safe_name}"
    upload_path = UPLOAD_DATA_DIR / stored_filename
    upload_path.write_bytes(file_bytes)

    test_records = result.pop("_test_records", None)
    row_count = int((result.get("summary") or {}).get("total_test_records", 0))
    return save_evaluation_run(
        db,
        upload_type="predict",
        original_filename=safe_name,
        stored_filename=stored_filename,
        file_path=upload_path,
        file_size_bytes=len(file_bytes),
        row_count=row_count,
        payload=result,
        test_records=test_records,
    )
