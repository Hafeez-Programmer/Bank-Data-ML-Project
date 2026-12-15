"""Offline 1D-CNN training and terminal evaluation for Credit Card Fraud Detection.

Detects unusual behavioral patterns across customer location, transaction amount,
transaction type/channel, merchant category, velocity, and timing from the
`for_CNN` dataset in `data/train/`. Terminal-only output (no API or frontend).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "data" / "train"
DEFAULT_DATASET_PATH = TRAIN_DIR / "credit_card_fraud_detection_train_for_CNN.csv"
SAVED_MODELS_DIR = PROJECT_ROOT / "backend" / "saved_models"
MODEL_OUTPUT_PATH = SAVED_MODELS_DIR / "fraud_cnn_model.pt"
PREPROCESSOR_OUTPUT_PATH = SAVED_MODELS_DIR / "fraud_cnn_preprocessor.joblib"
METRICS_OUTPUT_PATH = SAVED_MODELS_DIR / "fraud_cnn_metrics.json"

RANDOM_STATE = 42
HIGH_RISK_CATEGORIES = {"Luxury", "Electronics", "Gaming", "Travel"}
HIGH_RISK_TYPES = {"Online", "ATM"}

NUMERIC_FEATURES = [
    "transaction_amount",
    "log_amount",
    "daily_transaction_count",
    "monthly_spend",
    "amount_to_daily_budget",
    "amount_ratio_to_cust",
    "time_since_prev_hours",
    "country_changed",
    "city_changed",
    "tx_type_changed",
    "tx_hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "transaction_type",
    "payment_method",
    "country",
    "city",
    "card_type",
]


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Fix random seeds for reproducible splits, initialization, and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_dataset_path(explicit_path: str | None = None) -> Path:
    """Locate the `for_CNN` training CSV inside `data/train/` (or `train/`)."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset not found at: {path}")

    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH

    for search_dir in (TRAIN_DIR, PROJECT_ROOT / "train"):
        if search_dir.exists():
            matches = sorted(search_dir.glob("*for_CNN*.csv"))
            if matches:
                return matches[0]

    raise FileNotFoundError(
        f"No '*for_CNN*.csv' dataset found in {TRAIN_DIR} or {PROJECT_ROOT / 'train'}."
    )


def load_and_engineer_features(csv_path: Path) -> pd.DataFrame:
    """Load raw transactions and compute customer-level unusual-pattern features."""
    df = pd.read_csv(
        csv_path,
        usecols=lambda col: not str(col).startswith("Unnamed"),
        low_memory=False,
    )
    df = df.dropna(how="all").copy()

    string_cols = [
        "transaction_id",
        "customer_id",
        "merchant_category",
        "transaction_type",
        "payment_method",
        "city",
        "country",
        "card_type",
    ]
    for col in string_cols:
        df[col] = df[col].astype(str).str.strip()

    for col in ("transaction_amount", "daily_transaction_count", "monthly_spend"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["tx_datetime"] = pd.to_datetime(
        df["transaction_time"], dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["tx_datetime", "transaction_amount"]).copy()

    # Sort chronologically per customer so historical shifts only reference prior events.
    df = df.sort_values(
        ["customer_id", "tx_datetime", "transaction_id"], kind="mergesort"
    ).reset_index(drop=True)

    grouped = df.groupby("customer_id", sort=False)
    prev_country = grouped["country"].shift(1)
    prev_city = grouped["city"].shift(1)
    prev_tx_type = grouped["transaction_type"].shift(1)
    prev_time = grouped["tx_datetime"].shift(1)

    has_prev = prev_time.notna()
    df["country_changed"] = (has_prev & (df["country"] != prev_country)).astype(np.float32)
    df["city_changed"] = (has_prev & (df["city"] != prev_city)).astype(np.float32)
    df["tx_type_changed"] = (
        has_prev & (df["transaction_type"] != prev_tx_type)
    ).astype(np.float32)

    time_diff_hours = (df["tx_datetime"] - prev_time).dt.total_seconds() / 3600.0
    df["time_since_prev_hours"] = (
        time_diff_hours.clip(lower=0.0).fillna(720.0).astype(np.float32)
    )

    # Expanding prior spend per customer (strictly prior rows via shift(1)).
    cum_amt = grouped["transaction_amount"].cumsum() - df["transaction_amount"]
    prior_count = grouped.cumcount()
    global_median_amt = float(df["transaction_amount"].median())
    prior_avg_amt = np.where(prior_count > 0, cum_amt / np.maximum(prior_count, 1), global_median_amt)

    df["log_amount"] = np.log1p(df["transaction_amount"].clip(lower=0.0)).astype(np.float32)
    df["amount_ratio_to_cust"] = (
        df["transaction_amount"] / (prior_avg_amt + 1.0)
    ).astype(np.float32)
    df["amount_to_daily_budget"] = (
        df["transaction_amount"] / (df["monthly_spend"].fillna(0.0) / 30.0 + 1.0)
    ).astype(np.float32)

    df["tx_hour"] = df["tx_datetime"].dt.hour.astype(np.float32)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["tx_hour"] / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["tx_hour"] / 24.0).astype(np.float32)
    df["day_of_week"] = df["tx_datetime"].dt.day_of_week.astype(np.float32)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(np.float32)

    return df


def derive_unusual_pattern_labels(
    df: pd.DataFrame, train_idx: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Generate transparent fraud labels from multi-factor unusual behavioral patterns.

    Thresholds for spend anomalies are computed strictly on `train_idx` so there
    is zero leakage into validation or test sets.
    """
    train_amounts = df.iloc[train_idx]["transaction_amount"]
    amount_p90 = float(train_amounts.quantile(0.90))
    amount_p95 = float(train_amounts.quantile(0.95))

    # 1. Customer location anomaly: cross-country shift (higher weight if rapid <= 72h)
    location_shift = (df["country_changed"] == 1) & (df["time_since_prev_hours"] <= 168.0)
    rapid_location_jump = (df["country_changed"] == 1) & (df["time_since_prev_hours"] <= 48.0)

    # 2. Amount anomaly: extreme transaction value or spike over customer's prior average
    high_amount = (df["transaction_amount"] >= amount_p90) | (
        df["amount_ratio_to_cust"] >= 2.5
    )
    extreme_amount = (df["transaction_amount"] >= amount_p95) | (
        df["amount_ratio_to_cust"] >= 4.0
    )

    # 3. Transaction type / channel & merchant category anomaly
    unusual_tx_pattern = (
        df["transaction_type"].isin(HIGH_RISK_TYPES)
        & df["merchant_category"].isin(HIGH_RISK_CATEGORIES)
    ) | ((df["tx_type_changed"] == 1) & (df["transaction_amount"] >= amount_p90 * 0.75))

    # 4. Velocity & odd-hour timing anomaly
    high_velocity_or_night = (df["daily_transaction_count"] >= 11) | (df["tx_hour"] < 5)

    risk_score = (
        location_shift.astype(int)
        + rapid_location_jump.astype(int)
        + high_amount.astype(int)
        + extreme_amount.astype(int)
        + unusual_tx_pattern.astype(int)
        + high_velocity_or_night.astype(int)
    )

    # Fraud (1) when >= 3 concurrent unusual risk signals trigger
    labels = (risk_score >= 3).to_numpy(dtype=np.int64)
    thresholds = {
        "train_amount_p90": round(amount_p90, 2),
        "train_amount_p95": round(amount_p95, 2),
        "positive_rate": round(float(labels.mean()), 4),
    }
    return labels, thresholds


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for scaling numerics & encoding categoricals."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


class Fraud1DCNN(nn.Module):
    """1D Convolutional Neural Network for tabular + behavioral fraud detection."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape (batch, features) -> (batch, 1 channel, features) for 1D convolutions
        x = x.unsqueeze(1)
        features = self.conv_block(x)
        return self.classifier(features).squeeze(1)


def predict_probabilities(
    model: nn.Module,
    X: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Run batched inference and return fraud probabilities in [0, 1]."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=False
    )
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            logits = model(batch_x.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tune classification probability threshold on the validation set to maximize F1."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.85, 66):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def compute_evaluation_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, object]:
    """Compute binary classification metrics and 2x2 confusion matrix components."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["Legitimate (0)", "Fraud (1)"],
            digits=4,
            zero_division=0,
        ),
    }


def summarize_unusual_patterns(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amount_p90: float,
) -> list[dict[str, object]]:
    """Measure fraud prevalence and CNN detection recall across unusual pattern types."""
    patterns = {
        "Cross-Country Location Shift": test_df["country_changed"].to_numpy() == 1,
        "Rapid Location Jump (<=48h)": (
            (test_df["country_changed"].to_numpy() == 1)
            & (test_df["time_since_prev_hours"].to_numpy() <= 48.0)
        ),
        f"High Amount (>= ${amount_p90:.2f} or >=2.5x avg)": (
            (test_df["transaction_amount"].to_numpy() >= amount_p90)
            | (test_df["amount_ratio_to_cust"].to_numpy() >= 2.5)
        ),
        "High-Risk Type & Category (Online/ATM + Risk)": (
            test_df["transaction_type"].isin(HIGH_RISK_TYPES).to_numpy()
            & test_df["merchant_category"].isin(HIGH_RISK_CATEGORIES).to_numpy()
        ),
        "High Daily Velocity (>=11 tx/day)": (
            test_df["daily_transaction_count"].to_numpy() >= 11
        ),
        "Late-Night Hours (00:00-04:59)": test_df["tx_hour"].to_numpy() < 5,
    }

    rows = []
    for name, mask in patterns.items():
        total_flagged = int(mask.sum())
        actual_fraud = int((mask & (y_true == 1)).sum())
        detected_fraud = int((mask & (y_true == 1) & (y_pred == 1)).sum())
        recall = detected_fraud / actual_fraud if actual_fraud > 0 else 0.0
        rows.append(
            {
                "pattern": name,
                "transactions": total_flagged,
                "actual_fraud": actual_fraud,
                "cnn_detected": detected_fraud,
                "pattern_recall": round(recall, 4),
            }
        )
    return rows


def print_terminal_report(report: dict[str, object]) -> None:
    """Render all CNN fraud detection metrics, confusion matrix, and patterns to stdout."""
    metrics = report["test_metrics"]
    cm = metrics["confusion_matrix"]

    print("\n" + "=" * 76)
    print("  CREDIT CARD FRAUD DETECTION — 1D-CNN TERMINAL EVALUATION REPORT")
    print("=" * 76)
    print(f"Dataset          : {report['dataset_path']}")
    print(
        f"Records          : {report['total_records']:,} total "
        f"({report['unique_customers']:,} unique customers)"
    )
    print(
        f"Customer Split   : Train={report['train_rows']:,} | "
        f"Val={report['val_rows']:,} | Test={report['test_rows']:,}"
    )
    print(
        f"Input Features   : {report['num_features']} CNN channels "
        f"(location, amount, tx type, category, velocity, time)"
    )
    print(
        f"Fraud Labeling   : Multi-factor unusual-pattern rule "
        f"(>=3 risk signals; positive rate = {report['thresholds']['positive_rate'] * 100:.2f}%)"
    )
    print(
        f"Thresholds       : Train P90=${report['thresholds']['train_amount_p90']:.2f}, "
        f"P95=${report['thresholds']['train_amount_p95']:.2f}, "
        f"Decision={metrics['threshold']:.4f}"
    )
    print("-" * 76)
    print("HELD-OUT TEST SET METRICS")
    print(f"  Accuracy         : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"  Precision        : {metrics['precision']:.4f}")
    print(f"  Recall           : {metrics['recall']:.4f}")
    print(f"  Specificity      : {metrics['specificity']:.4f}")
    print(f"  F1-Score         : {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC          : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC           : {metrics['pr_auc']:.4f}")
    print("-" * 76)
    print("CONFUSION MATRIX (Rows=Actual, Cols=Predicted)")
    print("                        Pred: Legitimate (0)    Pred: Fraud (1)")
    print(f"  Actual: Legitimate 0  {cm['tn']:>20,}    {cm['fp']:>15,}")
    print(f"  Actual: Fraud      1  {cm['fn']:>20,}    {cm['tp']:>15,}")
    print("-" * 76)
    print("CLASSIFICATION REPORT")
    print(metrics["classification_report"].rstrip())
    print("-" * 76)
    print("UNUSUAL PATTERN COVERAGE ON HELD-OUT TEST SET")
    print(
        f"  {'Pattern':<45} {'Txns':>8} {'Fraud':>8} {'CNN Hit':>8} {'Recall':>8}"
    )
    for item in report["unusual_pattern_summary"]:
        print(
            f"  {item['pattern']:<45} "
            f"{item['transactions']:>8,} "
            f"{item['actual_fraud']:>8,} "
            f"{item['cnn_detected']:>8,} "
            f"{item['pattern_recall'] * 100:>7.2f}%"
        )
    if report.get("sample_predictions"):
        print("-" * 76)
        print("SAMPLE HIGH-RISK TRANSACTIONS (TOP CNN FRAUD PROBABILITIES IN TEST)")
        print(
            f"  {'TXN ID':<12} {'Customer':<12} {'Country':<11} "
            f"{'Type':<7} {'Amount':>9} {'Actual':>6} {'Pred':>5} {'Prob':>7}"
        )
        for row in report["sample_predictions"]:
            print(
                f"  {row['transaction_id']:<12} "
                f"{row['customer_id']:<12} "
                f"{row['country']:<11} "
                f"{row['transaction_type']:<7} "
                f"${row['transaction_amount']:>8.2f} "
                f"{row['actual']:>6} "
                f"{row['predicted']:>5} "
                f"{row['fraud_prob']:>7.4f}"
            )
    print("-" * 76)
    print(f"Saved CNN Model  : {MODEL_OUTPUT_PATH}")
    print(f"Saved Preprocess : {PREPROCESSOR_OUTPUT_PATH}")
    print(f"Saved Metrics    : {METRICS_OUTPUT_PATH}")
    print(f"Elapsed Time     : {report['elapsed_seconds']:.2f}s")
    print("=" * 76)


def split_by_customer(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices 80/20 by customer_id (then 85/15 train/val) with zero customer overlap."""
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["customer_id"]))

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    rel_train_idx, rel_val_idx = next(
        gss_val.split(
            df.iloc[train_val_idx], groups=df.iloc[train_val_idx]["customer_id"]
        )
    )
    return train_val_idx[rel_train_idx], train_val_idx[rel_val_idx], test_idx


def evaluate_and_build_report(
    model: nn.Module,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_features: int,
    threshold: float,
    thresholds: dict[str, float],
    dataset_path: Path,
    batch_size: int,
    device: torch.device,
    start_time: float,
) -> dict[str, object]:
    """Evaluate a fitted CNN on the held-out test split and package the full report."""
    test_probs = predict_probabilities(
        model, X_test, batch_size=batch_size * 2, device=device
    )
    test_metrics = compute_evaluation_metrics(y_test, test_probs, threshold=threshold)
    test_preds = (test_probs >= threshold).astype(int)

    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    pattern_summary = summarize_unusual_patterns(
        test_df, y_test, test_preds, thresholds["train_amount_p90"]
    )
    top_idx = np.argsort(-test_probs)[:8]
    sample_predictions = [
        {
            "transaction_id": str(test_df.loc[i, "transaction_id"]),
            "customer_id": str(test_df.loc[i, "customer_id"]),
            "country": str(test_df.loc[i, "country"]),
            "transaction_type": str(test_df.loc[i, "transaction_type"]),
            "transaction_amount": float(test_df.loc[i, "transaction_amount"]),
            "actual": int(y_test[i]),
            "predicted": int(test_preds[i]),
            "fraud_prob": round(float(test_probs[i]), 4),
        }
        for i in top_idx
    ]

    return {
        "dataset_path": str(dataset_path),
        "total_records": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "num_features": int(num_features),
        "thresholds": thresholds,
        "test_metrics": test_metrics,
        "unusual_pattern_summary": pattern_summary,
        "sample_predictions": sample_predictions,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }


def train_and_evaluate(
    dataset_path: Path, epochs: int, batch_size: int, lr: float
) -> None:
    """Train the 1D-CNN fraud detector, evaluate on unseen customers, and save outputs."""
    set_seed(RANDOM_STATE)
    start_time = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 76)
    print("  TRAINING 1D-CNN FOR CREDIT CARD FRAUD DETECTION")
    print("=" * 76)
    print(f"Device           : {device}")
    print(f"Loading dataset  : {dataset_path}")

    df = load_and_engineer_features(dataset_path)
    train_idx, val_idx, test_idx = split_by_customer(df)

    y_all, thresholds = derive_unusual_pattern_labels(df, train_idx)
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(df.iloc[train_idx][feature_cols]).astype(
        np.float32
    )
    X_val = preprocessor.transform(df.iloc[val_idx][feature_cols]).astype(np.float32)
    X_test = preprocessor.transform(df.iloc[test_idx][feature_cols]).astype(np.float32)

    num_features = X_train.shape[1]
    print(
        f"Features ready   : {num_features} columns | "
        f"Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}"
    )
    print(
        f"Class balance    : Fraud={int(y_train.sum()):,} "
        f"({y_train.mean() * 100:.2f}%) in train"
    )
    print("-" * 76)

    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    model = Fraud1DCNN(num_features=num_features).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train.astype(np.float32)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    patience = 4

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)

        avg_train_loss = running_loss / len(X_train)
        val_probs = predict_probabilities(model, X_val, batch_size=batch_size * 2, device=device)
        val_preds = (val_probs >= 0.5).astype(int)
        val_acc = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, zero_division=0)
        val_auc = roc_auc_score(y_val, val_probs)
        scheduler.step(val_f1)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val ROC-AUC: {val_auc:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best Val F1={best_val_f1:.4f}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Tune decision threshold strictly on validation probabilities, then evaluate on test.
    val_probs = predict_probabilities(model, X_val, batch_size=batch_size * 2, device=device)
    best_threshold = find_best_threshold(y_val, val_probs)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_features": num_features,
            "threshold": best_threshold,
            "thresholds": thresholds,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        MODEL_OUTPUT_PATH,
    )
    joblib.dump(preprocessor, PREPROCESSOR_OUTPUT_PATH)

    report = evaluate_and_build_report(
        model=model,
        df=df,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        X_test=X_test,
        y_test=y_test,
        num_features=num_features,
        threshold=best_threshold,
        thresholds=thresholds,
        dataset_path=dataset_path,
        batch_size=batch_size,
        device=device,
        start_time=start_time,
    )

    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print_terminal_report(report)


def show_saved_results(dataset_path: Path, batch_size: int) -> None:
    """Re-evaluate the saved 1D-CNN checkpoint on the held-out test split or show JSON."""
    if METRICS_OUTPUT_PATH.exists() and not MODEL_OUTPUT_PATH.exists():
        with open(METRICS_OUTPUT_PATH, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        print_terminal_report(report)
        return

    if not MODEL_OUTPUT_PATH.exists() or not PREPROCESSOR_OUTPUT_PATH.exists():
        raise FileNotFoundError(
            "Saved CNN artifacts not found. Run without --eval-only first to train the model."
        )

    start_time = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_OUTPUT_PATH, map_location=device, weights_only=True)
    preprocessor = joblib.load(PREPROCESSOR_OUTPUT_PATH)

    df = load_and_engineer_features(dataset_path)
    train_idx, val_idx, test_idx = split_by_customer(df)

    y_all, thresholds = derive_unusual_pattern_labels(df, train_idx)
    y_test = y_all[test_idx]

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_test = preprocessor.transform(df.iloc[test_idx][feature_cols]).astype(np.float32)

    num_features = int(checkpoint["num_features"])
    model = Fraud1DCNN(num_features=num_features).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    report = evaluate_and_build_report(
        model=model,
        df=df,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        X_test=X_test,
        y_test=y_test,
        num_features=num_features,
        threshold=float(checkpoint["threshold"]),
        thresholds=thresholds,
        dataset_path=dataset_path,
        batch_size=batch_size,
        device=device,
        start_time=start_time,
    )
    print_terminal_report(report)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training or terminal-only evaluation."""
    parser = argparse.ArgumentParser(
        description="Terminal-based 1D-CNN Fraud Detection trainer & evaluator."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to the '*for_CNN*.csv' dataset (defaults to data/train/).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=6,
        help="Maximum number of CNN training epochs (default: 6).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Mini-batch size for CNN training (default: 2048).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-3,
        help="Initial learning rate for AdamW (default: 2e-3).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate the already-saved CNN checkpoint and print terminal metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = resolve_dataset_path(args.dataset)
    if args.eval_only:
        show_saved_results(dataset_path=dataset_path, batch_size=args.batch_size)
    else:
        train_and_evaluate(
            dataset_path=dataset_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
