"""Offline training and terminal evaluation for the 2-cluster Loan K-Means model."""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "train" / "loan_data_unsupervised_train_for_cluster.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "backend" / "saved_models" / "loan_kmeans_pipeline.joblib"

SILHOUETTE_SAMPLE_SIZE = 20_000
RANDOM_STATE = 42


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the clustering CSV, drop trailing unnamed columns and empty rows."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(
        csv_path,
        usecols=lambda col: not str(col).startswith("Unnamed"),
        low_memory=False,
    )
    df = df.dropna(how="all").copy()

    # Clean whitespace and parse numeric fields
    df["home_ownership"] = df["home_ownership"].astype(str).str.strip().str.upper()
    df["loan_status"] = df["loan_status"].astype(str).str.strip()
    df["term_months"] = (
        df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    )
    for col in ("loan_amnt", "int_rate", "annual_inc"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Rule-based indicator for users on MORTGAGE with pending/unpaid installments
    # (Charged Off status indicates unpaid installments remaining on the loan).
    df["mortgage_two_installments_pending"] = (
        (df["home_ownership"] == "MORTGAGE") & (df["loan_status"] == "Charged Off")
    ).astype(int)

    return df


def build_clustering_pipeline() -> Pipeline:
    """Create the preprocessing + 2-cluster K-Means pipeline."""
    categorical_features = ["home_ownership"]
    numeric_features = [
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
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("kmeans", KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)),
        ]
    )


def align_cluster_labels(y_true: np.ndarray, raw_clusters: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Map K-Means cluster IDs so cluster 1 corresponds to the target group."""
    acc_direct = accuracy_score(y_true, raw_clusters)
    acc_flipped = accuracy_score(y_true, 1 - raw_clusters)
    if acc_flipped > acc_direct:
        mapping = {0: 1, 1: 0}
        return 1 - raw_clusters, mapping
    mapping = {0: 0, 1: 1}
    return raw_clusters, mapping


def main() -> None:
    start_time = time.perf_counter()
    print("=" * 68)
    print("  LOAN CLUSTERING MODEL TRAINING & TERMINAL EVALUATION (K-MEANS)")
    print("=" * 68)
    print(f"Dataset : {DATASET_PATH}")

    df = load_and_clean_dataset(DATASET_PATH)
    feature_cols = [
        "home_ownership",
        "loan_amnt",
        "int_rate",
        "annual_inc",
        "term_months",
        "mortgage_two_installments_pending",
    ]
    X = df[feature_cols]
    y_true = df["mortgage_two_installments_pending"].to_numpy()

    pipeline = build_clustering_pipeline()
    raw_clusters = pipeline.fit_predict(X)
    y_pred, label_mapping = align_cluster_labels(y_true, raw_clusters)

    # Compute Silhouette Score on a stratified/random sample for speed on 900k rows
    X_transformed = pipeline.named_steps["preprocessor"].transform(X)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(SILHOUETTE_SAMPLE_SIZE, len(df))
    sample_idx = rng.choice(len(df), size=sample_n, replace=False)
    sil_score = silhouette_score(X_transformed[sample_idx], y_pred[sample_idx])

    # Evaluation metrics against the target segment definition
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Save trained pipeline
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUTPUT_PATH)
    elapsed = time.perf_counter() - start_time

    print(f"Records : {len(df):,} valid rows")
    print(f"Clusters: 2 (Mapping: {label_mapping})")
    print("  - Cluster 0: General Home Ownership (RENT / OWN / MORTGAGE Paid)")
    print("  - Cluster 1: Mortgage + Pending Installments (2-Installment Flag)")
    print("-" * 68)
    print("EVALUATION METRICS")
    print(f"  Accuracy          : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  Precision         : {prec:.4f}")
    print(f"  Recall            : {rec:.4f}")
    print(f"  Specificity       : {specificity:.4f}")
    print(f"  F1-Score          : {f1:.4f}")
    print(f"  Silhouette Score  : {sil_score:.4f} (n={sample_n:,} sample)")
    print("-" * 68)
    print("CONFUSION MATRIX (Rows=Actual, Cols=Predicted)")
    print("                        Pred: Cluster 0    Pred: Cluster 1")
    print(f"  Actual: Cluster 0     {tn:>15,}    {fp:>15,}")
    print(f"  Actual: Cluster 1     {fn:>15,}    {tp:>15,}")
    print("-" * 68)
    print("CLUSTER DISTRIBUTION BY HOME OWNERSHIP")
    df["assigned_cluster"] = y_pred
    breakdown = pd.crosstab(df["home_ownership"], df["assigned_cluster"])
    print(breakdown.to_string())
    print("-" * 68)
    print(f"Saved model : {MODEL_OUTPUT_PATH}")
    print(f"Elapsed time: {elapsed:.2f}s")
    print("=" * 68)


if __name__ == "__main__":
    main()
