"""Offline training and terminal evaluation for the Loan Approval Decision Tree model."""

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIRS = [
    PROJECT_ROOT / "data" / "train",
    PROJECT_ROOT / "train",
]
DEFAULT_FILENAME = "loan_data_supervised_approved_train_for_DT.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "backend" / "saved_models" / "loan_decision_tree_pipeline.joblib"
METRICS_OUTPUT_PATH = PROJECT_ROOT / "backend" / "saved_models" / "loan_decision_tree_metrics.json"

RANDOM_STATE = 42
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


def resolve_dataset_path(cli_path: str | None = None) -> Path:
    """Resolve the *for_DT.csv dataset path from CLI arg or train directories."""
    if cli_path:
        path = Path(cli_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")
        return path

    for directory in DEFAULT_DATASET_DIRS:
        exact = directory / DEFAULT_FILENAME
        if exact.exists():
            return exact
        if directory.exists():
            matches = sorted(directory.glob("*for_DT.csv"))
            if matches:
                return matches[0]

    searched = ", ".join(str(d) for d in DEFAULT_DATASET_DIRS)
    raise FileNotFoundError(
        f"Could not find '*for_DT.csv' in [{searched}]. "
        "Pass --data <path_to_csv> or place the file in data/train/."
    )


def parse_emp_length(series: pd.Series) -> pd.Series:
    """Convert employment length strings (e.g. '< 1 year', '10+ years') to numeric years."""
    cleaned = series.astype(str).str.strip()
    mapped = cleaned.map(EMP_LENGTH_MAP)
    missing_mask = mapped.isna()
    if missing_mask.any():
        extracted = cleaned[missing_mask].str.extract(r"(\d+)")[0].astype(float)
        mapped = mapped.where(~missing_mask, extracted)
    return mapped


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the supervised loan CSV, clean fields, and engineer numeric columns."""
    df = pd.read_csv(
        csv_path,
        usecols=lambda col: not str(col).startswith("Unnamed"),
        low_memory=False,
    )
    df = df.dropna(how="all").copy()

    df["home_ownership"] = df["home_ownership"].astype(str).str.strip().str.upper()
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    df["emp_length_years"] = parse_emp_length(df["emp_length"])

    for col in ("loan_amnt", "int_rate", "annual_inc", "approved_status"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["approved_status"]).copy()
    df["approved_status"] = df["approved_status"].astype(int)
    return df


def build_decision_tree_pipeline(max_depth: int | None, min_samples_leaf: int) -> Pipeline:
    """Create the preprocessing + DecisionTreeClassifier pipeline."""
    numeric_features = [
        "emp_length_years",
        "annual_inc",
        "loan_amnt",
        "int_rate",
        "term_months",
    ]
    categorical_features = ["home_ownership"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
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
        ]
    )

    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def format_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefixes for cleaner terminal output."""
    return raw_name.replace("num__", "").replace("cat__", "")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Decision Tree for loan approval."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to the *for_DT.csv training dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for testing (default: 0.2).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=15,
        help="Maximum depth of the Decision Tree (default: 15).",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=20,
        help="Minimum samples required at a leaf node (default: 20).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.perf_counter()

    dataset_path = resolve_dataset_path(args.data)

    print("=" * 72)
    print("  LOAN APPROVAL MODEL TRAINING & TERMINAL EVALUATION (DECISION TREE)")
    print("=" * 72)
    print(f"Dataset          : {dataset_path}")

    df = load_and_clean_dataset(dataset_path)
    feature_cols = [
        "emp_length_years",
        "home_ownership",
        "annual_inc",
        "loan_amnt",
        "int_rate",
        "term_months",
    ]
    X = df[feature_cols]
    y = df["approved_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_decision_tree_pipeline(
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)
    y_test_proba = pipeline.predict_proba(X_test)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec_approved = precision_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    rec_approved = recall_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    f1_approved = f1_score(y_test, y_test_pred, pos_label=1, zero_division=0)
    f1_not_approved = f1_score(y_test, y_test_pred, pos_label=0, zero_division=0)
    f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)
    roc_auc = roc_auc_score(y_test, y_test_proba)

    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    dt_model: DecisionTreeClassifier = pipeline.named_steps["classifier"]
    feature_names = [
        format_feature_name(name)
        for name in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUTPUT_PATH)

    metrics_payload = {
        "dataset_path": str(dataset_path),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_accuracy": round(float(train_acc), 4),
        "metrics": {
            "accuracy": round(float(test_acc), 4),
            "precision": round(float(prec_approved), 4),
            "recall": round(float(rec_approved), 4),
            "specificity": round(float(specificity), 4),
            "f1_score": round(float(f1_approved), 4),
        },
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        },
    }
    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    elapsed = time.perf_counter() - start_time

    total_rows = len(df)
    approved_count = int((y == 1).sum())
    not_approved_count = int((y == 0).sum())

    print(f"Records          : {total_rows:,} valid rows")
    print(
        f"Class Balance    : Approved (1) = {approved_count:,} ({approved_count / total_rows * 100:.2f}%), "
        f"Not Approved (0) = {not_approved_count:,} ({not_approved_count / total_rows * 100:.2f}%)"
    )
    print(f"Train / Test     : {len(X_train):,} train / {len(X_test):,} test (stratified)")
    print(
        f"Tree Structure   : depth={dt_model.get_depth()}, leaves={dt_model.get_n_leaves():,}, "
        f"min_samples_leaf={args.min_samples_leaf}"
    )
    print("-" * 72)
    print("EVALUATION METRICS (TEST SET)")
    print(f"  Train Accuracy        : {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"  Test Accuracy         : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"  Precision (Approved)  : {prec_approved:.4f}")
    print(f"  Recall    (Approved)  : {rec_approved:.4f}")
    print(f"  Specificity (Not Appr): {specificity:.4f}")
    print(f"  F1-Score  (Approved)  : {f1_approved:.4f}")
    print(f"  F1-Score  (Not Appr)  : {f1_not_approved:.4f}")
    print(f"  F1-Score  (Macro)     : {f1_macro:.4f}")
    print(f"  F1-Score  (Weighted)  : {f1_weighted:.4f}")
    print(f"  ROC-AUC               : {roc_auc:.4f}")
    print("-" * 72)
    print("CONFUSION MATRIX (Rows=Actual, Cols=Predicted)")
    print("                            Pred: Not Approved (0)    Pred: Approved (1)")
    print(f"  Actual: Not Approved (0)  {tn:>20,}    {fp:>18,}")
    print(f"  Actual: Approved (1)      {fn:>20,}    {tp:>18,}")
    print("-" * 72)
    print("CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            y_test_pred,
            target_names=["Not Approved (0)", "Approved (1)"],
            digits=4,
            zero_division=0,
        ).rstrip()
    )
    print("-" * 72)
    print("FEATURE IMPORTANCES")
    importances = sorted(
        zip(feature_names, dt_model.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    for feat, imp in importances:
        bar = "#" * int(round(imp * 30))
        print(f"  {feat:<28} {imp:.4f}  {bar}")
    print("-" * 72)
    print("TOP DECISION TREE RULES (DEPTH <= 3)")
    print(export_text(dt_model, feature_names=feature_names, max_depth=3).rstrip())
    print("-" * 72)
    print("APPROVAL RATE BY HOME OWNERSHIP (TEST SET)")
    test_summary = X_test.copy()
    test_summary["actual_approved"] = y_test.values
    test_summary["pred_approved"] = y_test_pred
    home_breakdown = (
        test_summary.groupby("home_ownership", observed=False)
        .agg(
            count=("actual_approved", "size"),
            actual_approval_rate=("actual_approved", "mean"),
            pred_approval_rate=("pred_approved", "mean"),
        )
        .sort_values("count", ascending=False)
    )
    home_breakdown["actual_approval_rate"] = (home_breakdown["actual_approval_rate"] * 100).map("{:.2f}%".format)
    home_breakdown["pred_approval_rate"] = (home_breakdown["pred_approval_rate"] * 100).map("{:.2f}%".format)
    print(home_breakdown.to_string())
    print("-" * 72)
    print(f"Saved model      : {MODEL_OUTPUT_PATH}")
    print(f"Saved metrics    : {METRICS_OUTPUT_PATH}")
    print(f"Elapsed time     : {elapsed:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
