"""Configuration settings and model artifact paths for the FastAPI backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRAIN_DATA_DIR = DATA_DIR / "train"
TEST_DATA_DIR = DATA_DIR / "test"
UPLOAD_DATA_DIR = DATA_DIR / "uploads"
SAVED_MODELS_DIR = BASE_DIR / "backend" / "saved_models"
VERSION_HISTORY_PATH = SAVED_MODELS_DIR / "version_history.json"
DB_PATH = BASE_DIR / "backend" / "bank_ml.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

MODEL_PATHS = {
    "loan_clustering": SAVED_MODELS_DIR / "loan_kmeans_pipeline.joblib",
    "loan_supervised": SAVED_MODELS_DIR / "loan_decision_tree_pipeline.joblib",
    "loan_supervised_metrics": SAVED_MODELS_DIR / "loan_decision_tree_metrics.json",
    "fraud_cnn": SAVED_MODELS_DIR / "fraud_cnn_model.pt",
    "fraud_cnn_preprocessor": SAVED_MODELS_DIR / "fraud_cnn_preprocessor.joblib",
    "fraud_cnn_metrics": SAVED_MODELS_DIR / "fraud_cnn_metrics.json",
}

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
