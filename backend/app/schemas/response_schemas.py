"""Pydantic response schemas for health and ML evaluation endpoints."""

from typing import Any, Optional
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    loaded_models: list[str]


class SummaryInfo(BaseModel):
    total_test_records: int
    feature_count: int
    processing_time_ms: int


class ClassificationMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_score: float


class ConfusionMatrixData(BaseModel):
    tp: int
    fp: int
    fn: int
    tn: int


class HomeOwnershipBreakdown(BaseModel):
    home_ownership: str
    total_count: int
    approved_count: int
    non_approved_count: int
    approval_rate: float


class PredictionSummary(BaseModel):
    total_records: int
    approved_count: int
    approved_pct: float
    non_approved_count: int
    non_approved_pct: float
    avg_confidence: float
    avg_approved_loan_amount: float
    avg_non_approved_loan_amount: float
    total_approved_loan_amount: float
    high_confidence_count: int = 0
    high_confidence_pct: float = 0.0
    medium_confidence_count: int = 0
    medium_confidence_pct: float = 0.0
    low_confidence_count: int = 0
    low_confidence_pct: float = 0.0
    by_home_ownership: list[HomeOwnershipBreakdown] = []


class ClusterCountItem(BaseModel):
    cluster: str
    label: str
    count: int
    percentage: float
    avg_loan_amount: float
    pending_2yr_flags: int
    color: str


class EvaluationResponse(BaseModel):
    run_id: Optional[int] = None
    file_id: Optional[int] = None
    run_type: Optional[str] = None
    original_filename: Optional[str] = None
    dataset_name: str
    model_used: str
    task_type: str
    evaluated_file: str
    is_simulated: bool = False
    version: Optional[str] = None
    timestamp: Optional[str] = None
    raw_file: Optional[str] = None
    train_file: Optional[str] = None
    test_file: Optional[str] = None
    train_rows: Optional[int] = None
    test_rows: Optional[int] = None
    train_accuracy: Optional[float] = None
    summary: SummaryInfo
    metrics: Optional[ClassificationMetrics] = None
    confusion_matrix: Optional[ConfusionMatrixData] = None
    metrics_source: Optional[str] = None
    prediction_summary: Optional[PredictionSummary] = None
    silhouette_score: Optional[float] = None
    flagged_pending_installments_2yr: Optional[int] = None
    cluster_counts: Optional[list[ClusterCountItem]] = None
    segment_profiles: Optional[list[dict[str, Any]]] = None
    predictions_preview: list[dict[str, Any]]
    versions: Optional[list[dict[str, Any]]] = None
