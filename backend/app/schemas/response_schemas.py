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


class ClusterCountItem(BaseModel):
    cluster: str
    label: str
    count: int
    percentage: float
    avg_loan_amount: float
    pending_2yr_flags: int
    color: str


class EvaluationResponse(BaseModel):
    dataset_name: str
    model_used: str
    task_type: str
    evaluated_file: str
    is_simulated: bool = False
    train_accuracy: Optional[float] = None
    summary: SummaryInfo
    metrics: Optional[ClassificationMetrics] = None
    confusion_matrix: Optional[ConfusionMatrixData] = None
    silhouette_score: Optional[float] = None
    flagged_pending_installments_2yr: Optional[int] = None
    cluster_counts: Optional[list[ClusterCountItem]] = None
    segment_profiles: Optional[list[dict[str, Any]]] = None
    predictions_preview: list[dict[str, Any]]
