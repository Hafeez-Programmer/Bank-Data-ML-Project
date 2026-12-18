"""SQLAlchemy ORM models for uploaded CSV files and ML evaluation runs."""

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UploadedFile(Base):
    """Metadata and storage path for every uploaded CSV dataset."""

    __tablename__ = "uploaded_files"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_name: Mapped[str] = mapped_column(String(100), index=True)
    upload_type: Mapped[str] = mapped_column(String(20), index=True)  # "train" | "predict"
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(String(500))
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    runs: Mapped[list["EvaluationRun"]] = relationship(
        back_populates="uploaded_file",
        cascade="all, delete-orphan",
    )


class EvaluationRun(Base):
    """Persisted training or prediction run with accuracy metrics and confusion matrix."""

    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    uploaded_file_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("uploaded_files.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(100), index=True)
    model_used: Mapped[str] = mapped_column(String(120))
    task_type: Mapped[str] = mapped_column(String(50))
    run_type: Mapped[str] = mapped_column(String(20), index=True)  # "train" | "predict"
    version: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, index=True)

    evaluated_file: Mapped[str] = mapped_column(String(255))
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    raw_file: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    train_file: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    test_file: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    train_rows: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    test_rows: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_test_records: Mapped[int] = mapped_column(Integer, default=0)
    feature_count: Mapped[int] = mapped_column(Integer, default=0)
    processing_time_ms: Mapped[int] = mapped_column(Integer, default=0)

    train_accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    specificity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    f1_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    silhouette_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metrics_source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    flagged_pending_installments_2yr: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    cm_tp: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cm_fp: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cm_fn: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cm_tn: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    prediction_summary_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    cluster_counts_json: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    segment_profiles_json: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    predictions_preview_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    uploaded_file: Mapped[Optional[UploadedFile]] = relationship(back_populates="runs")
    test_records: Mapped[list["TestRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class TestRecord(Base):
    """Individual test row and its model prediction stored in SQLite."""

    __tablename__ = "test_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        index=True,
    )
    dataset_name: Mapped[str] = mapped_column(String(100), index=True)
    row_number: Mapped[int] = mapped_column(Integer, index=True)
    actual: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    predicted: Mapped[int] = mapped_column(Integer)
    predicted_label: Mapped[str] = mapped_column(String(60))
    confidence: Mapped[float] = mapped_column(Float)
    row_data_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    run: Mapped[EvaluationRun] = relationship(back_populates="test_records")
