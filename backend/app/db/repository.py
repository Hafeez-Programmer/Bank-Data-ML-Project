"""Database repository helpers for saving and querying uploaded CSVs and ML runs."""

import math
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from app.db.models import EvaluationRun, TestRecord, UploadedFile


def _json_safe_value(val: Any) -> Any:
    """Convert numpy/pandas values and NaN/Inf into JSON-serializable primitives."""
    if val is None:
        return None
    if hasattr(val, "item"):
        try:
            val = val.item()
        except Exception:
            pass
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(val, (str, int, bool)):
        return val
    return str(val)


def sanitize_row_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe copy of a CSV row dictionary."""
    return {str(k): _json_safe_value(v) for k, v in row.items()}


def run_to_dict(run: EvaluationRun) -> dict[str, Any]:
    """Convert an EvaluationRun ORM row back into an EvaluationResponse-compatible dict."""
    metrics: Optional[dict[str, float]] = None
    if run.accuracy is not None:
        metrics = {
            "accuracy": run.accuracy,
            "precision": run.precision or 0.0,
            "recall": run.recall or 0.0,
            "specificity": run.specificity or 0.0,
            "f1_score": run.f1_score or 0.0,
        }

    confusion_matrix: Optional[dict[str, int]] = None
    if run.cm_tp is not None:
        confusion_matrix = {
            "tp": run.cm_tp,
            "fp": run.cm_fp or 0,
            "fn": run.cm_fn or 0,
            "tn": run.cm_tn or 0,
        }

    payload: dict[str, Any] = {
        "run_id": run.id,
        "file_id": run.uploaded_file_id,
        "run_type": run.run_type,
        "original_filename": (
            run.uploaded_file.original_filename if run.uploaded_file else run.evaluated_file
        ),
        "dataset_name": run.dataset_name,
        "model_used": run.model_used,
        "task_type": run.task_type,
        "evaluated_file": run.evaluated_file,
        "is_simulated": run.is_simulated,
        "version": run.version,
        "timestamp": run.created_at.isoformat() if run.created_at else None,
        "raw_file": run.raw_file,
        "train_file": run.train_file,
        "test_file": run.test_file,
        "train_rows": run.train_rows,
        "test_rows": run.test_rows,
        "train_accuracy": run.train_accuracy,
        "metrics_source": run.metrics_source,
        "summary": {
            "total_test_records": run.total_test_records,
            "feature_count": run.feature_count,
            "processing_time_ms": run.processing_time_ms,
        },
        "metrics": metrics,
        "confusion_matrix": confusion_matrix,
        "predictions_preview": run.predictions_preview_json or [],
    }

    if run.prediction_summary_json is not None:
        payload["prediction_summary"] = run.prediction_summary_json
    if run.silhouette_score is not None:
        payload["silhouette_score"] = run.silhouette_score
    if run.flagged_pending_installments_2yr is not None:
        payload["flagged_pending_installments_2yr"] = run.flagged_pending_installments_2yr
    if run.cluster_counts_json is not None:
        payload["cluster_counts"] = run.cluster_counts_json
    if run.segment_profiles_json is not None:
        payload["segment_profiles"] = run.segment_profiles_json

    return payload


def next_version_label(db: Session, dataset_id: str) -> str:
    """Compute the next sequential version tag (v1, v2, ...) for a dataset."""
    count = db.scalar(
        select(func.count(EvaluationRun.id)).where(
            EvaluationRun.dataset_name == dataset_id,
            EvaluationRun.run_type == "train",
        )
    )
    return f"v{(count or 0) + 1}"


def save_evaluation_run(
    db: Session,
    *,
    upload_type: str,
    original_filename: str,
    stored_filename: str,
    file_path: Path,
    file_size_bytes: int,
    row_count: int,
    payload: dict[str, Any],
    test_records: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Persist an uploaded CSV, evaluation metrics, confusion matrix, and all test rows."""
    uploaded_file = UploadedFile(
        dataset_name=payload["dataset_name"],
        upload_type=upload_type,
        original_filename=original_filename,
        stored_filename=stored_filename,
        file_path=str(file_path),
        file_size_bytes=file_size_bytes,
        row_count=row_count,
    )
    db.add(uploaded_file)
    db.flush()

    summary = payload.get("summary") or {}
    metrics = payload.get("metrics") or {}
    cm = payload.get("confusion_matrix") or {}

    run = EvaluationRun(
        uploaded_file_id=uploaded_file.id,
        dataset_name=payload["dataset_name"],
        model_used=payload["model_used"],
        task_type=payload["task_type"],
        run_type=upload_type,
        version=payload.get("version"),
        evaluated_file=payload["evaluated_file"],
        is_simulated=bool(payload.get("is_simulated", False)),
        raw_file=payload.get("raw_file"),
        train_file=payload.get("train_file"),
        test_file=payload.get("test_file"),
        train_rows=payload.get("train_rows"),
        test_rows=payload.get("test_rows"),
        total_test_records=int(summary.get("total_test_records", 0)),
        feature_count=int(summary.get("feature_count", 0)),
        processing_time_ms=int(summary.get("processing_time_ms", 0)),
        train_accuracy=payload.get("train_accuracy"),
        accuracy=metrics.get("accuracy") if metrics else None,
        precision=metrics.get("precision") if metrics else None,
        recall=metrics.get("recall") if metrics else None,
        specificity=metrics.get("specificity") if metrics else None,
        f1_score=metrics.get("f1_score") if metrics else None,
        silhouette_score=payload.get("silhouette_score"),
        metrics_source=payload.get("metrics_source"),
        flagged_pending_installments_2yr=payload.get("flagged_pending_installments_2yr"),
        cm_tp=cm.get("tp") if cm else None,
        cm_fp=cm.get("fp") if cm else None,
        cm_fn=cm.get("fn") if cm else None,
        cm_tn=cm.get("tn") if cm else None,
        prediction_summary_json=payload.get("prediction_summary"),
        cluster_counts_json=payload.get("cluster_counts"),
        segment_profiles_json=payload.get("segment_profiles"),
        predictions_preview_json=payload.get("predictions_preview") or [],
    )
    db.add(run)
    db.flush()

    if test_records:
        chunk_size = 2000
        for start_idx in range(0, len(test_records), chunk_size):
            chunk = test_records[start_idx : start_idx + chunk_size]
            mappings = [
                {
                    "run_id": run.id,
                    "dataset_name": payload["dataset_name"],
                    "row_number": int(rec["row_number"]),
                    "actual": rec.get("actual"),
                    "predicted": int(rec["predicted"]),
                    "predicted_label": str(rec["predicted_label"]),
                    "confidence": float(rec["confidence"]),
                    "row_data_json": sanitize_row_dict(rec.get("row_data") or {}),
                }
                for rec in chunk
            ]
            db.execute(insert(TestRecord), mappings)

    db.commit()
    db.refresh(run)
    return run_to_dict(run)


def get_versions_for_dataset(db: Session, dataset_id: str) -> list[dict[str, Any]]:
    """Return all trained versions (v1, v2, ...) for a dataset in chronological order."""
    runs = db.scalars(
        select(EvaluationRun)
        .where(
            EvaluationRun.dataset_name == dataset_id,
            EvaluationRun.run_type == "train",
        )
        .order_by(EvaluationRun.id.asc())
    ).all()
    return [run_to_dict(run) for run in runs]


def get_history_for_dataset(db: Session, dataset_id: str) -> list[dict[str, Any]]:
    """Return all saved training and prediction runs for a dataset (newest first)."""
    runs = db.scalars(
        select(EvaluationRun)
        .where(EvaluationRun.dataset_name == dataset_id)
        .order_by(EvaluationRun.id.desc())
    ).all()
    return [run_to_dict(run) for run in runs]


def get_uploaded_files(db: Session, dataset_id: Optional[str] = None) -> list[dict[str, Any]]:
    """Return metadata for all uploaded CSV files saved in SQLite."""
    stmt = select(UploadedFile).order_by(UploadedFile.id.desc())
    if dataset_id:
        stmt = stmt.where(UploadedFile.dataset_name == dataset_id)
    files = db.scalars(stmt).all()
    return [
        {
            "id": f.id,
            "dataset_name": f.dataset_name,
            "upload_type": f.upload_type,
            "original_filename": f.original_filename,
            "stored_filename": f.stored_filename,
            "file_size_bytes": f.file_size_bytes,
            "row_count": f.row_count,
            "uploaded_at": f.uploaded_at.isoformat() if f.uploaded_at else None,
        }
        for f in files
    ]


def get_uploaded_file_by_id(db: Session, file_id: int) -> Optional[UploadedFile]:
    """Fetch a single uploaded CSV file record by ID."""
    return db.get(UploadedFile, file_id)


def get_test_records_for_run(
    db: Session,
    run_id: int,
    *,
    page: int = 1,
    page_size: int = 25,
) -> Optional[dict[str, Any]]:
    """Return paginated individual test rows saved in SQLite for a given run."""
    run = db.get(EvaluationRun, run_id)
    if run is None:
        return None

    total = int(
        db.scalar(select(func.count(TestRecord.id)).where(TestRecord.run_id == run_id)) or 0
    )
    offset = (page - 1) * page_size
    rows = db.scalars(
        select(TestRecord)
        .where(TestRecord.run_id == run_id)
        .order_by(TestRecord.row_number.asc())
        .offset(offset)
        .limit(page_size)
    ).all()

    return {
        "run_id": run_id,
        "dataset_name": run.dataset_name,
        "task_type": run.task_type,
        "evaluated_file": run.evaluated_file,
        "total": total,
        "page": page,
        "page_size": page_size,
        "records": [
            {
                "id": r.id,
                "row_number": r.row_number,
                "actual": r.actual,
                "predicted": r.predicted,
                "predicted_label": r.predicted_label,
                "confidence": r.confidence,
                "row_data": r.row_data_json or {},
            }
            for r in rows
        ],
    }


def iter_all_test_records_for_run(db: Session, run_id: int) -> list[TestRecord]:
    """Return all TestRecord rows for a given run in row_number order."""
    return list(
        db.scalars(
            select(TestRecord)
            .where(TestRecord.run_id == run_id)
            .order_by(TestRecord.row_number.asc())
        ).all()
    )


def clear_dataset_runs(db: Session, dataset_id: str) -> None:
    """Delete all saved test records, runs, and uploaded file records for a single dataset."""
    db.execute(delete(TestRecord).where(TestRecord.dataset_name == dataset_id))
    db.execute(delete(EvaluationRun).where(EvaluationRun.dataset_name == dataset_id))
    db.execute(delete(UploadedFile).where(UploadedFile.dataset_name == dataset_id))
    db.commit()


def clear_all_db_records(db: Session) -> None:
    """Delete all rows from test_records, evaluation_runs, and uploaded_files."""
    db.execute(delete(TestRecord))
    db.execute(delete(EvaluationRun))
    db.execute(delete(UploadedFile))
    db.commit()
