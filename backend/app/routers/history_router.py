"""API router for querying SQLite evaluation history, test records, and downloading CSVs."""

import csv
import io
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.repository import (
    get_history_for_dataset,
    get_test_records_for_run,
    get_uploaded_file_by_id,
    get_uploaded_files,
    iter_all_test_records_for_run,
)

router = APIRouter(prefix="/api/v1", tags=["Database History & Files"])


@router.get("/history/{dataset_id}")
async def list_dataset_history(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    """Return all saved training and prediction runs for a dataset from SQLite."""
    return {"dataset_name": dataset_id, "runs": get_history_for_dataset(db, dataset_id)}


@router.get("/runs/{run_id}/records")
async def list_run_test_records(
    run_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict:
    """Return paginated individual test rows saved in SQLite for a given run."""
    payload = get_test_records_for_run(db, run_id, page=page, page_size=page_size)
    if payload is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return payload


@router.get("/runs/{run_id}/test-csv")
async def export_run_test_records_csv(run_id: int, db: Session = Depends(get_db)) -> StreamingResponse:
    """Export all individual test rows and predictions stored in SQLite for a run as CSV."""
    records = iter_all_test_records_for_run(db, run_id)
    if not records:
        raise HTTPException(status_code=404, detail="No test records found in SQLite for this run.")

    feature_keys: list[str] = list((records[0].row_data_json or {}).keys())
    fieldnames = ["row_number", "actual", "predicted", "predicted_label", "confidence", *feature_keys]

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        row = {
            **(rec.row_data_json or {}),
            "row_number": rec.row_number,
            "actual": rec.actual if rec.actual is not None else "",
            "predicted": rec.predicted,
            "predicted_label": rec.predicted_label,
            "confidence": rec.confidence,
        }
        writer.writerow(row)

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="run_{run_id}_test_records.csv"'},
    )


@router.get("/files")
async def list_saved_csv_files(
    dataset_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> dict:
    """List metadata for all uploaded CSV datasets saved in SQLite."""
    return {"files": get_uploaded_files(db, dataset_id=dataset_id)}


@router.get("/files/{file_id}/download")
async def download_saved_csv(file_id: int, db: Session = Depends(get_db)) -> FileResponse:
    """Download an uploaded CSV file recorded in SQLite."""
    record = get_uploaded_file_by_id(db, file_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Uploaded CSV record not found.")

    path = Path(record.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Saved CSV file no longer exists on disk.")

    return FileResponse(
        path=path,
        media_type="text/csv",
        filename=record.original_filename,
    )
