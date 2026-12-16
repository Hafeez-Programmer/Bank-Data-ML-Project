"""API router for raw dataset upload, automatic train/test splitting, training, and versioning."""

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.schemas.response_schemas import EvaluationResponse
from app.services.training_service import (
    clear_versions,
    get_versions,
    reset_all_datasets_and_versions,
    train_from_raw_upload,
)

router = APIRouter(prefix="/api/v1", tags=["Training & Versioning"])


@router.post("/train/{dataset_id}", response_model=EvaluationResponse)
async def upload_raw_and_train(
    dataset_id: str,
    file: UploadFile = File(...),
    test_size: float = Query(0.2, ge=0.1, le=0.5),
) -> dict:
    """Save raw CSV to data/raw/, split into data/train/ & data/test/, train model, and record version."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    contents = await file.read()
    return train_from_raw_upload(dataset_id, contents, file.filename, test_size=test_size)


@router.get("/versions/{dataset_id}")
async def list_dataset_versions(dataset_id: str) -> dict:
    """List all trained versions (v1, v2, ...) for a dataset/model."""
    return {"dataset_name": dataset_id, "versions": get_versions(dataset_id)}


@router.delete("/versions/{dataset_id}")
async def reset_dataset_versions(dataset_id: str) -> dict:
    """Clear stored version history for a dataset/model."""
    clear_versions(dataset_id)
    return {"dataset_name": dataset_id, "versions": []}


@router.post("/reset")
async def reset_dashboard() -> dict:
    """Remove all CSV datasets from raw/train/test and clear all version history."""
    reset_all_datasets_and_versions()
    return {"status": "reset", "versions": []}
