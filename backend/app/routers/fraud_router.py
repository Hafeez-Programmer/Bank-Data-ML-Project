"""API router for Credit Card Fraud 1D-CNN inference."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.response_schemas import EvaluationResponse
from app.services.inference_service import model_registry

router = APIRouter(prefix="/api/v1/predict", tags=["Fraud Detection"])


async def _handle_fraud_upload(file: UploadFile) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    contents = await file.read()
    return model_registry.evaluate_fraud(contents, file.filename)


@router.post("/fraud-cnn", response_model=EvaluationResponse)
async def predict_fraud_cnn(file: UploadFile = File(...)) -> dict:
    """Evaluate an uploaded test CSV using the trained 1D-CNN fraud model."""
    return await _handle_fraud_upload(file)


@router.post("/fraud-knn", response_model=EvaluationResponse)
async def predict_fraud_knn_alias(file: UploadFile = File(...)) -> dict:
    """Compatibility alias for blueprint /fraud-knn endpoint."""
    return await _handle_fraud_upload(file)
