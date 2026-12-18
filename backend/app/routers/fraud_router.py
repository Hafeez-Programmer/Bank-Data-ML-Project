"""API router for Credit Card Fraud 1D-CNN inference."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.response_schemas import EvaluationResponse
from app.services.inference_service import model_registry, persist_prediction_run

router = APIRouter(prefix="/api/v1/predict", tags=["Fraud Detection"])


async def _handle_fraud_upload(file: UploadFile, db: Session) -> dict:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    contents = await file.read()
    result = model_registry.evaluate_fraud(contents, file.filename)
    return persist_prediction_run(db, result, contents, file.filename)


@router.post("/fraud-cnn", response_model=EvaluationResponse)
async def predict_fraud_cnn(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict:
    """Evaluate an uploaded test CSV using the trained 1D-CNN fraud model."""
    return await _handle_fraud_upload(file, db)


@router.post("/fraud-knn", response_model=EvaluationResponse)
async def predict_fraud_knn_alias(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict:
    """Compatibility alias for blueprint /fraud-knn endpoint."""
    return await _handle_fraud_upload(file, db)
