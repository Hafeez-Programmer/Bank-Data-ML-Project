"""API router for Decision Tree Loan Approval classification inference."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.response_schemas import EvaluationResponse
from app.services.inference_service import model_registry

router = APIRouter(prefix="/api/v1/predict", tags=["Supervised"])


@router.post("/loan-supervised", response_model=EvaluationResponse)
async def predict_loan_supervised(file: UploadFile = File(...)) -> dict:
    """Evaluate an uploaded test CSV using the trained Decision Tree pipeline."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    contents = await file.read()
    return model_registry.evaluate_supervised(contents, file.filename)
