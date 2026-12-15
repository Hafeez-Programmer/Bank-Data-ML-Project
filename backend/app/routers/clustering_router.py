"""API router for K-Means Loan Clustering inference."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas.response_schemas import EvaluationResponse
from app.services.inference_service import model_registry

router = APIRouter(prefix="/api/v1/predict", tags=["Clustering"])


@router.post("/loan-clustering", response_model=EvaluationResponse)
async def predict_loan_clustering(file: UploadFile = File(...)) -> dict:
    """Evaluate an uploaded test CSV using the trained 2-cluster K-Means pipeline."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    contents = await file.read()
    return model_registry.evaluate_clustering(contents, file.filename)
