"""FastAPI application entrypoint with lifespan model loading and CORS."""

from contextlib import asynccontextmanager
from pathlib import Path
import sys

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.db.database import init_db
from app.routers import (
    clustering_router,
    fraud_router,
    history_router,
    supervised_router,
    training_router,
)
from app.schemas.response_schemas import HealthResponse
from app.services.inference_service import model_registry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    model_registry.load_models()
    yield


app = FastAPI(
    title="IDS Bank Data ML API",
    description="FastAPI inference backend for Fraud 1D-CNN, K-Means Clustering, and Decision Tree.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(clustering_router.router)
app.include_router(supervised_router.router)
app.include_router(fraud_router.router)
app.include_router(training_router.router)
app.include_router(history_router.router)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Verify FastAPI server status and loaded model artifacts."""
    return HealthResponse(
        status="ok",
        loaded_models=model_registry.loaded_model_names(),
    )
