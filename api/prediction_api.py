"""
FastAPI prediction API — serves inference pipeline over HTTP.

Endpoints:
  POST /predict       — predict + SHAP explanation
  GET  /health        — liveness probe
  GET  /model-info    — loaded model metadata

Run with:
  uvicorn api.prediction_api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from pipelines.inference_pipeline import run_inference, get_artifacts
from src.utils.logger import get_api_logger

log = get_api_logger()

# ── Load config ────────────────────────────────────────────────────────────────
with open("config/config.yaml", encoding="utf-8") as f:
    _CFG = yaml.safe_load(f)

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Diabetes XAI Prediction API",
    version="2.0.0",
    description="Diabetes risk prediction with SHAP Explainable AI",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CFG["api"]["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response schemas ─────────────────────────────────────────────────
class PatientInput(BaseModel):
    HighBP:              int = Field(..., ge=0, le=1)
    HighChol:            int = Field(..., ge=0, le=1)
    CholCheck:           int = Field(..., ge=0, le=1)
    BMI:                 int = Field(..., ge=12, le=98)
    Smoker:              int = Field(..., ge=0, le=1)
    Stroke:              int = Field(..., ge=0, le=1)
    HeartDiseaseorAttack:int = Field(..., ge=0, le=1)
    PhysActivity:        int = Field(..., ge=0, le=1)
    Fruits:              int = Field(..., ge=0, le=1)
    Veggies:             int = Field(..., ge=0, le=1)
    HvyAlcoholConsump:   int = Field(..., ge=0, le=1)
    AnyHealthcare:       int = Field(..., ge=0, le=1)
    NoDocbcCost:         int = Field(..., ge=0, le=1)
    GenHlth:             int = Field(..., ge=1, le=5)
    MentHlth:            int = Field(..., ge=0, le=30)
    PhysHlth:            int = Field(..., ge=0, le=30)
    DiffWalk:            int = Field(..., ge=0, le=1)
    Sex:                 int = Field(..., ge=0, le=1)
    Age:                 int = Field(..., ge=1, le=13)
    Education:           int = Field(..., ge=1, le=6)
    Income:              int = Field(..., ge=1, le=8)


class PredictionResponse(BaseModel):
    predicted_class:      int
    diagnosis:            str
    probabilities:        dict
    confidence:           float
    inference_time_ms:    float
    total_inference_ms:   float
    shap_top_features:    Optional[list] = None
    explanation:          Optional[dict] = None


# ── Middleware — request timing log ────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - t0) * 1000
    log.info("%s %s -> %d  [%.1f ms]", request.method, request.url.path, response.status_code, elapsed)
    return response


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health_check() -> dict:
    return {"status": "ok", "version": "2.0.0"}


@app.get("/model-info", tags=["System"])
def model_info() -> dict:
    artifacts = get_artifacts()
    eval_report = artifacts.get("evaluation_report", {})
    return {
        "best_model": eval_report.get("best_model", "unknown"),
        "feature_count": len(artifacts["feature_columns"]),
        "features": artifacts["feature_columns"],
        "evaluation": eval_report.get("models", {}),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_endpoint(patient: PatientInput) -> dict:
    try:
        result = run_inference(patient.dict())
        return result
    except Exception as exc:
        log.error("Prediction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled error on %s: %s", request.url, exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
