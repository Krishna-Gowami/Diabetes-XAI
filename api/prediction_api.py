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
from pydantic import BaseModel, Field, validator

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
    GlucoseLevel:             float = Field(..., ge=44, le=500,  description="Blood glucose mg/dL")
    HbA1c:                    float = Field(..., ge=3.5, le=14,  description="HbA1c %")
    FastingGlucose:           float = Field(..., ge=60, le=400,  description="Fasting glucose mg/dL")
    LipidLevel:               float = Field(..., ge=50, le=600,  description="Lipid level mg/dL")
    BMI:                      float = Field(..., ge=10, le=70,   description="Body mass index")
    Age:                      int   = Field(..., ge=1, le=120,   description="Age in years")
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=2.5,   description="Hereditary risk score")
    FamilyHistoryDiabetes:    int   = Field(..., ge=0, le=1)
    Hypertension:             int   = Field(..., ge=0, le=1)
    HighCholesterol:          int   = Field(..., ge=0, le=1)
    HeartDiseaseHistory:      int   = Field(..., ge=0, le=1)
    SmokingStatus:            str   = Field(...,                  description="never | former | current")
    FruitsVeggies:            int   = Field(..., ge=0, le=1)
    GenHealth:                int   = Field(..., ge=1, le=5,     description="1=excellent…5=poor")
    DiffWalk:                 int   = Field(..., ge=0, le=1)
    Income:                   int   = Field(..., ge=1, le=8)

    @validator("SmokingStatus")
    def validate_smoking(cls, v: str) -> str:
        allowed = {"never", "former", "current"}
        if v.lower() not in allowed:
            raise ValueError(f"SmokingStatus must be one of {allowed}")
        return v.lower()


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
