"""
FastAPI Inference Service for the IEEE CIS Fraud Detection model.

Endpoints:
  POST /predict       — run fraud inference, return probability + SHAP explanation
  POST /update_drift  — update the data drift score gauge (called by simulate_drift.py)
  GET  /metrics       — Prometheus metrics scrape endpoint
  GET  /health        — liveness probe
"""

import os
import time
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from pydantic import BaseModel

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Prometheus Metrics ────────────────────────────────────────────────────────
PREDICTION_REQUESTS  = Counter(
    'prediction_requests_total',
    'Total number of prediction requests'
)
PREDICTION_LATENCY   = Histogram(
    'prediction_latency_seconds',
    'Prediction request latency in seconds',
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
)
FRAUD_PREDICTIONS    = Counter(
    'fraud_predictions_total',
    'Total number of transactions predicted as fraud'
)
ERROR_REQUESTS       = Counter(
    'error_requests_total',
    'Total number of failed prediction requests'
)
MODEL_RECALL         = Gauge(
    'model_recall_gauge',
    'Current model recall on labeled feedback window'
)
FALSE_POSITIVE_RATE  = Gauge(
    'false_positive_rate_gauge',
    'Current model false positive rate'
)
DATA_DRIFT_SCORE     = Gauge(
    'data_drift_score',
    'Evidently data drift score (0=no drift, 1=full drift)'
)

# ── Global model state ────────────────────────────────────────────────────────
MODEL = None
EXPLAINER = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, EXPLAINER
    model_path = os.getenv('MODEL_PATH', '/tmp/production_model.joblib')
    logger.info(f"Loading model from {model_path}")
    try:
        MODEL = joblib.load(model_path)
        logger.info("Model loaded successfully.")
        # Build a lightweight SHAP explainer (TreeExplainer for boosting models)
        try:
            EXPLAINER = shap.Explainer(MODEL)
            logger.info("SHAP explainer initialised.")
        except Exception as e:
            logger.warning(f"SHAP explainer init failed (non-fatal): {e}")
    except FileNotFoundError:
        logger.warning(f"Model file not found at {model_path}. /predict will fail until model is loaded.")
    yield
    logger.info("Shutting down inference service.")


app = FastAPI(
    title="Fraud Detection Inference API",
    description="Serves the IEEE CIS fraud detection model with Prometheus observability.",
    version="1.0.0",
    lifespan=lifespan
)


# ── Request / Response schemas ────────────────────────────────────────────────
class TransactionFeatures(BaseModel):
    features: Dict[str, Any]

class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    shap_explanation: Dict[str, float]


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TransactionFeatures):
    if MODEL is None:
        ERROR_REQUESTS.inc()
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    PREDICTION_REQUESTS.inc()
    start = time.time()

    try:
        df = pd.DataFrame([request.features])
        # Coerce all columns to numeric; unknown categoricals become NaN
        df = df.apply(pd.to_numeric, errors='coerce').fillna(0)

        proba = float(MODEL.predict_proba(df)[0][1])
        is_fraud = proba >= 0.5

        if is_fraud:
            FRAUD_PREDICTIONS.inc()

        # SHAP explanation (best-effort)
        shap_vals: Dict[str, float] = {}
        if EXPLAINER is not None:
            try:
                sv = EXPLAINER(df)
                # sv.values shape: (1, n_features) or (1, n_features, 2) for multi-output
                vals = sv.values[0]
                if vals.ndim == 2:          # multi-output — take the fraud class column
                    vals = vals[:, 1]
                shap_vals = {
                    col: round(float(v), 6)
                    for col, v in zip(df.columns, vals)
                }
            except Exception as e:
                logger.warning(f"SHAP explanation failed: {e}")

        elapsed = time.time() - start
        PREDICTION_LATENCY.observe(elapsed)

        return PredictionResponse(
            fraud_probability=round(proba, 6),
            is_fraud=is_fraud,
            shap_explanation=shap_vals
        )

    except Exception as e:
        ERROR_REQUESTS.inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class DriftUpdate(BaseModel):
    drift_score: float
    recall: float = -1.0
    fpr: float = -1.0


@app.post("/update_drift")
def update_drift(payload: DriftUpdate):
    """Side-channel endpoint for simulate_drift.py to push Evidently scores."""
    DATA_DRIFT_SCORE.set(payload.drift_score)
    if payload.recall >= 0:
        MODEL_RECALL.set(payload.recall)
    if payload.fpr >= 0:
        FALSE_POSITIVE_RATE.set(payload.fpr)
    logger.info(
        f"Drift update — score={payload.drift_score:.4f}, "
        f"recall={payload.recall:.4f}, fpr={payload.fpr:.4f}"
    )
    return {"status": "updated"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
