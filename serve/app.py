"""
FastAPI inference service for the taxi trip anomaly detector.

Endpoints
---------
- GET  /health                            → health check
- POST /v1/models/taxi-anomaly:predict    → score raw trip(s), return anomaly_score + is_anomaly
- POST /v1/models/taxi-anomaly:explain    → score + per-feature delta breakdown

Environment variables
---------------------
MODEL_S3_ENDPOINT    S3-compatible endpoint (default: http://minio:9000)
MODEL_S3_BUCKET      Bucket name (default: dev-data)
MODEL_S3_KEY         Object key (default: models/taxi-anomaly/model.joblib)
AWS_ACCESS_KEY_ID    S3 credentials
AWS_SECRET_ACCESS_KEY
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager

import boto3
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model import ModelArtifact, load_model
from preprocessing import (
    FEATURE_NAMES,
    LOG1P_IDX,
    engineer_features,
    filter_valid_trips,
    get_feature_matrix,
    preprocess_trip,
)

logger = logging.getLogger(__name__)

# ── Globals (set during lifespan) ────────────────────────────────────────
artifact: ModelArtifact | None = None


def _load_from_s3() -> ModelArtifact:
    """Download the model artifact from MinIO/S3 and load it."""
    endpoint = os.environ.get("MODEL_S3_ENDPOINT", "http://minio:9000")
    bucket = os.environ.get("MODEL_S3_BUCKET", "dev-data")
    key = os.environ.get("MODEL_S3_KEY", "models/taxi-anomaly/model.joblib")

    logger.info("Downloading model from s3://%s/%s via %s", bucket, key, endpoint)

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minio"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minio123"),
    )

    with tempfile.NamedTemporaryFile(suffix=".joblib") as tmp:
        s3.download_file(bucket, key, tmp.name)
        return load_model(tmp.name)


def _process_trip(trip: dict) -> tuple[dict, float, bool]:
    """Run full preprocessing + scoring on a single raw trip dict.

    Returns:
        (filtered_row_dict, anomaly_score, is_anomaly)
    """
    row = preprocess_trip(trip)
    df = pd.DataFrame([row])
    df = filter_valid_trips(df)
    if df.empty:
        raise HTTPException(status_code=422, detail="Trip failed validation filters")

    df = engineer_features(df)
    X = get_feature_matrix(df)
    score = float(artifact.model.score_samples(X)[0])
    is_anomaly = score < artifact.threshold
    return df.iloc[0].to_dict(), score, is_anomaly


def _compute_deltas(trip_dict: dict) -> dict[str, float]:
    """Compute per-feature MAD-based deltas for a single trip.

    Uses the training-set medians/MADs stored in the artifact.
    """
    deltas = {}
    for i, name in enumerate(FEATURE_NAMES):
        val = trip_dict.get(name, 0.0)
        delta = (val - artifact.train_medians[i]) / artifact.train_mads[i]
        delta = max(-100.0, min(100.0, delta))
        deltas[f"{name}_delta"] = round(float(delta), 2)
    return deltas


# ── Request / Response models ────────────────────────────────────────────

class PredictRequest(BaseModel):
    instances: list[dict]

class Prediction(BaseModel):
    anomaly_score: float
    is_anomaly: bool
    threshold: float

class PredictResponse(BaseModel):
    predictions: list[Prediction]

class ExplainResponse(BaseModel):
    predictions: list[dict]  # Prediction fields + deltas


# ── Application lifespan ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global artifact
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger.info("Starting taxi anomaly inference service")
    artifact = _load_from_s3()
    logger.info("Model loaded — ready for inference")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Taxi Trip Anomaly Detector",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Routes ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": artifact is not None}


@app.post("/v1/models/taxi-anomaly:predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    results: list[Prediction] = []
    for trip in req.instances:
        _, score, is_anomaly = _process_trip(trip)
        results.append(Prediction(
            anomaly_score=round(score, 4),
            is_anomaly=is_anomaly,
            threshold=round(artifact.threshold, 4),
        ))
    return PredictResponse(predictions=results)


@app.post("/v1/models/taxi-anomaly:explain")
async def explain(req: PredictRequest):
    results: list[dict] = []
    for trip in req.instances:
        trip_dict, score, is_anomaly = _process_trip(trip)
        deltas = _compute_deltas(trip_dict)
        results.append({
            "anomaly_score": round(score, 4),
            "is_anomaly": is_anomaly,
            "threshold": round(artifact.threshold, 4),
            "deltas": deltas,
        })
    return {"predictions": results}
