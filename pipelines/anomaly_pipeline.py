"""
Orchestration script for the taxi trip anomaly detection pipeline.

Pipeline Stages
===============
1. Resolve input (local parquet directory and/or MinIO prefix).
2. Load + prepare training data (features module).
3. Load + prepare scoring data (features module).
4. Optionally subsample for fast iteration (--sample).
5. Train Isolation Forest on training data (model module).
6. Compute anomaly threshold from training-set scores (model module).
7. Save model artifact locally + optionally upload to MinIO/S3.
8. Score scoring-month trips and flag anomalies (model module).
9. Compute explainability deltas for each flagged trip (deltas module).
10. Persist flagged trips + vectors + payloads to Qdrant (qdrant_io module).

Usage
=====
    python anomaly_pipeline.py \\
        --data-dir /path/to/parquets \\
        --train-start 2025-01 --train-end 2025-12 \\
        --score-month 2026-01 \\
        --contamination 0.02 \\
        --model-save-path ./model_artifact/model.joblib \\
        --model-upload-url s3://dev-data/models/taxi-anomaly/model.joblib

OpenShift / MinIO:

    python anomaly_pipeline.py \\
        --s3-bucket data --s3-prefix tlc-trip-data \\
        --data-dir /tmp/tlc-trip-data \\
        --train-start 2025-10 --train-end 2025-12 \\
        --score-month 2026-01 \\
        --sample 50000 \\
        --model-upload-url s3://dev-data/models/taxi-anomaly/model.joblib
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from deltas import compute_deltas_from_stats
from features import FEATURE_NAMES, prepare_data
from model import (
    ModelArtifact,
    compute_threshold,
    flag_anomalies,
    load_model,
    save_model,
    score_trips,
    train_isolation_forest,
)
from qdrant_io import (
    build_payloads,
    ensure_collection,
    get_client,
    upsert_anomalies,
)
from s3_io import download_file, download_trip_parquets, get_client as get_s3_client
from s3_io import parse_s3_url, upload_file

logger = logging.getLogger(__name__)


def _setup_logging(verbosity: int = 0) -> None:
    """Configure root logger with a simple console handler.

    Level mapping:
        verbosity=0 → INFO (default)
        verbosity=1 → DEBUG
    """
    level = logging.DEBUG if verbosity > 0 else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _subsample(
    df: pd.DataFrame,
    X: np.ndarray,
    sample: int | None,
    label: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    if not sample or len(df) <= sample:
        return df, X
    idx = np.random.RandomState(42).choice(len(df), sample, replace=False)
    logger.info("Subsampled %s to %d rows", label, sample)
    return df.iloc[idx].reset_index(drop=True), X[idx]


def _build_artifact(
    model,
    threshold: float,
    df_train: pd.DataFrame,
    contamination: float,
) -> ModelArtifact:
    raw_train_vals = df_train[FEATURE_NAMES].values
    train_medians = np.median(raw_train_vals, axis=0)
    train_mads = np.median(np.abs(raw_train_vals - train_medians), axis=0)
    train_mads = np.where(train_mads == 0, 1.0, train_mads)
    return ModelArtifact(
        model=model,
        threshold=threshold,
        train_medians=train_medians,
        train_mads=train_mads,
        feature_names=FEATURE_NAMES,
        logp_idx=[1, 2, 3, 4, 5, 6],
        contamination=contamination,
    )


def resolve_data_dir(
    data_dir: str,
    s3_bucket: str | None,
    s3_prefix: str,
    start_ym: str,
    end_ym: str,
    trip_types: list[str],
) -> Path:
    """Return a local directory of parquet files, downloading from MinIO when asked."""
    dest = Path(data_dir)
    if s3_bucket:
        if dest.name == "__local__" or not dest.is_absolute():
            dest = Path(data_dir if data_dir != "__local__" else "/tmp/tlc-trip-data")
        dest.mkdir(parents=True, exist_ok=True)
        client = get_s3_client()
        download_trip_parquets(
            client, s3_bucket, s3_prefix, dest, start_ym, end_ym, trip_types
        )
        return dest
    if not dest.is_dir():
        raise FileNotFoundError(f"Data directory not found: {dest}")
    return dest


def persist_model(
    artifact: ModelArtifact,
    model_save_path: str | None,
    model_upload_url: str | None,
) -> str | None:
    """Save locally and/or upload to S3. Returns the S3 URI when uploaded."""
    if not model_save_path and not model_upload_url:
        return None

    if model_save_path:
        save_model(artifact, model_save_path)

    if not model_upload_url:
        return None

    bucket, key = parse_s3_url(model_upload_url)
    local_tmp = Path(model_save_path) if model_save_path else Path("/tmp/model_artifact.joblib")
    if not model_save_path:
        save_model(artifact, local_tmp)
    uri = upload_file(get_s3_client(), local_tmp, bucket, key)
    logger.info("Model artifact uploaded to %s", uri)
    return uri


@dataclass
class TrainResult:
    artifact: ModelArtifact
    n_train: int
    threshold: float
    model_uri: str | None


def train(
    data_dir: str,
    train_start: str,
    train_end: str,
    trip_types: list[str],
    contamination: float = 0.02,
    sample: int | None = None,
    anomaly_threshold: float | None = None,
    model_save_path: str | None = None,
    model_upload_url: str | None = None,
) -> TrainResult:
    """Train Isolation Forest and optionally persist the ModelArtifact."""
    logger.info("Loading training data (%s → %s)", train_start, train_end)
    df_train, X_train = prepare_data(data_dir, train_start, train_end, trip_types)
    df_train, X_train = _subsample(df_train, X_train, sample, "training")
    logger.info("Training set: %d trips, feature matrix %s", len(df_train), X_train.shape)

    logger.info("Training Isolation Forest (contamination=%.3f)", contamination)
    model = train_isolation_forest(X_train, contamination=contamination)
    train_scores = score_trips(model, X_train)
    threshold = (
        anomaly_threshold
        if anomaly_threshold is not None
        else compute_threshold(train_scores, contamination)
    )
    logger.info("Anomaly threshold: %.4f", threshold)

    artifact = _build_artifact(model, threshold, df_train, contamination)
    model_uri = persist_model(artifact, model_save_path, model_upload_url)
    return TrainResult(
        artifact=artifact,
        n_train=len(df_train),
        threshold=threshold,
        model_uri=model_uri,
    )


@dataclass
class ScoreResult:
    n_scored: int
    n_flagged: int
    threshold: float


def score_and_persist(
    data_dir: str,
    score_month: str,
    trip_types: list[str],
    artifact: ModelArtifact,
    sample: int | None = None,
    qdrant_url: str = "http://localhost:6333",
) -> ScoreResult:
    """Score a month, compute deltas from artifact stats, and upsert Qdrant."""
    logger.info("Loading scoring data (%s)", score_month)
    df_score, X_score = prepare_data(data_dir, score_month, score_month, trip_types)
    df_score, X_score = _subsample(df_score, X_score, sample, "scoring")
    logger.info("Scoring set: %d trips, feature matrix %s", len(df_score), X_score.shape)

    scores = score_trips(artifact.model, X_score)
    flags = flag_anomalies(scores, threshold=artifact.threshold)
    n_flagged = int(flags.sum())
    pct = n_flagged / len(flags) * 100 if len(flags) else 0.0
    logger.info("Flagged %d / %d trips (%.2f%%)", n_flagged, len(flags), pct)

    if n_flagged == 0:
        logger.info("No anomalies flagged — nothing to write to Qdrant.")
        return ScoreResult(n_scored=len(flags), n_flagged=0, threshold=artifact.threshold)

    df_anomalies = df_score[flags].copy().reset_index(drop=True)
    anomaly_scores = scores[flags]
    X_anomalies = X_score[flags]
    raw_anomalies = df_anomalies[FEATURE_NAMES].values
    deltas_df = compute_deltas_from_stats(
        raw_anomalies,
        artifact.train_medians,
        artifact.train_mads,
        FEATURE_NAMES,
    )

    logger.info("Writing %d anomalies to Qdrant (%s)", n_flagged, qdrant_url)
    client = get_client(qdrant_url)
    ensure_collection(client)
    payloads = build_payloads(df_anomalies, deltas_df, anomaly_scores, artifact.threshold)
    upsert_anomalies(client, df_anomalies, X_anomalies, payloads)
    logger.info("Pipeline finished successfully — %d anomalies written to Qdrant", n_flagged)
    return ScoreResult(
        n_scored=len(flags),
        n_flagged=n_flagged,
        threshold=artifact.threshold,
    )


def load_artifact(model_path: str | None = None, model_s3_url: str | None = None) -> ModelArtifact:
    """Load a ModelArtifact from a local path or s3:// URI."""
    if model_path:
        return load_model(model_path)
    if not model_s3_url:
        raise ValueError("Provide model_path or model_s3_url")
    bucket, key = parse_s3_url(model_s3_url)
    tmp = Path(tempfile.mkstemp(suffix=".joblib")[1])
    download_file(get_s3_client(), bucket, key, tmp)
    return load_model(tmp)


def run(args: argparse.Namespace) -> None:
    trip_types = list(args.trip_types)
    start_ym = min(args.train_start, args.score_month)
    end_ym = max(args.train_end, args.score_month)
    data_dir = resolve_data_dir(
        args.data_dir,
        args.s3_bucket,
        args.s3_prefix,
        start_ym,
        end_ym,
        trip_types,
    )

    train_result = train(
        data_dir=str(data_dir),
        train_start=args.train_start,
        train_end=args.train_end,
        trip_types=trip_types,
        contamination=args.contamination,
        sample=args.sample,
        anomaly_threshold=args.anomaly_threshold,
        model_save_path=args.model_save_path,
        model_upload_url=args.model_upload_url,
    )
    score_and_persist(
        data_dir=str(data_dir),
        score_month=args.score_month,
        trip_types=trip_types,
        artifact=train_result.artifact,
        sample=args.sample,
        qdrant_url=args.qdrant_url,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolation Forest anomaly detection pipeline → Qdrant"
    )
    parser.add_argument(
        "--data-dir",
        default="__local__",
        help="Directory containing *_tripdata_YYYY-MM.parquet files",
    )
    parser.add_argument(
        "--s3-bucket",
        default=None,
        help="If set, download parquet files from this MinIO/S3 bucket first",
    )
    parser.add_argument(
        "--s3-prefix",
        default="tlc-trip-data",
        help="Object key prefix in the bucket (Helm import default: tlc-trip-data)",
    )
    parser.add_argument(
        "--train-start",
        default="2025-01",
        help="First training month (YYYY-MM)",
    )
    parser.add_argument(
        "--train-end",
        default="2025-12",
        help="Last training month (YYYY-MM)",
    )
    parser.add_argument(
        "--score-month",
        default="2026-01",
        help="Month to score (YYYY-MM)",
    )
    parser.add_argument(
        "--trip-types",
        nargs="+",
        default=["yellow_tripdata", "green_tripdata"],
        help="Trip type prefixes to include",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="Expected contamination rate (default: 0.02)",
    )
    parser.add_argument(
        "--anomaly-threshold",
        type=float,
        default=None,
        help="score_samples() threshold (default: computed from training data at contamination percentile)",
    )
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        help="Qdrant REST endpoint",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="If set, sample N trips per split for faster debugging",
    )
    parser.add_argument(
        "--model-save-path",
        default=None,
        help="Local path to save the trained model artifact (e.g. ./model_artifact/model.joblib)",
    )
    parser.add_argument(
        "--model-upload-url",
        default=None,
        help="S3 URL to upload the model artifact (e.g. s3://dev-data/models/taxi-anomaly/model.joblib)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="count",
        default=0,
        help="Increase log verbosity (repeat for DEBUG level)",
    )
    args = parser.parse_args()

    _setup_logging(args.verbose)
    logger.info("Pipeline started")
    logger.debug("Arguments: %s", vars(args))
    try:
        run(args)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
