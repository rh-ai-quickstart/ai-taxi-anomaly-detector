"""
Orchestration script for the taxi trip anomaly detection pipeline.

Pipeline Stages
===============
1. Validate input directory.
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
    python anomaly_pipeline.py \
        --data-dir /path/to/parquets \
        --train-start 2025-01 --train-end 2025-12 \
        --score-month 2026-01 \
        --contamination 0.02 \
        --model-save-path ./model_artifact/model.joblib \
        --model-upload-url s3://dev-data/models/taxi-anomaly/model.joblib
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import boto3
import numpy as np

from deltas import compute_deltas
from features import FEATURE_NAMES, prepare_data
from model import (
    ModelArtifact,
    compute_threshold,
    flag_anomalies,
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
        default="http://localhost:6333",
        help="Qdrant gRPC/REST endpoint",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="If set, sample N trips per month for faster debugging",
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

    # ── Stage 1: Validate input directory ────────────────────────────────
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        sys.exit(1)

    # ── Stage 2: Load and prepare training data ──────────────────────────
    logger.info(
        "Stage 1/10: Loading training data (%s → %s)",
        args.train_start,
        args.train_end,
    )
    df_train, X_train = prepare_data(
        str(data_dir), args.train_start, args.train_end, args.trip_types
    )
    logger.info("Training set: %d trips, feature matrix %s", len(df_train), X_train.shape)

    # ── Stage 3: Load and prepare scoring data ───────────────────────────
    logger.info(
        "Stage 2/10: Loading scoring data (%s)",
        args.score_month,
    )
    df_score, X_score = prepare_data(
        str(data_dir), args.score_month, args.score_month, args.trip_types
    )
    logger.info("Scoring set: %d trips, feature matrix %s", len(df_score), X_score.shape)

    # ── Stage 4: Optional subsampling for fast iteration ─────────────────
    if args.sample and len(df_train) > args.sample:
        idx = np.random.RandomState(42).choice(
            len(df_train), args.sample, replace=False
        )
        df_train = df_train.iloc[idx].reset_index(drop=True)
        X_train = X_train[idx]
        logger.info("Subsampled training to %d rows", len(df_train))

    if args.sample and len(df_score) > args.sample:
        idx = np.random.RandomState(42).choice(
            len(df_score), args.sample, replace=False
        )
        df_score = df_score.iloc[idx].reset_index(drop=True)
        X_score = X_score[idx]
        logger.info("Subsampled scoring to %d rows", len(df_score))

    # ── Stage 5: Train Isolation Forest ─────────────────────────────────
    logger.info("Stage 3/10: Training Isolation Forest (contamination=%.3f)", args.contamination)
    model = train_isolation_forest(X_train, contamination=args.contamination)

    # ── Stage 6: Compute threshold from training scores ─────────────────
    logger.info("Stage 4/10: Calibrating anomaly threshold on training data")
    train_scores = score_trips(model, X_train)
    threshold = (
        args.anomaly_threshold
        if args.anomaly_threshold is not None
        else compute_threshold(train_scores, args.contamination)
    )
    logger.info("Anomaly threshold: %.4f", threshold)

    # ── Stage 7: Save model artifact (optional) ─────────────────────────
    if args.model_save_path or args.model_upload_url:
        logger.info("Stage 5/10: Saving model artifact")
        raw_train_vals = df_train[FEATURE_NAMES].values
        train_medians = np.median(raw_train_vals, axis=0)
        train_mads = np.median(np.abs(raw_train_vals - train_medians), axis=0)
        train_mads = np.where(train_mads == 0, 1.0, train_mads)

        artifact = ModelArtifact(
            model=model,
            threshold=threshold,
            train_medians=train_medians,
            train_mads=train_mads,
            feature_names=FEATURE_NAMES,
            logp_idx=[1, 2, 3, 4, 5, 6],
            contamination=args.contamination,
        )

        if args.model_save_path:
            save_model(artifact, args.model_save_path)

        if args.model_upload_url:
            import urllib.parse
            parsed = urllib.parse.urlparse(args.model_upload_url)
            bucket = parsed.hostname
            key = parsed.path.lstrip("/")
            local_tmp = Path("/tmp/model_artifact.joblib")
            save_model(artifact, local_tmp)

            logger.info("Uploading model artifact to %s", args.model_upload_url)
            s3 = boto3.client(
                "s3",
                endpoint_url=os.environ.get("AWS_S3_ENDPOINT", "http://minio:9000"),
                aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minio"),
                aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minio123"),
            )
            s3.upload_file(str(local_tmp), bucket, key)
            logger.info("Model artifact uploaded to s3://%s/%s", bucket, key)

    # ── Stage 8: Score scoring-month trips and flag anomalies ────────────
    logger.info("Stage 6/10: Scoring %d trips for anomalies", len(X_score))
    scores = score_trips(model, X_score)

    flags = flag_anomalies(scores, threshold=threshold)
    n_flagged = int(flags.sum())
    pct = n_flagged / len(flags) * 100
    logger.info("Flagged %d / %d trips (%.2f%%)", n_flagged, len(flags), pct)

    if n_flagged == 0:
        logger.info("No anomalies flagged — nothing to write to Qdrant. Pipeline complete.")
        return

    # Subset DataFrames to flagged anomalies only
    df_anomalies = df_score[flags].copy().reset_index(drop=True)
    anomaly_scores = scores[flags]
    X_anomalies = X_score[flags]
    logger.info(
        "Anomaly subset: %d trips, score range [%.4f, %.4f]",
        len(df_anomalies),
        anomaly_scores.min(),
        anomaly_scores.max(),
    )

    # ── Stage 9: Compute explainability deltas ──────────────────────────
    logger.info("Stage 7/10: Computing explainability deltas for %d anomalies", len(df_anomalies))
    raw_train = df_train[FEATURE_NAMES].values
    raw_anomalies = df_anomalies[FEATURE_NAMES].values
    deltas_df = compute_deltas(raw_train, raw_anomalies, FEATURE_NAMES)

    # ── Stage 10: Persist to Qdrant ────────────────────────────────────
    logger.info("Stage 8/10: Writing %d anomalies to Qdrant (%s)", n_flagged, args.qdrant_url)
    client = get_client(args.qdrant_url)
    ensure_collection(client)

    payloads = build_payloads(df_anomalies, deltas_df, anomaly_scores, threshold)
    upsert_anomalies(client, df_anomalies, X_anomalies, payloads)

    logger.info("Pipeline finished successfully — %d anomalies written to Qdrant", n_flagged)


if __name__ == "__main__":
    main()
