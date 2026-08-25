"""
Persistence layer: write anomaly results to Qdrant vector database.

Pipeline stage: Output / Storage
=================================
This module handles all Qdrant interactions:

1. get_client — connects to a running Qdrant instance.
2. ensure_collection — creates the collection (if missing) with COSINE distance.
3. build_payloads — assembles the rich JSON payload for each flagged trip,
   including raw features, anomaly score, threshold, and explainability deltas.
4. upsert_anomalies — batches and writes points to Qdrant.

Each point is identified by a deterministic MD5 hash so re-running the pipeline
with the same data is idempotent (upserts overwrite existing points).
"""

import hashlib
import logging

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)

COLLECTION_NAME = "taxi_trip_anomalies"
VECTOR_SIZE = 7


def get_client(url: str = "http://localhost:6333") -> QdrantClient:
    """Create and return a Qdrant client connected to the given endpoint."""
    logger.debug("Connecting to Qdrant at %s", url)
    return QdrantClient(url=url)


def ensure_collection(client: QdrantClient) -> None:
    """Create the anomaly collection if it does not already exist.

    Uses COSINE distance because the anomaly vectors are not normalized
    and we want direction-based similarity for downstream inspection.
    """
    collections = client.get_collections().collections
    names = [c.name for c in collections]
    if COLLECTION_NAME not in names:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info("Created collection '%s' (size=%d)", COLLECTION_NAME, VECTOR_SIZE)
    else:
        logger.debug("Collection '%s' already exists", COLLECTION_NAME)


def _point_id(row: pd.Series) -> int:
    """Deterministic integer ID from trip_type, pickup time, fare, and distance.

    Uses MD5 (first 12 hex digits → int) so the same trip always maps to the
    same Qdrant point ID, making upserts idempotent.
    """
    raw = (
        f"{row.get('trip_type','')}"
        f"_{row.get('pickup_datetime','')}"
        f"_{row.get('fare_amount',0)}"
        f"_{row.get('trip_distance',0)}"
    )
    return int(hashlib.md5(raw.encode()).hexdigest()[:12], 16)


def build_payloads(
    df_anomalies: pd.DataFrame,
    deltas_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> list[dict]:
    """Build rich JSON payloads for each anomalous trip.

    Each payload includes:
        - Trip metadata (type, pickup, location IDs)
        - Feature values (the 7 engineered features in natural units)
        - Anomaly score and threshold used
        - Per-feature delta values (MAD-based deviations from baseline)

    Args:
        df_anomalies: DataFrame of flagged anomalous trips.
        deltas_df: Per-feature deltas from deltas.compute_deltas().
        scores: score_samples() values for the flagged trips only.
        threshold: Anomaly threshold used.

    Returns:
        List of dict payloads, one per anomalous trip, in the same order.
    """
    payloads = []
    for i, (_, row) in enumerate(df_anomalies.iterrows()):
        payload = {
            "trip_type": str(row.get("trip_type", "unknown")),
            "pickup_datetime": str(row.get("pickup_datetime", "")),
            "pickup_location_id": int(row.get("PULocationID", -1)),
            "dropoff_location_id": int(row.get("DOLocationID", -1)),
            "features": {
                "passenger_count": int(row["passenger_count"]),
                "trip_distance": float(round(row["trip_distance"], 2)),
                "fare_amount": float(round(row["fare_amount"], 2)),
                "tip_amount": float(round(row["tip_amount"], 2)),
                "trip_duration_hours": float(round(row["trip_duration_hours"], 4)),
                "fare_per_mile": float(round(row["fare_per_mile"], 2)),
                "tip_pct": float(round(row["tip_pct"], 2)),
            },
            "anomaly_score": float(round(scores[i], 4)),
            "anomaly_threshold": threshold,
            "deltas": {
                k: float(round(v, 2))
                for k, v in deltas_df.iloc[i].to_dict().items()
            },
        }
        payloads.append(payload)

    logger.debug("Built %d payloads for Qdrant upsert", len(payloads))
    return payloads


def upsert_anomalies(
    client: QdrantClient,
    df_anomalies: pd.DataFrame,
    vectors: np.ndarray,
    payloads: list[dict],
    batch_size: int = 100,
) -> None:
    """Batch-upsert anomaly points into the Qdrant collection.

    Points are upserted in batches of `batch_size` with `wait=True` to ensure
    each batch is committed before the next is sent.

    Args:
        client: Connected QdrantClient.
        df_anomalies: DataFrame of flagged trips (used for point IDs).
        vectors: Feature matrix for the anomalous trips (used as Qdrant vectors).
        payloads: Corresponding payloads from build_payloads().
        batch_size: Number of points per upsert request.
    """
    points = []
    for i, (_, row) in enumerate(df_anomalies.iterrows()):
        points.append(
            models.PointStruct(
                id=_point_id(row),
                vector=vectors[i].tolist(),
                payload=payloads[i],
            )
        )

    n_total = len(points)
    logger.info("Upserting %d points to collection '%s'", n_total, COLLECTION_NAME)

    for i in range(0, n_total, batch_size):
        batch = points[i : i + batch_size]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True,
        )
        logger.debug("Upserted batch %d–%d of %d", i, i + len(batch) - 1, n_total)

    logger.info("All %d points upserted successfully", n_total)
