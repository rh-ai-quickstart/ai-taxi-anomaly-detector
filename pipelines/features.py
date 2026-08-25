"""
Data loading, validation, and feature engineering for taxi trip data.

Pipeline stage: Data Preparation
=================================
This module is the entry point for raw trip data. It:
1. Loads Parquet files for yellow/green taxi trip data within a date range.
2. Unifies column naming across taxi schemas (yellow vs green).
3. Filters out invalid or outlier trips.
4. Engineers derived features (duration, fare-per-mile, tip %).
5. Builds the feature matrix with log1p transformations for the model.

Key data flow:
  Raw Parquet → load_trip_data → filter_valid_trips → engineer_features
  → get_feature_matrix → (df, X) tuple consumed by anomaly_pipeline.py
"""

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

MONTH_PATTERN = re.compile(r"_(\d{4})-(\d{2})")

SCHEMA_RENAME = {
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "lpep_pickup_datetime": "pickup_datetime",
    "lpep_dropoff_datetime": "dropoff_datetime",
}

GREEN_DROP_COLS = ["ehail_fee", "trip_type"]

FEATURE_NAMES = [
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "trip_duration_hours",
    "fare_per_mile",
    "tip_pct",
]

LOG1P_IDX = [1, 2, 3, 4, 5, 6]


def _ym_from_path(path: Path) -> Optional[str]:
    """Extract YYYY-MM from a filename like 'yellow_tripdata_2025-01.parquet'."""
    m = MONTH_PATTERN.search(path.stem)
    if m is None:
        return None
    return f"{m.group(1)}-{m.group(2)}"


def load_trip_data(
    data_dir: str,
    start_ym: str,
    end_ym: str,
    trip_types: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Load and concatenate Parquet trip data for the requested months and types.

    Args:
        data_dir: Path to the directory containing Parquet files.
        start_ym: First month to include (YYYY-MM).
        end_ym: Last month to include (YYYY-MM).
        trip_types: List of file prefixes, e.g. ['yellow_tripdata', 'green_tripdata'].

    Returns:
        DataFrame with unified column names across yellow/green schemas.
    """
    if trip_types is None:
        trip_types = ["yellow_tripdata", "green_tripdata"]

    data_dir = Path(data_dir)
    dfs = []

    for ttype in trip_types:
        pattern = f"{ttype}_*.parquet"
        files = sorted(data_dir.glob(pattern))
        logger.info("Found %d files matching '%s'", len(files), pattern)

        for f in files:
            if " (" in f.stem:
                continue
            ym = _ym_from_path(f)
            if ym is None or ym < start_ym or ym > end_ym:
                continue
            logger.debug("Loading %s (month %s)", f.name, ym)
            df = pq.read_table(f).to_pandas()

            # Drop green-taxi-specific trip_type column before rename to avoid collision
            if "trip_type" in df.columns:
                df = df.drop(columns=["trip_type"])

            # Unify yellow/green pickup/dropoff column names
            df = df.rename(columns=SCHEMA_RENAME)

            # Drop green-only columns that have no yellow counterpart
            drop = [c for c in GREEN_DROP_COLS if c in df.columns]
            if drop:
                df = df.drop(columns=drop)

            # Tag each row so downstream can distinguish taxi types
            df["trip_type"] = ttype.replace("_tripdata", "")
            dfs.append(df)

    if not dfs:
        raise ValueError(
            f"No data found in {data_dir} for range {start_ym}–{end_ym} "
            f"(trip_types={trip_types})"
        )

    result = pd.concat(dfs, ignore_index=True)
    logger.info(
        "Loaded %s: %d rows (%d files)",
        trip_types,
        len(result),
        len(dfs),
    )
    return result


def filter_valid_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Apply domain-knowledge filters to remove invalid or extreme trips.

    Filters applied:
        - fare_amount ∈ [$2.50, $500)
        - trip_distance ∈ (0, 200) miles
        - passenger_count ∈ [0, 6]
        - tip_amount ∈ [0, $200)
        - pickup / dropoff timestamps are not null
    """
    mask = (
        (df["fare_amount"] >= 2.5)
        & (df["fare_amount"] < 500)
        & (df["trip_distance"] > 0)
        & (df["trip_distance"] < 200)
        & (df["passenger_count"] >= 0)
        & (df["passenger_count"] <= 6)
        & (df["tip_amount"] >= 0)
        & (df["tip_amount"] < 200)
        & df["pickup_datetime"].notna()
        & df["dropoff_datetime"].notna()
    )
    n_before = len(df)
    df_filtered = df[mask].copy()
    n_dropped = n_before - len(df_filtered)
    if n_dropped:
        logger.info("Filtered out %d/%d invalid/outlier trips", n_dropped, n_before)
    return df_filtered


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive trip duration, fare-per-mile, and tip-percentage features.

    These derived columns are the signal the anomaly detector actually learns from,
    beyond the raw fare/distance/tipping amounts.
    """
    df = df.copy()

    # Trip duration in hours (clipped to [0.01, 24] to avoid division issues downstream)
    dur = (
        df["dropoff_datetime"] - df["pickup_datetime"]
    ).dt.total_seconds() / 3600.0
    df["trip_duration_hours"] = dur.clip(lower=0.01, upper=24)

    # Dollars per mile (clipped at $0–100/mi)
    df["fare_per_mile"] = (df["fare_amount"] / df["trip_distance"]).clip(
        lower=0, upper=100
    )

    # Tip as percentage of fare (clipped at 0–100%)
    df["tip_pct"] = (df["tip_amount"] / df["fare_amount"] * 100).clip(
        lower=0, upper=100
    )

    logger.debug("Engineered features for %d rows", len(df))
    return df


def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the 7-feature matrix and apply log1p transformation.

    log1p (log(1+x)) is applied to features [1..6] (trip_distance, fare_amount,
    tip_amount, trip_duration_hours, fare_per_mile, tip_pct) to reduce skew.
    passenger_count (index 0) is left as-is since it's discrete.
    """
    X = df[FEATURE_NAMES].values.copy().astype(np.float64)

    for idx in LOG1P_IDX:
        X[:, idx] = np.log1p(X[:, idx])

    logger.debug("Feature matrix shape: %s", X.shape)
    return X.astype(np.float32)


def prepare_data(
    data_dir: str,
    start_ym: str,
    end_ym: str,
    trip_types: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Convenience: load → filter → engineer → matrix in one call.

    Returns:
        (df, X) where df has raw + engineered columns and X is the
        transformed float32 feature matrix ready for Isolation Forest.
    """
    logger.info("Preparing data: %s to %s (types=%s)", start_ym, end_ym, trip_types)
    df = load_trip_data(data_dir, start_ym, end_ym, trip_types)
    df = filter_valid_trips(df)
    df = engineer_features(df)
    X = get_feature_matrix(df)
    logger.info(
        "Data prepared: %d trips, feature matrix %s",
        len(df),
        X.shape,
    )
    return df, X
