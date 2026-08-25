"""
Standalone preprocessing pipeline for the inference service.

Mirrors the feature engineering in pipelines/features.py but is self-contained
so the KServe container does not depend on the pipelines package path.
"""

import numpy as np
import pandas as pd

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

SCHEMA_RENAME = {
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "lpep_pickup_datetime": "pickup_datetime",
    "lpep_dropoff_datetime": "dropoff_datetime",
}

GREEN_DROP_COLS = ["ehail_fee", "trip_type"]


def filter_valid_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Apply domain-knowledge filters to remove invalid or extreme trips."""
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
    return df[mask].copy()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive trip duration, fare-per-mile, and tip-percentage features."""
    df = df.copy()

    dur = (
        df["dropoff_datetime"] - df["pickup_datetime"]
    ).dt.total_seconds() / 3600.0
    df["trip_duration_hours"] = dur.clip(lower=0.01, upper=24)

    df["fare_per_mile"] = (df["fare_amount"] / df["trip_distance"]).clip(
        lower=0, upper=100
    )

    df["tip_pct"] = (df["tip_amount"] / df["fare_amount"] * 100).clip(
        lower=0, upper=100
    )

    return df


def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the 7-feature matrix and apply log1p transformation."""
    X = df[FEATURE_NAMES].values.copy().astype(np.float64)

    for idx in LOG1P_IDX:
        X[:, idx] = np.log1p(X[:, idx])

    return X.astype(np.float32)


def preprocess_trip(trip: dict) -> dict:
    """Convert a raw trip JSON dict to a DataFrame row ready for engineering.

    Unifies column naming and provides defaults for missing optional fields.
    """
    import copy
    row = copy.deepcopy(trip)

    pickup = row.pop("pickup_datetime", None) or row.pop("tpep_pickup_datetime", None) or row.pop("lpep_pickup_datetime", None)
    dropoff = row.pop("dropoff_datetime", None) or row.pop("tpep_dropoff_datetime", None) or row.pop("lpep_dropoff_datetime", None)

    row["pickup_datetime"] = pd.to_datetime(pickup)
    row["dropoff_datetime"] = pd.to_datetime(dropoff)
    return row
