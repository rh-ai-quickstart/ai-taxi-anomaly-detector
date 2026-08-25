"""
Delta computation for anomaly explainability.

Pipeline stage: Explanation / Attribution
=========================================
For each flagged anomalous trip, this module computes how far (and in which
direction) each feature deviates from the training-set baseline, expressed in
units of Median Absolute Deviation (MAD).

This gives analysts an interpretable breakdown: "this trip's fare_per_mile is
4.2 MADs above the median" → immediate intuition for why a trip was flagged.
"""

import logging

import numpy as np
import pandas as pd

from features import FEATURE_NAMES

logger = logging.getLogger(__name__)


def compute_deltas_from_stats(
    raw_anomalies: np.ndarray,
    medians: np.ndarray,
    mads: np.ndarray,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-feature MAD deltas using precomputed training statistics.

    The Data Science Pipeline score step (and the KServe /explain path) only
    have the ModelArtifact medians/MADs — not the full training matrix.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    safe_mads = np.where(mads == 0, 1.0, mads)
    deltas = (raw_anomalies - medians) / safe_mads
    deltas = np.clip(deltas, -100, 100)

    logger.info(
        "Computed deltas for %d anomalous trips across %d features",
        deltas.shape[0],
        deltas.shape[1],
    )
    return pd.DataFrame(
        deltas,
        columns=[f"{fn}_delta" for fn in feature_names],
    )


def compute_deltas(
    raw_train: np.ndarray,
    raw_anomalies: np.ndarray,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-feature deviation of anomaly trips relative to training median.

    The delta is (anomaly_value - median_train) / MAD_train, clipped to ±100.
    This is analogous to a robust z-score. Positive deltas mean the anomalous
    trip is *above* the training median for that feature; negative means below.

    Args:
        raw_train: Training data array (n_train x n_features) — *before* log1p
                   transformation, so deltas are in natural units.
        raw_anomalies: Anomaly data array (n_anomalies x n_features). Also in
                       natural units for interpretability.
        feature_names: Names of the features (defaults to FEATURE_NAMES).

    Returns:
        DataFrame of shape (n_anomalies, n_features) with columns like
        'fare_amount_delta' containing robust z-scores.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    medians = np.median(raw_train, axis=0)
    logger.debug("Training medians: %s", dict(zip(feature_names, medians)))

    mads = np.median(np.abs(raw_train - medians), axis=0)
    mads = np.where(mads == 0, 1.0, mads)
    logger.debug("Training MADs: %s", dict(zip(feature_names, mads)))

    return compute_deltas_from_stats(raw_anomalies, medians, mads, feature_names)
