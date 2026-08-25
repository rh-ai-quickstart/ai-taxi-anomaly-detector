"""
Isolation Forest training, scoring, and model serialization.

Pipeline stage: Modeling & Scoring
==================================
This module wraps scikit-learn's IsolationForest for the anomaly detection task:

1. train_isolation_forest — fits the model on the training feature matrix.
2. score_trips — computes raw anomaly scores (higher = more normal).
3. compute_threshold — derives a cutoff from training scores at the requested
   contamination percentile.
4. flag_anomalies — applies the threshold to produce a boolean mask.
5. ModelArtifact / save_model / load_model — bundle and persist the trained
   model together with the threshold and training metadata for downstream
   inference serving.

Key insight: IsolationForest.score_samples() returns *negative* values for
anomalies, so `threshold` is the training percentile value. Trips scoring
*below* the threshold are flagged.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


@dataclass
class ModelArtifact:
    """Serializable bundle of the trained model and inference metadata.

    This is saved as a single .joblib file so the KServe inference service
    can load everything it needs in one fetch from MinIO/S3.

    Fields:
        model: Fitted IsolationForest instance.
        threshold: Anomaly cutoff derived from training scores.
        train_medians: Per-feature medians from the training set (for /explain deltas).
        train_mads: Per-feature MADs from the training set (for /explain deltas).
        feature_names: The 7 feature names (FEATURE_NAMES).
        log1p_idx: Column indices that received log1p transform.
        contamination: Contamination rate used during training.
    """
    model: IsolationForest
    threshold: float
    train_medians: np.ndarray
    train_mads: np.ndarray
    feature_names: list[str]
    log1p_idx: list[int]
    contamination: float


def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = 0.02,
    random_state: int = 42,
    n_estimators: int = 200,
    n_jobs: int = -1,
) -> IsolationForest:
    """Train an IsolationForest on the feature matrix.

    Isolation Forest isolates anomalies by randomly partitioning the feature
    space. Anomalies require fewer splits to isolate, producing shorter path
    lengths (= more negative scores in score_samples()).

    Args:
        X_train: Feature matrix (n_samples x n_features), float32.
        contamination: Expected proportion of anomalies in the data.
        random_state: Seed for reproducible splits.
        n_estimators: Number of base decision-tree estimators.
        n_jobs: CPU parallelism (-1 = all cores).

    Returns:
        Fitted IsolationForest instance.
    """
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=n_estimators,
        n_jobs=n_jobs,
    )
    model.fit(X_train)
    logger.info(
        "IsolationForest trained: %d estimators, contamination=%.3f, X_shape=%s",
        n_estimators,
        contamination,
        X_train.shape,
    )
    return model


def score_trips(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Compute raw anomaly scores for trips.

    Higher scores = more "normal" (longer avg path lengths).
    Lower (more negative) scores = more anomalous.

    Args:
        model: Trained IsolationForest.
        X: Feature matrix (n_samples x n_features).

    Returns:
        Array of score_samples values, same length as X.
    """
    scores = model.score_samples(X)
    logger.debug("Scored %d trips — score range: [%.4f, %.4f]", len(scores), scores.min(), scores.max())
    return scores


def compute_threshold(
    train_scores: np.ndarray,
    contamination: float,
) -> float:
    """Derive the anomaly threshold from training-set scores.

    The threshold is set at the `contamination` percentile of training scores:
    the point below which `contamination * 100`% of training trips fall.
    New trips scoring below this are flagged as anomalies.

    Args:
        train_scores: score_samples() output on the training set.
        contamination: Expected anomaly rate (e.g. 0.02 = 2%).

    Returns:
        Float threshold value.
    """
    threshold = float(np.percentile(train_scores, contamination * 100))
    logger.info(
        "Threshold computed: %.4f (contamination=%.3f, percentile=%.1f%%)",
        threshold,
        contamination,
        contamination * 100,
    )
    return threshold


def flag_anomalies(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Return boolean mask: True for trips scored below the threshold.

    Args:
        scores: score_samples() output for the scoring set.
        threshold: Cutoff from compute_threshold (or manual override).

    Returns:
        Boolean array where True = anomalous trip.
    """
    flags = scores < threshold
    n_flagged = int(flags.sum())
    logger.info("Flagged %d / %d trips as anomalies", n_flagged, len(flags))
    return flags


def save_model(artifact: ModelArtifact, path: str | Path) -> Path:
    """Serialize a ModelArtifact to disk as a joblib file.

    Args:
        artifact: The trained model + metadata to persist.
        path: Local file path (e.g., './model_artifact/model.joblib').

    Returns:
        Resolved Path to the saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    logger.info("Model artifact saved to %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


def load_model(path: str | Path) -> ModelArtifact:
    """Deserialize a ModelArtifact from a joblib file.

    Args:
        path: Path to the .joblib file.

    Returns:
        Loaded ModelArtifact.
    """
    path = Path(path)
    artifact: ModelArtifact = joblib.load(path)
    logger.info(
        "Model artifact loaded from %s (contamination=%.3f, threshold=%.4f)",
        path,
        artifact.contamination,
        artifact.threshold,
    )
    return artifact
