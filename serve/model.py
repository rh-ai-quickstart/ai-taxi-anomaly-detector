"""
Model artifact serialization for the inference service.

Mirrors the relevant parts of pipelines/model.py so the KServe container
is self-contained and does not depend on the pipelines package path.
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
    """Serializable bundle of the trained model and inference metadata."""
    model: IsolationForest
    threshold: float
    train_medians: np.ndarray
    train_mads: np.ndarray
    feature_names: list[str]
    log1p_idx: list[int]
    contamination: float


def load_model(path: str | Path) -> ModelArtifact:
    """Deserialize a ModelArtifact from a joblib file."""
    path = Path(path)
    artifact: ModelArtifact = joblib.load(path)
    logger.info(
        "Model artifact loaded from %s (contamination=%.3f, threshold=%.4f)",
        path,
        artifact.contamination,
        artifact.threshold,
    )
    return artifact
