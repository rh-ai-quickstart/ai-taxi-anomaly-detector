"""
Kubeflow Pipelines v2 definition for OpenShift AI Data Science Pipelines.

Compile:
    python pipelines/kfp_pipeline.py

This writes pipelines/taxi_anomaly_pipeline.yaml, which Helm uploads to the
pipeline server after the DataSciencePipelinesApplication is ready.

Runtime source (features, model, …) is mounted from ConfigMap
taxi-anomaly-pipeline-src. MinIO credentials come from the taxi-data secret.
"""

from typing import NamedTuple

from kfp import compiler, dsl, kubernetes

BASE_IMAGE = "python:3.11-slim"
PACKAGES_TO_INSTALL = [
    "scikit-learn>=1.3.0",
    "pandas>=2.0.0",
    "pyarrow>=12.0.0",
    "numpy>=1.24.0",
    "joblib>=1.3.0",
    "boto3>=1.34.0",
    "qdrant-client>=1.9.0,<2.0.0",
]
PIPELINE_SRC_DIR = "/opt/pipeline"
MINIO_SECRET_NAME = "taxi-data"
PIPELINE_SRC_CONFIGMAP = "taxi-anomaly-pipeline-src"


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES_TO_INSTALL)
def train_model(
    train_start: str,
    train_end: str,
    trip_types: str,
    contamination: float,
    sample: int,
    s3_bucket: str,
    s3_prefix: str,
    model_upload_url: str,
    data_dir: str = "/tmp/tlc-trip-data",
) -> NamedTuple("TrainOutputs", [("model_uri", str), ("n_train", int), ("threshold", float)]):
    """Download training months from MinIO, fit Isolation Forest, upload model."""
    import logging
    import os
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    sys.path.insert(0, "/opt/pipeline")
    if not os.path.isfile("/opt/pipeline/features.py"):
        raise RuntimeError(
            "Pipeline source missing at /opt/pipeline "
            "(ConfigMap taxi-anomaly-pipeline-src was not mounted)."
        )
    from anomaly_pipeline import resolve_data_dir, train

    types = [t.strip() for t in trip_types.split(",") if t.strip()]
    sample_n = int(sample) if sample and int(sample) > 0 else None
    dest = resolve_data_dir(
        data_dir, s3_bucket, s3_prefix, train_start, train_end, types
    )
    result = train(
        data_dir=str(dest),
        train_start=train_start,
        train_end=train_end,
        trip_types=types,
        contamination=contamination,
        sample=sample_n,
        model_save_path="/tmp/model_artifact.joblib",
        model_upload_url=model_upload_url,
    )
    uri = result.model_uri or model_upload_url
    return uri, int(result.n_train), float(result.threshold)


@dsl.component(base_image=BASE_IMAGE, packages_to_install=PACKAGES_TO_INSTALL)
def score_and_persist(
    score_month: str,
    trip_types: str,
    sample: int,
    s3_bucket: str,
    s3_prefix: str,
    model_uri: str,
    qdrant_url: str,
    data_dir: str = "/tmp/tlc-trip-data",
) -> NamedTuple("ScoreOutputs", [("n_scored", int), ("n_flagged", int), ("threshold", float)]):
    """Score one month, write flagged trips to Qdrant."""
    import logging
    import os
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    sys.path.insert(0, "/opt/pipeline")
    if not os.path.isfile("/opt/pipeline/features.py"):
        raise RuntimeError(
            "Pipeline source missing at /opt/pipeline "
            "(ConfigMap taxi-anomaly-pipeline-src was not mounted)."
        )
    from anomaly_pipeline import load_artifact, resolve_data_dir, score_and_persist as run_score

    types = [t.strip() for t in trip_types.split(",") if t.strip()]
    sample_n = int(sample) if sample and int(sample) > 0 else None
    dest = resolve_data_dir(
        data_dir, s3_bucket, s3_prefix, score_month, score_month, types
    )
    artifact = load_artifact(model_s3_url=model_uri)
    result = run_score(
        data_dir=str(dest),
        score_month=score_month,
        trip_types=types,
        artifact=artifact,
        sample=sample_n,
        qdrant_url=qdrant_url,
    )
    return int(result.n_scored), int(result.n_flagged), float(result.threshold)


def _attach_runtime(task) -> None:
    """Mount pipeline source and inject MinIO credentials on a component task."""
    kubernetes.use_secret_as_env(
        task=task,
        secret_name=MINIO_SECRET_NAME,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
            "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
            "AWS_DEFAULT_REGION": "AWS_DEFAULT_REGION",
        },
    )
    kubernetes.use_config_map_as_volume(
        task,
        config_map_name=PIPELINE_SRC_CONFIGMAP,
        mount_path=PIPELINE_SRC_DIR,
    )


@dsl.pipeline(
    name="taxi-anomaly-detector",
    description=(
        "Train Isolation Forest on NYC TLC trips in MinIO, score a month, "
        "and persist flagged anomalies to Qdrant."
    ),
)
def taxi_anomaly_pipeline(
    train_start: str = "2025-10",
    train_end: str = "2025-12",
    score_month: str = "2026-01",
    trip_types: str = "yellow_tripdata,green_tripdata",
    contamination: float = 0.02,
    sample: int = 50000,
    s3_bucket: str = "data",
    s3_prefix: str = "tlc-trip-data",
    model_upload_url: str = "s3://dev-data/models/taxi-anomaly/model.joblib",
    qdrant_url: str = "http://qdrant:6333",
):
    train_task = train_model(
        train_start=train_start,
        train_end=train_end,
        trip_types=trip_types,
        contamination=contamination,
        sample=sample,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        model_upload_url=model_upload_url,
    )
    train_task.set_display_name("Train Isolation Forest")
    train_task.set_cpu_request("1")
    train_task.set_cpu_limit("2")
    train_task.set_memory_request("4Gi")
    train_task.set_memory_limit("8Gi")
    _attach_runtime(train_task)

    score_task = score_and_persist(
        score_month=score_month,
        trip_types=trip_types,
        sample=sample,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        model_uri=train_task.outputs["model_uri"],
        qdrant_url=qdrant_url,
    )
    score_task.set_display_name("Score month and persist to Qdrant")
    score_task.set_cpu_request("1")
    score_task.set_cpu_limit("2")
    score_task.set_memory_request("4Gi")
    score_task.set_memory_limit("8Gi")
    score_task.set_caching_options(False)
    _attach_runtime(score_task)


if __name__ == "__main__":
    from pathlib import Path

    package_path = Path(__file__).with_name("taxi_anomaly_pipeline.yaml")
    compiler.Compiler().compile(
        pipeline_func=taxi_anomaly_pipeline,
        package_path=str(package_path),
    )
    print(f"Compiled pipeline → {package_path}")
