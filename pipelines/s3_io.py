"""
S3/MinIO helpers for pipeline data and model artifacts.

Used by the local CLI and by OpenShift AI Data Science Pipeline components
to pull TLC parquet files from MinIO and to publish the trained model.
"""

from __future__ import annotations

import logging
import os
import urllib.parse
from pathlib import Path

import boto3
from botocore.client import BaseClient
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


def parse_s3_url(url: str) -> tuple[str, str]:
    """Split s3://bucket/key into (bucket, key)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "s3" or not parsed.hostname:
        raise ValueError(f"Expected s3://bucket/key, got {url!r}")
    return parsed.hostname, parsed.path.lstrip("/")


def get_client(
    endpoint_url: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    region: str | None = None,
) -> BaseClient:
    """Build a boto3 S3 client using explicit args or AWS_* environment variables."""
    endpoint = endpoint_url or os.environ.get("AWS_S3_ENDPOINT", "http://minio:9000")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key or os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name=region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )


def download_file(client: BaseClient, bucket: str, key: str, dest: Path) -> Path:
    """Download a single object to dest, creating parent directories as needed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading s3://%s/%s -> %s", bucket, key, dest)
    client.download_file(bucket, key, str(dest))
    return dest


def upload_file(client: BaseClient, local_path: Path, bucket: str, key: str) -> str:
    """Upload a local file and return the s3:// URI."""
    logger.info("Uploading %s -> s3://%s/%s", local_path, bucket, key)
    client.upload_file(str(local_path), bucket, key)
    return f"s3://{bucket}/{key}"


def download_trip_parquets(
    client: BaseClient,
    bucket: str,
    prefix: str,
    dest_dir: str | Path,
    start_ym: str,
    end_ym: str,
    trip_types: list[str],
) -> list[Path]:
    """Download TLC parquet objects in [start_ym, end_ym] into dest_dir.

    Object keys follow the Helm import job convention:
        {prefix}/{trip_type}_{YYYY-MM}.parquet
    Files are written with the TLC basename so features.load_trip_data() can glob them.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    prefix = prefix.strip().strip("/")
    downloaded: list[Path] = []

    for ttype in trip_types:
        month = start_ym
        while month <= end_ym:
            filename = f"{ttype}_{month}.parquet"
            key = f"{prefix}/{filename}" if prefix else filename
            local_path = dest / filename
            try:
                client.head_object(Bucket=bucket, Key=key)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("404", "NoSuchKey", "NotFound"):
                    logger.warning("Missing s3://%s/%s — skipping", bucket, key)
                    month = _next_month(month)
                    continue
                raise
            download_file(client, bucket, key, local_path)
            downloaded.append(local_path)
            month = _next_month(month)

    if not downloaded:
        raise FileNotFoundError(
            f"No parquet objects in s3://{bucket}/{prefix} for {start_ym}–{end_ym} "
            f"(trip_types={trip_types})"
        )
    logger.info("Downloaded %d parquet files to %s", len(downloaded), dest)
    return downloaded


def _next_month(ym: str) -> str:
    year, month = (int(p) for p in ym.split("-"))
    month += 1
    if month > 12:
        year += 1
        month = 1
    return f"{year:04d}-{month:02d}"
