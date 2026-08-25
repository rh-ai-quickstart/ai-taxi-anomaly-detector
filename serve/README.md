# Taxi Anomaly Detector — Inference Service

This directory contains a FastAPI inference service for the Isolation Forest
anomaly detector, designed to be deployed on OpenShift AI via KServe.

## Architecture

```
Pipeline (pipelines/)                         KServe Cluster
 ┌────────────────────┐                      ┌──────────────────────┐
 │ train_isolation    │  model.joblib        │  taxi-anomaly-       │
 │ forest()           │ ──────────────→      │  detector pod        │
 │ save_model()       │   (upload to MinIO)  │  ┌────────────────┐  │
 │ s3.upload_file()   │                      │  │ FastAPI        │  │
 └────────────────────┘                      │  │  /predict      │  │
                                             │  │  /explain      │  │
                                             │  │  /health       │  │
                                             └──┴────────────────┘  │
                                                    ↑
                                              POST raw trip JSON
                                              (from app / batch job)
```

## Build & Push

```bash
# Build the container image
podman build -t taxi-anomaly-serve:latest -f Dockerfile .

# Tag and push to your registry
podman tag taxi-anomaly-serve:latest quay.io/your-org/taxi-anomaly-serve:latest
podman push quay.io/your-org/taxi-anomaly-serve:latest
```

## Deploy on OpenShift AI

1. Ensure the model artifact is in MinIO:
   ```bash
   python pipelines/anomaly_pipeline.py \
       --data-dir __local__ \
       --model-save-path ./model_artifact/model.joblib \
       --model-upload-url s3://dev-data/models/taxi-anomaly/model.joblib
   ```
   The DSPA pipeline also writes this object when you run **taxi-anomaly-detector**
   from the OpenShift AI dashboard (`sample=50000` by default).

2. Update the image in `k8s/inference_service.yaml` to point to your registry.

3. Apply the InferenceService:
   ```bash
   oc apply -f serve/k8s/inference_service.yaml
   ```

4. Check the service status:
   ```bash
   oc get inferenceservice taxi-anomaly-detector
   ```

## Test Locally

```bash
# Start the container with local model path
docker run -p 8080:8080 \
  -e MODEL_S3_ENDPOINT=http://localhost:9000 \
  -e MODEL_S3_BUCKET=dev-data \
  -e MODEL_S3_KEY=models/taxi-anomaly/model.joblib \
  -e AWS_ACCESS_KEY_ID=minio \
  -e AWS_SECRET_ACCESS_KEY=minio123 \
  taxi-anomaly-serve:latest

# Health check
curl http://localhost:8080/health

# Predict
curl -X POST http://localhost:8080/v1/models/taxi-anomaly:predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [{
      "passenger_count": 1,
      "trip_distance": 15.3,
      "fare_amount": 42.50,
      "tip_amount": 8.00,
      "pickup_datetime": "2026-01-15 08:30:00",
      "dropoff_datetime": "2026-01-15 09:05:00",
      "PULocationID": 237,
      "DOLocationID": 170
    }]
  }'

# Explain (includes per-feature deltas)
curl -X POST http://localhost:8080/v1/models/taxi-anomaly:explain \
  -H "Content-Type: application/json" \
  -d '{"instances": [{ ... }]}'
```

## API Reference

| Endpoint | Method | Input | Output |
|---|---|---|---|
| `/health` | GET | — | `{"status": "ok"}` |
| `/v1/models/taxi-anomaly:predict` | POST | `{"instances": [trip_dict, ...]}` | `{"predictions": [{"anomaly_score": ..., "is_anomaly": bool, "threshold": ...}]}` |
| `/v1/models/taxi-anomaly:explain` | POST | Same as predict | Same as predict + `"deltas": {"fare_amount_delta": ..., ...}` |

Input trip fields:
- `passenger_count` (int), `trip_distance` (float), `fare_amount` (float), `tip_amount` (float)
- `pickup_datetime` / `dropoff_datetime` (ISO-8601 or `YYYY-MM-DD HH:MM:SS`)
- `PULocationID` / `DOLocationID` (int, optional — passed through in deltas)
- Also accepts `tpep_pickup_datetime` / `lpep_pickup_datetime` for schema compatibility
