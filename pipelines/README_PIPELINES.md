# How to Run

The same Isolation Forest job can run on a laptop or on OpenShift AI Data Science Pipelines.

Verified end-to-end (local, full TLC range):
- Train: 36.4M trips (2025-01 → 2025-12)
- Score: 2.6M trips (2026-01)
- Flagged: 51,938 anomalies — exactly 2.00%
- Qdrant: 51,938 points, each with a 7-dim vector + JSON payload containing features, anomaly score, and per-feature deltas

## Local

```bash
podman run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
pip install -r pipelines/requirements-pipeline.txt
python pipelines/anomaly_pipeline.py --data-dir __local__
```

Override months with `--train-start 2025-01 --train-end 2025-12 --score-month 2026-01`, or use `--sample 50000` for fast debugging.

## OpenShift AI Data Science Pipelines

`make install` deploys:

1. A **DataSciencePipelinesApplication** (`dspa`) that stores KFP artifacts in the MinIO `pipeline-artifacts` bucket
2. **Qdrant** at `http://qdrant:6333`
3. Pipeline source ConfigMap `taxi-anomaly-pipeline-src`
4. An upload Job that imports **taxi-anomaly-detector** into the pipeline server

Defaults match the Helm TLC import window (`dataImport`: 2025-10 → 2026-01) and subsample **50,000** trips so the first dashboard run fits in 8 GiB. Set `sample=0` for the full month.

```bash
make create-project
make install
```

Wait until the pipeline server and upload Job are ready:

```bash
oc get dspa dspa
oc get job -l app.kubernetes.io/component=pipelines
oc get pods -l app.kubernetes.io/component=qdrant
```

Then in the OpenShift AI dashboard: **Data Science Pipelines → Pipelines → taxi-anomaly-detector → Create run**.

Leave the defaults for a smoke test. After the run:

```bash
oc exec deploy/qdrant -- curl -s http://localhost:6333/collections/taxi_trip_anomalies
oc get secret taxi-dev-data -o jsonpath='{.data.AWS_S3_ENDPOINT}' | base64 -d; echo
```

The trained model is written to `s3://dev-data/models/taxi-anomaly/model.joblib`.

To regenerate the compiled YAML after editing `kfp_pipeline.py`:

```bash
make compile-pipeline
```
