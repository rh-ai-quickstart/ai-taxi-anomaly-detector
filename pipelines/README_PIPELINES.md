# How to Run

Verified end-to-end result:
- Train: 36.4M trips (2025-01 → 2025-12)
- Score: 2.6M trips (2026-01)
- Flagged: 51,938 anomalies — exactly 2.00%
- Qdrant: 51,938 points, each with a 7-dim vector + JSON payload containing features, anomaly score, and per-feature deltas
To run:
docker run -d -p 6333:6333 qdrant/qdrant
pip install -r pipelines/requirements-pipeline.txt
python pipelines/anomaly_pipeline.py --data-dir __local__
Override months with --train-start 2025-01 --train-end 2025-12 --score-month 2026-01, or use --sample 50000 for fast debugging.