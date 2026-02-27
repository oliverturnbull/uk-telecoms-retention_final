# UK Telecoms LTD – Retention Prioritisation (Commercial Survival Modeling)

This repository contains a **production-minded, commercial-forward churn prioritisation solution** using
**discrete-time survival (hazard) modeling** to rank customers by near-term cease risk (30 days).

## Business objective
Maximise **retained customers per call** by focusing limited call-centre capacity on customers most likely
to place a cease soon. Success is measured using **Precision@K / Lift@K** rather than ROC-AUC alone.

## Data (place under `data/raw/`)
- `customer_info.parquet`  – monthly customer snapshot (`datevalue`)
- `cease.csv`              – cease events (`cease_placed_date`)
- `calls.csv`              – contact-centre interactions (Loyalty vs CS&B, durations)
- `usage.parquet`          – optional; large daily usage (aggregated with DuckDB)

## Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

## Build features + label (leakage-safe)
```bash
python -m src.make_dataset --data-dir data/raw --out reports/model_table.parquet --horizon-days 30
```

## Train (time-based split recommended)
```bash
python -m src.train --infile reports/model_table.parquet --outdir reports --time-cutoff 2024-01-01
```

## Evaluate (commercial metrics)
```bash
python -m src.evaluate --infile reports/model_scored.parquet
```

## Generate plots for slides
```bash
python -m src.plots --infile reports/model_scored.parquet --metrics reports/metrics.json --outdir reports/figures
```
Produces:
- `lift_curve.png`
- `precision_at_k.png`
- `decile_churn_rate.png`

## Operationalisation
- Monthly batch scoring → Top K% call list
- Monitor drift (PSI), calibration, and performance decay
- Retrain quarterly; add uplift modeling once intervention outcomes exist
