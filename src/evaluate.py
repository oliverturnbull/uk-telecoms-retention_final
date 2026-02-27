import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

def precision_at_k(y_true, y_score, k_frac: float) -> float:
    order = np.argsort(-y_score)
    k = int(len(y_true) * k_frac)
    if k <= 0:
        return float("nan")
    return float(np.mean(y_true[order[:k]]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", type=str, required=True)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    df = pd.read_parquet(args.infile)
    y = df["label_cease_next_30d"].astype(int).values
    s = df["score"].astype(float).values

    base_rate = float(y.mean())
    metrics = {
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None,
        "pr_auc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None,
    }
    for k in [0.05, 0.10, 0.20]:
        p = precision_at_k(y, s, k)
        metrics[f"precision_at_{int(k*100)}pct"] = p
        metrics[f"lift_at_{int(k*100)}pct"] = (p / base_rate) if base_rate > 0 else None

    out_path = Path(args.out) if args.out else Path(args.infile).with_name("metrics.json")
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote metrics to {out_path}")

if __name__ == "__main__":
    main()
