import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def lift_curve(y_true, y_score, outpath: Path):
    df = pd.DataFrame({"y": y_true, "s": y_score}).sort_values("s", ascending=False).reset_index(drop=True)
    n = len(df)
    ks = np.linspace(0.01, 1.0, 100)
    base = df["y"].mean()
    lifts = []
    for k in ks:
        m = int(n * k)
        lifts.append(df.loc[:m-1, "y"].mean() / base if base > 0 and m > 0 else np.nan)
    plt.figure()
    plt.plot(ks, lifts)
    plt.xlabel("Top fraction of customers contacted")
    plt.ylabel("Lift vs random")
    plt.title("Lift Curve (Commercial Efficiency)")
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()

def precision_at_k_bar(y_true, y_score, ks, outpath: Path):
    df = pd.DataFrame({"y": y_true, "s": y_score}).sort_values("s", ascending=False).reset_index(drop=True)
    n = len(df)
    vals = []
    for k in ks:
        m = int(n * k)
        vals.append(df.loc[:m-1, "y"].mean() if m > 0 else np.nan)
    plt.figure()
    plt.bar([f"{int(k*100)}%" for k in ks], vals)
    plt.xlabel("Call budget (Top K%)")
    plt.ylabel("Precision")
    plt.title("Precision@K (Business-usable metric)")
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()

def decile_churn_rate(y_true, y_score, outpath: Path):
    df = pd.DataFrame({"y": y_true, "s": y_score})
    df["decile"] = pd.qcut(df["s"], 10, labels=False, duplicates="drop")
    rates = df.groupby("decile")["y"].mean().sort_index(ascending=False)
    plt.figure()
    plt.plot(range(1, len(rates)+1), rates.values)
    plt.xlabel("Risk decile (1 = highest risk)")
    plt.ylabel("Churn rate")
    plt.title("Churn Rate by Risk Decile")
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.infile)
    y = df["label_cease_next_30d"].astype(int).values
    s = df["score"].astype(float).values

    lift_curve(y, s, outdir / "lift_curve.png")
    precision_at_k_bar(y, s, ks=[0.05, 0.10, 0.20], outpath=outdir / "precision_at_k.png")
    decile_churn_rate(y, s, outdir / "decile_churn_rate.png")

    print("Wrote plots to:", outdir)

if __name__ == "__main__":
    main()
