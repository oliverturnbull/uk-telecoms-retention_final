import argparse
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--time-cutoff", type=str, default=None, help="YYYY-MM-01 for time-based split")
    args = ap.parse_args()

    df = pd.read_parquet(args.infile)

    for col in df.columns:
        if str(df[col].dtype).startswith("Int") or str(df[col].dtype).startswith("UInt"):
            df[col] = df[col].astype("float64")

    df["datevalue"] = pd.to_datetime(df["datevalue"], errors="coerce")
    y = df["label_cease_next_30d"].astype(int)

    num_cols = [
        "contract_dd_cancels","dd_cancel_60_day","ooc_days","speed","line_speed","tenure_days",
        "speed_ratio","speed_gap",
        "call_count","loyalty_call_count","csb_call_count",
        "avg_talk_time_seconds","avg_hold_time_seconds",
        "sum_talk_time_seconds","sum_hold_time_seconds","hold_to_talk_ratio",
        "avg_download_mbs","avg_upload_mbs","std_download_mbs","sum_download_mbs","usage_days_observed","download_mom_change"
    ]
    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in ["contract_status","technology","sales_channel","crm_package_name"] if c in df.columns]

    X = df[num_cols + cat_cols].copy()

    if args.time_cutoff:
        cutoff = pd.to_datetime(args.time_cutoff)
        train_idx = df["datevalue"] < cutoff
        valid_idx = ~train_idx
        X_train, y_train = X.loc[train_idx], y.loc[train_idx]
        X_valid, y_valid = X.loc[valid_idx], y.loc[valid_idx]
        valid_df = df.loc[valid_idx].copy()
    else:
        X_train, X_valid, y_train, y_valid, train_i, valid_i = train_test_split(
            X, y, df.index.values, test_size=0.2, random_state=42, stratify=y
        )
        valid_df = df.loc[valid_i].copy()
 

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])
    model = Pipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=1000, n_jobs=-1))])
    model.fit(X_train, y_train)

    valid_df["score"] = model.predict_proba(X_valid)[:, 1]
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out_scored = outdir / "model_scored.parquet"
    valid_df.to_parquet(out_scored, index=False)

    meta = {
        "rows_train": int(len(X_train)),
        "rows_valid": int(len(X_valid)),
        "pos_rate_train": float(y_train.mean()),
        "pos_rate_valid": float(y_valid.mean()),
        "time_cutoff": args.time_cutoff
    }
    (outdir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote scored validation set: {out_scored}")

if __name__ == "__main__":
    main()
