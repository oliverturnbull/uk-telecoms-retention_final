import argparse
from pathlib import Path
import duckdb
import pandas as pd

def build_features(data_dir: Path, horizon_days: int = 30) -> pd.DataFrame:
    con = duckdb.connect()
    cease_path = str(data_dir / "cease.csv")
    calls_path = str(data_dir / "calls.csv")
    cust_path  = str(data_dir / "customer_info.parquet")
    usage_path = str(data_dir / "usage.parquet")

    con.execute(f"""
        CREATE OR REPLACE TABLE customer AS
        SELECT
            CAST(unique_customer_identifier AS VARCHAR) AS unique_customer_identifier,
            CAST(datevalue AS DATE) AS datevalue,
            contract_status,
            contract_dd_cancels,
            dd_cancel_60_day,
            ooc_days,
            technology,
            speed,
            line_speed,
            sales_channel,
            crm_package_name,
            tenure_days
        FROM read_parquet('{cust_path}');
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE calls_raw AS
        SELECT
            CAST(unique_customer_identifier AS VARCHAR) AS unique_customer_identifier,
            CAST(event_date AS DATE) AS event_date,
            CAST(call_type AS VARCHAR) AS call_type,
            CAST(talk_time_seconds AS DOUBLE) AS talk_time_seconds,
            CAST(hold_time_seconds AS DOUBLE) AS hold_time_seconds
        FROM read_csv_auto('{calls_path}', IGNORE_ERRORS=true);
    """)

    con.execute("""
        CREATE OR REPLACE TABLE calls_month AS
        SELECT
            unique_customer_identifier,
            DATE_TRUNC('month', event_date) AS datevalue,
            COUNT(*) AS call_count,
            SUM(CASE WHEN call_type = 'Loyalty' THEN 1 ELSE 0 END) AS loyalty_call_count,
            SUM(CASE WHEN call_type = 'CS&B' THEN 1 ELSE 0 END) AS csb_call_count,
            AVG(talk_time_seconds) AS avg_talk_time_seconds,
            AVG(hold_time_seconds) AS avg_hold_time_seconds,
            SUM(talk_time_seconds) AS sum_talk_time_seconds,
            SUM(hold_time_seconds) AS sum_hold_time_seconds,
            AVG(CASE WHEN talk_time_seconds > 0 THEN hold_time_seconds / talk_time_seconds ELSE NULL END) AS hold_to_talk_ratio
        FROM calls_raw
        GROUP BY 1,2;
    """)

    usage_exists = Path(usage_path).exists()
    if usage_exists:
        con.execute(f"""
            CREATE OR REPLACE TABLE usage_month AS
            WITH u AS (
              SELECT
                CAST(unique_customer_identifier AS VARCHAR) AS unique_customer_identifier,
                CAST(calendar_date AS DATE) AS calendar_date,
                CAST(usage_download_mbs AS DOUBLE) AS usage_download_mbs,
                CAST(usage_upload_mbs AS DOUBLE) AS usage_upload_mbs
              FROM read_parquet('{usage_path}')
            )
            SELECT
              unique_customer_identifier,
              DATE_TRUNC('month', calendar_date) AS datevalue,
              AVG(usage_download_mbs) AS avg_download_mbs,
              AVG(usage_upload_mbs) AS avg_upload_mbs,
              STDDEV_SAMP(usage_download_mbs) AS std_download_mbs,
              SUM(usage_download_mbs) AS sum_download_mbs,
              COUNT(*) AS usage_days_observed
            FROM u
            GROUP BY 1,2;
        """)

        con.execute("""
            CREATE OR REPLACE TABLE usage_month_enriched AS
            SELECT
              *,
              (avg_download_mbs - LAG(avg_download_mbs) OVER (PARTITION BY unique_customer_identifier ORDER BY datevalue))
               / NULLIF(LAG(avg_download_mbs) OVER (PARTITION BY unique_customer_identifier ORDER BY datevalue), 0)
               AS download_mom_change
            FROM usage_month;
        """)
    else:
        con.execute("""
            CREATE OR REPLACE TABLE usage_month_enriched AS
            SELECT NULL::VARCHAR AS unique_customer_identifier, NULL::DATE AS datevalue,
                   NULL::DOUBLE AS avg_download_mbs, NULL::DOUBLE AS avg_upload_mbs,
                   NULL::DOUBLE AS std_download_mbs, NULL::DOUBLE AS sum_download_mbs,
                   NULL::BIGINT AS usage_days_observed, NULL::DOUBLE AS download_mom_change
            LIMIT 0;
        """)

    con.execute(f"""
        CREATE OR REPLACE TABLE cease_first AS
        SELECT
          CAST(unique_customer_identifier AS VARCHAR) AS unique_customer_identifier,
          MIN(CAST(cease_placed_date AS DATE)) AS first_cease_date
        FROM read_csv_auto('{cease_path}', IGNORE_ERRORS=true)
        GROUP BY 1;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE model_table AS
        SELECT
          c.*,
          CASE WHEN c.speed IS NULL OR c.speed = 0 THEN NULL ELSE c.line_speed / c.speed END AS speed_ratio,
          GREATEST(c.speed - c.line_speed, 0) AS speed_gap,
          cm.call_count,
          cm.loyalty_call_count,
          cm.csb_call_count,
          cm.avg_talk_time_seconds,
          cm.avg_hold_time_seconds,
          cm.sum_talk_time_seconds,
          cm.sum_hold_time_seconds,
          cm.hold_to_talk_ratio,
          um.avg_download_mbs,
          um.avg_upload_mbs,
          um.std_download_mbs,
          um.sum_download_mbs,
          um.usage_days_observed,
          um.download_mom_change,
          cf.first_cease_date
        FROM customer c
        LEFT JOIN calls_month cm
          ON c.unique_customer_identifier = cm.unique_customer_identifier
         AND c.datevalue = cm.datevalue
        LEFT JOIN usage_month_enriched um
          ON c.unique_customer_identifier = um.unique_customer_identifier
         AND c.datevalue = um.datevalue
        LEFT JOIN cease_first cf
          ON c.unique_customer_identifier = cf.unique_customer_identifier;
    """)

    df = con.execute("SELECT * FROM model_table").df()
    df["datevalue"] = pd.to_datetime(df["datevalue"], errors="coerce")
    df["first_cease_date"] = pd.to_datetime(df["first_cease_date"], errors="coerce")

    horizon = pd.Timedelta(days=horizon_days)
    df["label_cease_next_30d"] = (
        df["first_cease_date"].notna()
        & (df["first_cease_date"] > df["datevalue"])
        & (df["first_cease_date"] <= df["datevalue"] + horizon)
    ).astype(int)

    for col in [
        "call_count","loyalty_call_count","csb_call_count",
        "avg_talk_time_seconds","avg_hold_time_seconds",
        "sum_talk_time_seconds","sum_hold_time_seconds","hold_to_talk_ratio"
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--horizon-days", type=int, default=30)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = build_features(data_dir, horizon_days=args.horizon_days)
    df.to_parquet(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")

if __name__ == "__main__":
    main()
