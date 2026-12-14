import argparse
import subprocess
import sys
import time
from datetime import datetime
import duckdb

DBT_DIR = "transformation"
DUCKDB_PATH = "data/lakehouse.duckdb"
GOLD_S3_PATH = "s3://lakehouse/gold/fct_zone_surge_features.parquet"


def run_dbt_command(command: list[str]):
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Running: {' '.join(command)}")
    result = subprocess.run(command, cwd=DBT_DIR, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def export_gold_to_rustfs():
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Exporting Gold table to {GOLD_S3_PATH}...")
    con = duckdb.connect(DUCKDB_PATH)
    try:
        con.execute("LOAD httpfs;")
        con.execute("""
            CREATE OR REPLACE SECRET rustfs_secret (
                TYPE S3,
                KEY_ID 'admin',
                SECRET 'password123',
                REGION 'us-east-1',
                ENDPOINT 'localhost:9000',
                USE_SSL false,
                URL_STYLE 'path'
            );
        """)
        row_count = con.execute("SELECT COUNT(*) FROM fct_zone_surge_features").fetchone()[0]
        con.execute(f"""
            COPY (SELECT * FROM fct_zone_surge_features)
            TO '{GOLD_S3_PATH}'
            (FORMAT PARQUET);
        """)
        print(f"Exported {row_count} Gold rows -> {GOLD_S3_PATH}")
    finally:
        con.close()


def run_pipeline():
    run_dbt_command(["dbt", "run", "--profiles-dir", "."])
    run_dbt_command(["dbt", "test", "--profiles-dir", "."])
    export_gold_to_rustfs()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Pipeline cycle complete.")


def main():
    parser = argparse.ArgumentParser(description="Run Bengaluru Lakehouse dbt + Gold export pipeline.")
    parser.add_argument("--loop", action="store_true", help="Run continuously on a schedule.")
    parser.add_argument("--interval", type=int, default=600, help="Seconds between runs (default: 600).")
    args = parser.parse_args()

    if not args.loop:
        run_pipeline()
        return

    print(f"Starting scheduled pipeline (every {args.interval}s). Press Ctrl+C to stop.")
    try:
        while True:
            try:
                run_pipeline()
            except Exception as e:
                print(f"Pipeline error: {e}", file=sys.stderr)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nScheduled pipeline stopped.")


if __name__ == "__main__":
    main()