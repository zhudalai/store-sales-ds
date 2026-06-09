"""
ETL 定时调度 - Prefect Flow

対応 JD: データ基盤の構築（自動化・スケジュール運用）
中风险改造: Airflow/Prefect 调度（ETL 定时执行）

使用方式:
  # 手动触发
  python src/scheduler.py

  # 定时调度（每日本地 09:00）
  prefect deployment run store-sales-etl/daily-etl

  # 查看 Dashboard
  prefect server start → http://localhost:4200
"""

import sys
from pathlib import Path
from datetime import datetime

from prefect import flow, task, get_run_logger
from prefect.tasks import task_input_hash
from prefect.client.schemas.schedules import CronSchedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH, logger


# ============================================================
# Tasks
# ============================================================

@task(name="extract_data", retries=2, retry_delay_seconds=30)
def extract_data(data_dir: str = "data/raw") -> str:
    """Extract: データ読み込み（パスを返す）"""
    log = get_run_logger()
    log.info("Extracting data from %s", data_dir)
    path = Path(data_dir)
    files = list(path.glob("*.csv"))
    log.info(f"  Found {len(files)} CSV files")
    return str(path)


@task(name="transform_data", retries=1)
def transform_data(data_dir: str) -> str:
    """Transform: データクリーニング + 特徴量エンジニアリング"""
    import pandas as pd
    from etl import clean_train, clean_stores, clean_oil, clean_holidays, \
        clean_transactions, merge_all, add_calendar_features, \
        add_lag_features, add_rolling_features
    log = get_run_logger()

    log.info("Transforming data from %s", data_dir)
    path = Path(data_dir)
    dfs = {}
    for f in path.glob("*.csv"):
        dfs[f.stem] = pd.read_csv(f)

    # Map file stems to expected keys
    def _get(key, *alternatives):
        if key in dfs:
            return dfs[key]
        for alt in alternatives:
            if alt in dfs:
                return dfs[alt]
        return pd.DataFrame()

    cleaned = {
        "train": clean_train(dfs["train"]),
        "stores": clean_stores(_get("stores")),
        "oil": clean_oil(_get("oil")),
        "holidays": clean_holidays(_get("holidays", "holidays_events")),
        "transactions": clean_transactions(_get("transactions")),
    }
    df = merge_all(cleaned)
    df = add_calendar_features(df)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = add_lag_features(df, group_col="store_nbr")
    df = add_rolling_features(df, group_col="store_nbr")

    # Save to parquet for next step
    parquet_path = Path("data/processed/transformed.parquet")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    log.info(f"Transformed shape: {df.shape}, saved to {parquet_path}")
    return str(parquet_path)


@task(name="load_data", retries=3, retry_delay_seconds=10)
def load_data(parquet_path: str) -> str:
    """Load: SQLite に格納"""
    import pandas as pd
    from sqlalchemy import create_engine, text
    log = get_run_logger()

    df = pd.read_parquet(parquet_path)
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df.to_sql("sales", engine, if_exists="replace", index=False)

    with engine.connect() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_date ON sales(date)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS idx_store ON sales(store_nbr)"))
        conn.commit()

    log.info(f"Loaded {len(df):,} rows to {DB_PATH}")
    return f"{len(df):,} rows loaded"


@task(name="run_quality_check")
def run_quality_check() -> str:
    """データ品質チェック"""
    from data_quality import DataQualityChecker
    log = get_run_logger()

    checker = DataQualityChecker(str(DB_PATH))
    report = checker.run_all_checks("sales")
    summary = report.summary()
    log.info(summary)

    status = "PASSED" if report.passed else f"FAILED ({report.error_count} errors)"
    log.info(f"Quality check: {status}")
    return status


@task(name="train_model")
def train_model() -> dict:
    """ML モデル学習"""
    import pandas as pd
    from sqlalchemy import create_engine
    from modeling import SalesForecaster, prepare_features
    log = get_run_logger()

    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = pd.read_sql("SELECT * FROM sales", engine)
    df["date"] = pd.to_datetime(df["date"])
    df = prepare_features(df)

    split_date = df["date"].max() - pd.Timedelta(days=28)
    val_split = df["date"].max() - pd.Timedelta(days=14)

    train_df = df[df["date"] <= split_date]
    val_df = df[(df["date"] > split_date) & (df["date"] <= val_split)]
    test_df = df[df["date"] > val_split]

    if len(test_df) == 0:
        log.warning("No test data available, skipping training")
        return {"status": "skipped"}

    forecaster = SalesForecaster()
    forecaster.train(train_df, val_df)
    metrics = forecaster.evaluate(test_df)

    log.info(f"Model metrics: WMAPE={metrics['WMAPE']:.2f}%, RMSE={metrics['RMSE']:.2f}")
    return {"status": "trained", "metrics": {k: float(v) for k, v in metrics.items()}}


# ============================================================
# Flow
# ============================================================

@flow(name="store-sales-etl", log_prints=True)
def etl_flow(data_dir: str = "data/raw"):
    """ETL パイプライン Flow"""
    dfs = extract_data(data_dir)
    transformed = transform_data(dfs)
    load_result = load_data(transformed)
    quality_result = run_quality_check()
    return {"load": load_result, "quality": quality_result}


@flow(name="store-sales-ml-pipeline", log_prints=True)
def ml_pipeline_flow():
    """ML パイプライン Flow: ETL + 学習"""
    dfs = extract_data("data/raw")
    transformed = transform_data(dfs)
    load_data(transformed)
    run_quality_check()
    model_result = train_model()
    return model_result


# ============================================================
# Deployment
# ============================================================

def create_deployment():
    """Prefect Deployment 作成"""
    # ETL 毎日 09:00 実行
    etl_flow.deploy(
        name="daily-etl",
        schedule=CronSchedule(cron="0 9 * * *"),
        work_pool_name="default",
    )
    print("Deployment created: daily-etl (09:00 daily)")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse
    import os

    # Fix SSL certificate issue on Windows
    os.environ.pop("SSL_CERT_FILE", None)
    os.environ["PREFECT_HOME"] = os.path.join(
        os.path.expanduser("~"), ".prefect"
    )

    parser = argparse.ArgumentParser(description="Store Sales ETL Scheduler")
    parser.add_argument("action", choices=["etl", "ml", "test"],
                        default="test", nargs="?",
                        help="Action: etl / ml / test")
    parser.add_argument("--data-dir", default="data/raw",
                        help="Raw data directory")

    args = parser.parse_args()

    if args.action == "test":
        # Quick test with simple data
        from prefect import flow, task as ptask

        @ptask(name="hello")
        def hello_task():
            print("Prefect 3.x is working!")
            return "ok"

        @flow(name="test-flow", log_prints=True)
        def test_flow():
            return hello_task()

        result = test_flow()
        print(f"Test result: {result}")

    elif args.action == "etl":
        result = etl_flow(args.data_dir)
        print(f"\nETL Result: {result}")
    elif args.action == "ml":
        result = ml_pipeline_flow()
        print(f"\nML Pipeline Result: {result}")
