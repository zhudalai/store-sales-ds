"""
ETL Pipeline: データ抽出 → 変換 → データベース格納

対応 JD: データ基盤の構築、分析用データベースの整備・構築
"""

import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    RAW_DIR, PROCESSED_DIR, DB_PATH,
    load_raw_data, ensure_dirs, logger,
)

engine = create_engine(f"sqlite:///{DB_PATH}")


def extract() -> dict[str, pd.DataFrame]:
    """Extract: 原始データ読み込み"""
    logger.info("=== EXTRACT ===")
    ensure_dirs()
    dfs = load_raw_data()
    return dfs


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """train データのクリーニング"""
    df = df.copy()
    # 日付型変換
    df["date"] = pd.to_datetime(df["date"])
    # 売上を float に
    df["sales"] = df["sales"].astype(float)
    # onpromotion の欠損を 0 埋め
    if "onpromotion" in df.columns:
        df["onpromotion"] = df["onpromotion"].fillna(0).astype(int)
    # 異常値フィルタリング（負の売上 → 0）
    df.loc[df["sales"] < 0, "sales"] = 0
    return df


def clean_stores(df: pd.DataFrame) -> pd.DataFrame:
    """stores データのクリーニング"""
    df = df.copy()
    df["store_nbr"] = df["store_nbr"].astype(int)
    return df


def clean_oil(df: pd.DataFrame) -> pd.DataFrame:
    """oil データのクリーニング"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # 欠損値を前方補填（原油価格は連続的）
    df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
    return df


def clean_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """holidays データのクリーニング"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # 祝日タイプを標準化
    df["type"] = df["type"].str.strip()
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """transactions データのクリーニング"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """カレンダー特徴量の追加"""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek  # 0=月曜
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    return df


def add_lag_features(df: pd.DataFrame, group_col: str = "store_nbr",
                     target_col: str = "sales", lags: list = None) -> pd.DataFrame:
    """ラグ特徴量の追加"""
    if lags is None:
        lags = [7, 14, 28]

    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = (
            df.groupby(group_col)[target_col].shift(lag)
        )
    return df


def add_rolling_features(df: pd.DataFrame, group_col: str = "store_nbr",
                         target_col: str = "sales", windows: list = None) -> pd.DataFrame:
    """移動平均特徴量の追加"""
    if windows is None:
        windows = [7, 14, 28]

    df = df.copy()
    for w in windows:
        df[f"{target_col}_rolling_mean_{w}"] = (
            df.groupby(group_col)[target_col]
            .transform(lambda x: x.rolling(w, min_periods=1).mean())
        )
        df[f"{target_col}_rolling_std_{w}"] = (
            df.groupby(group_col)[target_col]
            .transform(lambda x: x.rolling(w, min_periods=1).std())
        )
    return df


def merge_all(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """全テーブルの結合"""
    logger.info("=== MERGE ===")
    train = dfs.get("train").copy()

    # stores を join
    if "stores" in dfs:
        train = train.merge(dfs["stores"], on="store_nbr", how="left")

    # oil を join
    if "oil" in dfs:
        train = train.merge(dfs["oil"], on="date", how="left")

    # transactions を join
    if "transactions" in dfs:
        train = train.merge(
            dfs["transactions"], on=["date", "store_nbr"], how="left"
        )

    # holidays を join（祝日フラグ）
    if "holidays" in dfs:
        holidays = dfs["holidays"][dfs["holidays"]["transferred"] != True] if "transferred" in dfs["holidays"].columns else dfs["holidays"]
        holidays = holidays[["date", "type"]].drop_duplicates()
        holidays.rename(columns={"type": "holiday_type"}, inplace=True)
        train = train.merge(holidays, on="date", how="left")
        train["is_holiday"] = train["holiday_type"].notna().astype(int)

    logger.info(f"Merged shape: {train.shape}")
    return train


def transform(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Transform: クリーニング + 特徴量エンジニアリング"""
    logger.info("=== TRANSFORM ===")

    # 各テーブルのクリーニング
    cleaned = {}
    cleaned["train"] = clean_train(dfs["train"])
    cleaned["stores"] = clean_stores(dfs.get("stores", pd.DataFrame()))
    cleaned["oil"] = clean_oil(dfs.get("oil", pd.DataFrame()))
    cleaned["holidays"] = clean_holidays(dfs.get("holidays", pd.DataFrame()))
    cleaned["transactions"] = clean_transactions(dfs.get("transactions", pd.DataFrame()))

    # 結合
    df = merge_all(cleaned)

    # カレンダー特徴量
    df = add_calendar_features(df)

    # ラグ特徴量（store_nbr + family ごと）
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = add_lag_features(df, group_col="store_nbr")
    df = add_rolling_features(df, group_col="store_nbr")

    logger.info(f"Transformed shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    return df


def load_to_db(df: pd.DataFrame, table_name: str = "sales") -> None:
    """Load: SQLite データベースに格納"""
    logger.info(f"=== LOAD to {table_name} ===")
    df.to_sql(table_name, engine, if_exists="replace", index=False)
    logger.info(f"Saved {len(df)} rows to {DB_PATH} / {table_name}")

    # インデックス作成（パフォーマンス向上）
    with engine.connect() as conn:
        conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_date ON sales(date)"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_store ON sales(store_nbr)"
        ))
        conn.commit()
    logger.info("Indexes created")


def run_etl():
    """ETL パイプラインの実行"""
    logger.info("🚀 Starting ETL Pipeline")

    # Extract
    dfs = extract()
    if "train" not in dfs and "test" not in dfs:
        logger.error(
            "データが見つかりません。data/raw/ に CSV ファイルを配置してください。"
        )
        logger.info(
            "Kaggle からダウンロード: "
            "kaggle competitions download -c store-sales-time-series-forecasting"
        )
        return None

    # Transform
    df = transform(dfs)

    # Load
    load_to_db(df)

    # サマリー出力
    logger.info("\n📊 ETL Summary:")
    logger.info(f"  Total rows: {len(df):,}")
    logger.info(f"  Date range: {df['date'].min()} ~ {df['date'].max()}")
    logger.info(f"  Stores: {df['store_nbr'].nunique()}")
    logger.info(f"  Product families: {df['family'].nunique()}")
    logger.info(f"  Total sales: {df['sales'].sum():,.0f}")
    logger.info("✅ ETL Pipeline completed!")

    return df


if __name__ == "__main__":
    run_etl()
