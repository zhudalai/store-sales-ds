"""
レコメンドモジュール

対応 JD: 「顧客の属性に応じて最適な商品を推薦するモデル」
  - 協調フィルタリング（Surprise）
  - 顧客セグメンテーション（K-Means）
"""

import os
import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH, logger


# ============================================================
# 協調フィルタリング（Surprise）
# ============================================================

def download_movielens():
    """MovieLens 100K データセットをダウンロード"""
    import os
    data_dir = os.path.join(os.path.expanduser("~"), ".surprise_data", "ml-100k")
    u_data = os.path.join(data_dir, "u.data")
    if not os.path.exists(u_data):
        os.makedirs(data_dir, exist_ok=True)
        import zipfile, urllib.request
        url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        zip_path = os.path.join(data_dir, "ml-100k.zip")
        logger.info("Downloading MovieLens 100K dataset...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)
        os.remove(zip_path)
        logger.info("MovieLens 100K downloaded and extracted.")
    return u_data


def build_collaborative_filtering(data_path: str = None):
    """MovieLens データセットで協調フィルタリング"""
    try:
        from surprise import SVD, Dataset, Reader, accuracy
        from surprise.model_selection import cross_validate
    except ImportError:
        logger.warning("Surprise not installed. Run: pip install scikit-surprise")
        return None

    # データセット準備
    if data_path is None:
        data_dir = download_movielens()
        data_path = os.path.join(data_dir, "ml-100k", "u.data")

    # データ読み込み
    reader = Reader(line_format="user item rating timestamp", sep="\t", rating_scale=(1, 5))
    if os.path.exists(data_path):
        data = Dataset.load_from_file(data_path, reader=reader)
    else:
        # Surprise 組み込みデータセット（ダウンロード済みの場合）
        import subprocess
        subprocess.run(["python", "-c", "import os; os.environ['SURPRISE_NO_PLOT']='1'; from surprise import Dataset; Dataset.load_builtin('ml-100k')"],
                       check=True, env={**os.environ, "SURPRISE_NO_PLOT": "1"})
        data = Dataset.load_builtin("ml-100k")

    trainset = data.build_full_trainset()

    # SVD モデル
    algo = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
    algo.fit(trainset)

    # 交差検証
    cv_results = cross_validate(algo, data, measures=["RMSE", "MAE"], cv=3)

    logger.info(f"CF Results - RMSE: {cv_results['test_rmse'].mean():.4f}, "
                f"MAE: {cv_results['test_mae'].mean():.4f}")

    return algo


# ============================================================
# 顧客セグメンテーション（K-Means）
# ============================================================

def customer_segmentation(n_clusters: int = 5) -> pd.DataFrame:
    """購買行動ベースの顧客セグメンテーション"""
    from sqlalchemy import create_engine
    engine = create_engine(f"sqlite:///{DB_PATH}")

    # 店舗ごとに購買パターンを集計
    query = """
        SELECT
            store_nbr,
            AVG(sales) AS avg_sales,
            SUM(sales) AS total_sales,
            COUNT(DISTINCT date) AS active_days,
            AVG(CASE WHEN is_holiday = 1 THEN sales END) AS avg_holiday_sales,
            AVG(CASE WHEN is_weekend = 1 THEN sales END) AS avg_weekend_sales,
            AVG(CASE WHEN is_weekend = 0 THEN sales END) AS avg_weekday_sales,
            COUNT(DISTINCT family) AS category_count
        FROM sales
        GROUP BY store_nbr
    """
    df = pd.read_sql(query, engine)

    # 特徴量
    feature_cols = [
        "avg_sales", "total_sales", "active_days",
        "avg_holiday_sales", "avg_weekend_sales", "avg_weekday_sales",
        "category_count",
    ]
    X = df[feature_cols].fillna(0)

    # 標準化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["segment"] = kmeans.fit_predict(X_scaled)

    # セグメント解説
    segment_summary = df.groupby("segment")[feature_cols].mean()
    logger.info("\n📊 Customer Segments:")
    print(segment_summary.to_string())

    return df


# ============================================================
# 商品レコメンド（購買ベース）
# ============================================================

def product_recommendation(top_n: int = 10) -> pd.DataFrame:
    """カテゴリ別人気商品ランキング"""
    from sqlalchemy import create_engine
    engine = create_engine(f"sqlite:///{DB_PATH}")

    query = """
        SELECT
            family AS product_category,
            SUM(sales) AS total_sales,
            AVG(sales) AS avg_daily_sales,
            COUNT(DISTINCT store_nbr) AS store_count
        FROM sales
        GROUP BY family
        ORDER BY total_sales DESC
        LIMIT :limit
    """
    df = pd.read_sql(query, engine, params={"limit": top_n})
    return df


def store_recommendation(store_id: int, top_n: int = 5) -> pd.DataFrame:
    """特定店舗向けカテゴリレコメンド"""
    from sqlalchemy import create_engine
    engine = create_engine(f"sqlite:///{DB_PATH}")

    query = """
        SELECT
            family AS product_category,
            SUM(sales) AS total_sales,
            AVG(sales) AS avg_daily_sales
        FROM sales
        WHERE store_nbr = :store_id
        GROUP BY family
        ORDER BY total_sales DESC
        LIMIT :limit
    """
    df = pd.read_sql(query, engine, params={"store_id": store_id, "limit": top_n})
    return df


def run_recommendation():
    """レコメンドパイプライン実行"""
    logger.info("🚀 Starting Recommendation Pipeline")

    # 1. 協調フィルタリング
    logger.info("\n--- Collaborative Filtering ---")
    cf_model = build_collaborative_filtering()

    # 2. 顧客セグメンテーション
    logger.info("\n--- Customer Segmentation ---")
    segments = customer_segmentation()

    # 3. 商品レコメンド
    logger.info("\n--- Product Recommendation ---")
    top_products = product_recommendation()
    print(top_products.to_string(index=False))

    logger.info("✅ Recommendation Pipeline completed!")
    return cf_model, segments, top_products


if __name__ == "__main__":
    run_recommendation()
