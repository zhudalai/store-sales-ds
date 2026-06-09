"""
機械学習モデル: 需要予測

対応 JD: 統計モデル・機械学習モデルの開発
  - 「過去の購買データから将来の需要を予測するモデル」
"""

import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DB_PATH, logger

logging.basicConfig(level=logging.INFO)


# ============================================================
# 評価指標
# ============================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def mape(y_true, y_pred, eps=1e-8):
    """Mean Absolute Percentage Error"""
    return np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100


def wmape(y_true, y_pred):
    """Weighted Mean Absolute Percentage Error"""
    return np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8) * 100


def evaluate_all(y_true, y_pred) -> dict:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "WMAPE": wmape(y_true, y_pred),
    }


# ============================================================
# 特徴量エンジニアリング
# ============================================================

FEATURE_COLS = [
    "store_nbr", "family_enc",
    "year", "month", "day", "dayofweek", "is_weekend", "quarter", "weekofyear",
    "is_holiday",
    "sales_lag_7", "sales_lag_14", "sales_lag_28",
    "sales_rolling_mean_7", "sales_rolling_mean_14", "sales_rolling_mean_28",
    "sales_rolling_std_7", "sales_rolling_std_14", "sales_rolling_std_28",
]

TARGET_COL = "sales"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """特徴量準備"""
    df = df.copy()

    # カテゴリエンコーディング
    if "family" in df.columns:
        le = LabelEncoder()
        df["family_enc"] = le.fit_transform(df["family"].astype(str))

    # 欠損値処理（ラグ特徴量）
    lag_cols = [c for c in df.columns if "lag" in c or "rolling" in c]
    for col in lag_cols:
        df[col] = df[col].fillna(0)

    return df


# ============================================================
# LightGBM モデル
# ============================================================

class SalesForecaster:
    """LightGBM ベースの売上予測モデル"""

    def __init__(self, params: dict = None):
        self.params = params or {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "max_depth": 8,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "n_estimators": 1000,
            "early_stopping_rounds": 50,
        }
        self.model = None
        self.feature_importance = None

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
              feature_cols: list = None):
        """モデル学習"""
        if feature_cols is None:
            feature_cols = [c for c in FEATURE_COLS if c in train_df.columns]

        X_train = train_df[feature_cols]
        y_train = train_df[TARGET_COL]
        X_val = val_df[feature_cols]
        y_val = val_df[TARGET_COL]

        logger.info(f"Training samples: {len(X_train):,}")
        logger.info(f"Validation samples: {len(X_val):,}")
        logger.info(f"Features: {feature_cols}")

        callbacks = [lgb.early_stopping(50), lgb.log_evaluation(100)]
        self.model = lgb.LGBMRegressor(
            objective=self.params["objective"],
            metric=self.params["metric"],
            learning_rate=self.params["learning_rate"],
            num_leaves=self.params["num_leaves"],
            max_depth=self.params["max_depth"],
            min_child_samples=self.params["min_child_samples"],
            subsample=self.params["subsample"],
            colsample_bytree=self.params["colsample_bytree"],
            reg_alpha=self.params["reg_alpha"],
            reg_lambda=self.params["reg_lambda"],
            verbose=-1,
            n_estimators=self.params["n_estimators"],
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )

        # 特徴量重要度
        self.feature_importance = pd.DataFrame({
            "feature": feature_cols,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)

        return self

    def predict(self, df: pd.DataFrame, feature_cols: list = None) -> np.ndarray:
        """予測"""
        if feature_cols is None:
            feature_cols = [c for c in FEATURE_COLS if c in df.columns]
        X = df[feature_cols]
        return np.maximum(self.model.predict(X), 0)  # 売上は非負

    def evaluate(self, test_df: pd.DataFrame, feature_cols: list = None) -> dict:
        """評価"""
        y_true = test_df[TARGET_COL].values
        y_pred = self.predict(test_df, feature_cols)
        metrics = evaluate_all(y_true, y_pred)

        logger.info("📊 Evaluation Results:")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")

        return metrics

    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """特徴量重要度を取得"""
        if self.feature_importance is None:
            raise ValueError("Model not trained yet")
        return self.feature_importance.head(top_n)


# ============================================================
# シンプル baseline: Prophet（時系列分解用）
# ============================================================

def run_prophet_baseline(df: pd.DataFrame, store_id: int = 1,
                         periods: int = 30) -> dict:
    """Prophet で単一店舗の予測（baseline）"""
    try:
        from prophet import Prophet
    except ImportError:
        logger.warning("Prophet not installed. Skipping.")
        return {}

    store_df = df[df["store_nbr"] == store_id][["date", "sales"]].copy()
    store_df.columns = ["ds", "y"]
    store_df = store_df.groupby("ds")["y"].sum().reset_index()

    # 学習/テスト分割
    train = store_df.iloc[:-periods]
    test = store_df.iloc[-periods:]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    model.fit(train)

    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)

    # 評価
    pred = forecast.iloc[-periods:]["yhat"].values
    true = test["y"].values
    metrics = evaluate_all(true, pred)

    logger.info(f"📊 Prophet Baseline (Store {store_id}):")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    return {
        "metrics": metrics,
        "forecast": forecast,
        "model": model,
    }


# ============================================================
# メイン実行
# ============================================================

def run_modeling():
    """モデル学習パイプライン"""
    logger.info("🚀 Starting Modeling Pipeline")

    # データ読み込み
    from sqlalchemy import create_engine
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = pd.read_sql("SELECT * FROM sales", engine)
    df["date"] = pd.to_datetime(df["date"])
    logger.info(f"Loaded {len(df):,} rows")

    # 特徴量準備
    df = prepare_features(df)

    # 時間ベースの分割
    # 最後の14日をテストに
    split_date = df["date"].max() - pd.Timedelta(days=14)
    train_df = df[df["date"] <= split_date].copy()
    test_df = df[df["date"] > split_date].copy()

    # さらにバリデーション分割
    val_split = train_df["date"].max() - pd.Timedelta(days=14)
    val_df = train_df[train_df["date"] > val_split].copy()
    train_df = train_df[train_df["date"] <= val_split].copy()

    logger.info(f"Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")

    # LightGBM 学習
    forecaster = SalesForecaster()
    forecaster.train(train_df, val_df)

    # 評価
    metrics = forecaster.evaluate(test_df)

    # 特徴量重要度
    logger.info("\n📊 Feature Importance (Top 15):")
    fi = forecaster.get_feature_importance()
    print(fi.to_string(index=False))

    # Prophet baseline（オプション）
    logger.info("\n--- Prophet Baseline ---")
    prophet_result = run_prophet_baseline(df, store_id=1, periods=14)

    logger.info("✅ Modeling Pipeline completed!")
    return forecaster, metrics


if __name__ == "__main__":
    run_modeling()
