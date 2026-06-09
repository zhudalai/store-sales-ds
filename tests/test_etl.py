"""ETL パイプラインのテスト"""

import sys
import pytest
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from etl import clean_train, clean_oil, add_calendar_features, add_lag_features


@pytest.fixture
def sample_train():
    return pd.DataFrame({
        "date": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "store_nbr": [1, 1, 1],
        "family": ["FOOD", "FOOD", "FOOD"],
        "sales": [100.0, 200.0, -50.0],  # 負の売上あり
        "onpromotion": [0, 1, None],      # 欠損あり
    })


@pytest.fixture
def sample_oil():
    return pd.DataFrame({
        "date": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "dcoilwtico": [None, 80.0, 81.0],  # 最初の値が欠損
    })


class TestCleanTrain:
    def test_date_conversion(self, sample_train):
        result = clean_train(sample_train)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_negative_sales_to_zero(self, sample_train):
        result = clean_train(sample_train)
        assert (result["sales"] >= 0).all()
        assert result.loc[result["date"] == pd.Timestamp("2023-01-03"), "sales"].values[0] == 0

    def test_onpromotion_fill(self, sample_train):
        result = clean_train(sample_train)
        assert result["onpromotion"].isna().sum() == 0


class TestCleanOil:
    def test_forward_fill(self, sample_oil):
        result = clean_oil(sample_oil)
        assert result["dcoilwtico"].isna().sum() == 0

    def test_date_conversion(self, sample_oil):
        result = clean_oil(sample_oil)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])


class TestCalendarFeatures:
    def test_add_year_month(self):
        df = pd.DataFrame({"date": pd.to_datetime(["2023-06-15"])})
        result = add_calendar_features(df)
        assert result["year"].values[0] == 2023
        assert result["month"].values[0] == 6

    def test_weekend_flag(self):
        df = pd.DataFrame({"date": pd.to_datetime([
            "2023-01-02",  # 月曜
            "2023-01-07",  # 土曜
        ])})
        result = add_calendar_features(df)
        assert result["is_weekend"].values[0] == 0
        assert result["is_weekend"].values[1] == 1


class TestLagFeatures:
    def test_lag_7(self):
        dates = pd.date_range("2023-01-01", periods=10)
        df = pd.DataFrame({
            "store_nbr": [1] * 10,
            "sales": range(10),
            "date": dates,
        })
        result = add_lag_features(df, lags=[7])
        assert pd.isna(result["sales_lag_7"].iloc[6])
        assert result["sales_lag_7"].iloc[7] == 0.0
