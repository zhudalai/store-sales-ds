"""モデルのテスト"""

import sys
import pytest
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from modeling import rmse, mae, mape, wmape, evaluate_all, prepare_features


class TestMetrics:
    def test_rmse_perfect(self):
        y = np.array([1, 2, 3])
        assert rmse(y, y) == 0.0

    def test_mae_perfect(self):
        y = np.array([1, 2, 3])
        assert mae(y, y) == 0.0

    def test_mape_with_zeros(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0.1, 1.1, 2.1])
        result = mape(y_true, y_pred)
        assert result > 0
        assert not np.isnan(result)

    def test_wmape(self):
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])
        result = wmape(y_true, y_pred)
        assert 0 < result < 100

    def test_evaluate_all(self):
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])
        metrics = evaluate_all(y_true, y_pred)
        assert "RMSE" in metrics
        assert "MAE" in metrics
        assert "MAPE" in metrics
        assert "WMAPE" in metrics


class TestPrepareFeatures:
    def test_family_encoding(self):
        df = pd.DataFrame({
            "family": ["FOOD", "DRINK", "FOOD"],
            "sales": [100, 200, 300],
        })
        result = prepare_features(df)
        assert "family_enc" in result.columns
        assert result["family_enc"].dtype in [np.int32, np.int64, int]

    def test_lag_fill(self):
        df = pd.DataFrame({
            "family": ["FOOD"] * 3,
            "sales": [100, 200, 300],
            "sales_lag_7": [np.nan, np.nan, 50.0],
        })
        result = prepare_features(df)
        assert result["sales_lag_7"].isna().sum() == 0
