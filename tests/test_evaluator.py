"""Testes unitários para as métricas de avaliação."""

import numpy as np
import pandas as pd
import pytest
from src.models.evaluator import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    weighted_absolute_percentage_error,
    evaluate_all,
    evaluate_per_product,
)


class TestMetrics:
    def test_mae_perfect_prediction(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mean_absolute_error(y, y) == pytest.approx(0.0)

    def test_mae_simple(self):
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([8.0, 22.0])
        assert mean_absolute_error(y_true, y_pred) == pytest.approx(2.0)

    def test_rmse_perfect(self):
        y = np.array([5.0, 10.0, 15.0])
        assert root_mean_squared_error(y, y) == pytest.approx(0.0)

    def test_rmse_simple(self):
        y_true = np.array([3.0, 4.0])
        y_pred = np.array([0.0, 0.0])
        expected = np.sqrt((9 + 16) / 2)
        result = root_mean_squared_error(y_true, y_pred)
        assert result == pytest.approx(expected)

    def test_mape_perfect(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mean_absolute_percentage_error(y, y) == pytest.approx(0.0)

    def test_mape_ignores_zeros(self):
        y_true = np.array([0.0, 10.0])
        y_pred = np.array([5.0, 10.0])
        # Só o segundo elemento é considerado; resultado deve ser 0
        assert mean_absolute_percentage_error(
            y_true, y_pred
        ) == pytest.approx(0.0)

    def test_wape_perfect(self):
        y = np.array([10.0, 20.0])
        assert weighted_absolute_percentage_error(y, y) == pytest.approx(0.0)

    def test_evaluate_all_returns_expected_keys(self):
        y = np.array([10.0, 20.0])
        result = evaluate_all(y, y)
        assert set(result.keys()) == {"MAE", "RMSE", "MAPE (%)", "WAPE (%)"}


class TestEvaluatePerProduct:
    def test_returns_one_row_per_product(self):
        df = pd.DataFrame({
            "coffee_name": ["Latte", "Latte", "Americano", "Americano"],
            "actual": [10.0, 12.0, 8.0, 9.0],
            "predicted": [10.0, 12.0, 8.0, 9.0],
        })
        result = evaluate_per_product(df)
        assert len(result) == 2

    def test_contains_expected_columns(self):
        df = pd.DataFrame({
            "coffee_name": ["Latte", "Americano"],
            "actual": [10.0, 8.0],
            "predicted": [10.0, 8.0],
        })
        result = evaluate_per_product(df)
        expected_cols = {
            "coffee_name", "MAE", "RMSE", "MAPE (%)", "WAPE (%)"
        }
        assert expected_cols.issubset(result.columns)
