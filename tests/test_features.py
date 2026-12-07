"""Testes unitários para o módulo de feature engineering."""

import pandas as pd
import numpy as np
import pytest
from src.features.build_features import (
    add_lag_features,
    add_rolling_features,
    add_calendar_features,
    build_xgboost_features,
    build_train_test_features,
)


@pytest.fixture
def daily_df():
    """Fixture com série diária sintética por produto."""
    dates = pd.date_range("2024-03-01", periods=60, freq="D")
    products = ["Latte", "Americano"]
    rows = []
    rng = np.random.default_rng(42)
    for product in products:
        for date in dates:
            rows.append({
                "date": date,
                "coffee_name": product,
                "quantity": int(rng.poisson(10)),
                "revenue": float(rng.uniform(20, 60)),
            })
    return pd.DataFrame(rows)


class TestAddLagFeatures:
    def test_creates_lag_columns(self, daily_df):
        result = add_lag_features(daily_df, lags=[1, 7])
        assert "quantity_lag_1d" in result.columns
        assert "quantity_lag_7d" in result.columns

    def test_lag1_is_shifted_by_one(self, daily_df):
        result = add_lag_features(daily_df, lags=[1])
        latte = (
            result[result["coffee_name"] == "Latte"]
            .sort_values("date")
            .reset_index(drop=True)
        )
        assert latte.loc[1, "quantity_lag_1d"] == latte.loc[0, "quantity"]

    def test_first_row_lag_is_nan(self, daily_df):
        result = add_lag_features(daily_df, lags=[1])
        latte_first = (
            result[result["coffee_name"] == "Latte"]
            .sort_values("date")
            .iloc[0]
        )
        assert pd.isna(latte_first["quantity_lag_1d"])

    def test_does_not_mix_products(self, daily_df):
        """Primeiro Americano não deve herdar lag do Latte."""
        result = add_lag_features(daily_df, lags=[1])
        americano_first = (
            result[result["coffee_name"] == "Americano"]
            .sort_values("date")
            .iloc[0]
        )
        assert pd.isna(americano_first["quantity_lag_1d"])


class TestAddRollingFeatures:
    def test_creates_rolling_columns(self, daily_df):
        result = add_rolling_features(daily_df, windows=[7])
        assert "quantity_rolling_mean_7d" in result.columns
        assert "quantity_rolling_std_7d" in result.columns

    def test_rolling_mean_non_negative(self, daily_df):
        result = add_rolling_features(daily_df, windows=[7])
        assert (result["quantity_rolling_mean_7d"].dropna() >= 0).all()

    def test_rolling_uses_only_past_values(self, daily_df):
        """
        Garante que rolling_mean em t usa só valores de t-7..t-1
        (shift(1)). Se uma linha com valor extremo for inserida em t,
        o rolling_mean de t não deve se alterar.
        """
        df = (
            daily_df[daily_df["coffee_name"] == "Latte"]
            .sort_values("date")
            .reset_index(drop=True)
        )
        result_before = add_rolling_features(df.copy(), windows=[7])

        # Altera o valor na linha 10; rolling_mean da linha 10 não deve mudar
        df_modified = df.copy()
        df_modified.loc[10, "quantity"] = 9999
        result_after = add_rolling_features(df_modified, windows=[7])

        val_before = result_before.loc[10, "quantity_rolling_mean_7d"]
        val_after = result_after.loc[10, "quantity_rolling_mean_7d"]
        assert val_before == pytest.approx(val_after, rel=1e-5)

class TestAddCalendarFeatures:
    def test_adds_day_of_week(self, daily_df):
        result = add_calendar_features(daily_df)
        assert "day_of_week" in result.columns

    def test_day_of_week_range(self, daily_df):
        result = add_calendar_features(daily_df)
        assert result["day_of_week"].between(0, 6).all()

    def test_adds_is_weekend(self, daily_df):
        result = add_calendar_features(daily_df)
        assert "is_weekend" in result.columns


class TestBuildXgboostFeatures:
    def test_no_nan_in_output(self, daily_df):
        result = build_xgboost_features(daily_df, lags=[1, 7], windows=[7])
        assert result.isnull().sum().sum() == 0

    def test_fewer_rows_than_input(self, daily_df):
        result = build_xgboost_features(daily_df, lags=[1, 7], windows=[7])
        assert len(result) < len(daily_df)


class TestBuildTrainTestFeatures:
    def test_no_leakage_in_test_lag_1d(self, daily_df):
        """
        O lag_1d do 1º dia de teste deve ser igual ao valor do
        último dia de treino. Verifica que a fronteira treino/teste
        é preservada corretamente.
        """
        cutoff = pd.Timestamp("2024-04-15")
        df_train = daily_df[daily_df["date"] <= cutoff].copy()
        df_test = daily_df[daily_df["date"] > cutoff].copy()

        feat_train, feat_test = build_train_test_features(
            df_train, df_test, lags=[1], windows=[7]
        )

        for product in daily_df["coffee_name"].unique():
            last_train_qty = (
                df_train[df_train["coffee_name"] == product]
                .sort_values("date")
                .iloc[-1]["quantity"]
            )
            first_test_lag = (
                feat_test[feat_test["coffee_name"] == product]
                .sort_values("date")
                .iloc[0]["quantity_lag_1d"]
            )
            assert first_test_lag == pytest.approx(last_train_qty), (
                f"[{product}] lag_1d do 1º dia de teste deve ser "
                "o último valor de treino"
            )

    def test_train_has_no_nan(self, daily_df):
        cutoff = pd.Timestamp("2024-04-15")
        df_train = daily_df[daily_df["date"] <= cutoff].copy()
        df_test = daily_df[daily_df["date"] > cutoff].copy()
        feat_train, _ = build_train_test_features(
            df_train, df_test, lags=[1, 7], windows=[7]
        )
        assert feat_train.isnull().sum().sum() == 0

    def test_no_future_data_in_train_features(self, daily_df):
        """Nenhuma feature de treino pode depender de datas após o cutoff."""
        cutoff = pd.Timestamp("2024-04-15")
        df_train = daily_df[daily_df["date"] <= cutoff].copy()
        df_test = daily_df[daily_df["date"] > cutoff].copy()
        feat_train, _ = build_train_test_features(
            df_train, df_test, lags=[1], windows=[7]
        )
        df_test_corrupted = df_test.copy()
        df_test_corrupted["quantity"] = 9999
        feat_train_check, _ = build_train_test_features(
            df_train, df_test_corrupted, lags=[1], windows=[7]
        )
        # Features de treino devem ser idênticas
        pd.testing.assert_frame_equal(
            feat_train.reset_index(drop=True),
            feat_train_check.reset_index(drop=True),
        )
