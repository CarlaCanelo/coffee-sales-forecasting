"""Testes unitários para o módulo de pré-processamento."""

import pandas as pd
import numpy as np
import pytest
from src.data.preprocessing import (
    parse_datetime_columns,
    clean_data,
    add_time_features,
    aggregate_daily_by_product,
)


@pytest.fixture
def raw_df():
    """Fixture com dados sintéticos que reproduzem o schema do dataset real."""
    return pd.DataFrame({
        "date": ["2024-03-01", "2024-03-01", "2024-03-02", "2024-03-02"],
        "datetime": [
            "2024-03-01 09:15:00",
            "2024-03-01 11:30:00",
            "2024-03-02 08:45:00",
            "2024-03-02 14:00:00",
        ],
        "cash_type": ["card", "card", "cash", "card"],
        "card": ["ABC123", "DEF456", None, "GHI789"],
        "money": [5.5, 4.0, 3.5, 5.5],
        "coffee_name": ["latte", "Americano", "latte", "espresso"],
    })


class TestParseDatetimeColumns:
    def test_converts_date_to_datetime(self, raw_df):
        result = parse_datetime_columns(raw_df)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_converts_datetime_to_datetime(self, raw_df):
        result = parse_datetime_columns(raw_df)
        assert pd.api.types.is_datetime64_any_dtype(result["datetime"])

    def test_does_not_mutate_input(self, raw_df):
        original_dtype = raw_df["date"].dtype
        parse_datetime_columns(raw_df)
        assert raw_df["date"].dtype == original_dtype


class TestCleanData:
    def test_removes_zero_money(self, raw_df):
        raw_df.loc[0, "money"] = 0
        result = clean_data(parse_datetime_columns(raw_df))
        assert (result["money"] > 0).all()

    def test_normalizes_product_names(self, raw_df):
        result = clean_data(parse_datetime_columns(raw_df))
        # title() deve capitalizar "latte" -> "Latte"
        assert "Latte" in result["coffee_name"].values

    def test_removes_duplicates(self, raw_df):
        df_with_dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
        df_with_dup = parse_datetime_columns(df_with_dup)
        result = clean_data(df_with_dup)
        assert len(result) == len(df_with_dup) - 1


class TestAddTimeFeatures:
    def test_adds_hour_column(self, raw_df):
        df = parse_datetime_columns(raw_df)
        result = add_time_features(df)
        assert "hour" in result.columns

    def test_hour_range(self, raw_df):
        df = parse_datetime_columns(raw_df)
        result = add_time_features(df)
        assert result["hour"].between(0, 23).all()

    def test_adds_is_weekend(self, raw_df):
        df = parse_datetime_columns(raw_df)
        result = add_time_features(df)
        assert "is_weekend" in result.columns
        assert result["is_weekend"].dtype == bool


class TestAggregateDailyByProduct:
    def test_output_has_expected_columns(self, raw_df):
        df = clean_data(parse_datetime_columns(raw_df))
        result = aggregate_daily_by_product(df)
        expected_cols = {
            "date", "coffee_name", "quantity", "revenue"
        }
        assert expected_cols.issubset(result.columns)

    def test_quantity_matches_transaction_count(self, raw_df):
        df = clean_data(parse_datetime_columns(raw_df))
        result = aggregate_daily_by_product(df)
        # 2024-03-01 tem 1 Latte e 1 Americano
        latte_day1 = result[
            (result["date"] == pd.Timestamp("2024-03-01")) &
            (result["coffee_name"] == "Latte")
        ]["quantity"].values[0]
        assert latte_day1 == 1

    def test_zero_filled_for_missing_combos(self, raw_df):
        df = clean_data(parse_datetime_columns(raw_df))
        result = aggregate_daily_by_product(df)
        # Espresso não aparece em 2024-03-01, mas deve ter linha com quantity=0
        espresso_day1 = result[
            (result["date"] == pd.Timestamp("2024-03-01")) &
            (result["coffee_name"] == "Espresso")
        ]["quantity"].values[0]
        assert espresso_day1 == 0
