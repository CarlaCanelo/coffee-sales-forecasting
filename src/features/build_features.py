"""Engenharia de features para modelos de previsão de série temporal."""

import pandas as pd
import numpy as np


def add_lag_features(df: pd.DataFrame, target_col: str = "quantity", lags: list[int] | None = None) -> pd.DataFrame:
    """
    Adiciona features de lag ao dataframe diário por produto.

    Parameters
    ----------
    df : DataFrame com colunas [date, coffee_name, <target_col>]
    target_col : coluna alvo para gerar lags
    lags : lista de períodos de lag (em dias)
    """
    if lags is None:
        lags = [1, 7, 14, 30]

    df = df.copy().sort_values(["coffee_name", "date"])

    for lag in lags:
        df[f"{target_col}_lag_{lag}d"] = (
            df.groupby("coffee_name")[target_col]
            .shift(lag)
        )
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "quantity",
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Adiciona médias e desvios padrão móveis ao dataframe diário por produto.

    Parameters
    ----------
    windows : janelas em dias para cálculo das estatísticas móveis
    """
    if windows is None:
        windows = [7, 14, 30]

    df = df.copy().sort_values(["coffee_name", "date"])

    for w in windows:
        df[f"{target_col}_rolling_mean_{w}d"] = (
            df.groupby("coffee_name")[target_col]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"{target_col}_rolling_std_{w}d"] = (
            df.groupby("coffee_name")[target_col]
            .transform(lambda x: x.shift(1).rolling(w, min_periods=1).std())
        )
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona features de calendário derivadas da coluna `date`."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_month"] = df["date"].dt.day
    return df


def build_xgboost_features(
    df: pd.DataFrame,
    target_col: str = "quantity",
    lags: list[int] | None = None,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Pipeline completo de feature engineering para o modelo XGBoost.
    Combina lags, estatísticas móveis e features de calendário.
    Remove linhas com NaN gerados pelos lags iniciais.
    """
    df = add_lag_features(df, target_col=target_col, lags=lags)
    df = add_rolling_features(df, target_col=target_col, windows=windows)
    df = add_calendar_features(df)
    df = df.dropna().reset_index(drop=True)
    return df
