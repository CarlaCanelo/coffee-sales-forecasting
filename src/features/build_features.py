"""Engenharia de features para modelos de previsão de série temporal."""

import pandas as pd
import numpy as np


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "quantity",
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """
    Adiciona features de lag ao dataframe diário por produto.

    Cada lag usa shift(n), garantindo que a linha em t só enxerga
    o valor de t-n (passado). Sem leakage.

    Parameters
    ----------
    df : DataFrame com colunas [date, coffee_name, <target_col>]
    target_col : coluna alvo
    lags : lista de períodos de lag em dias (padrão: [1, 7, 14])
    """
    if lags is None:
        lags = [1, 7, 14]

    df = df.copy().sort_values(["coffee_name", "date"])
    for lag in lags:
        df[f"{target_col}_lag_{lag}d"] = (
            df.groupby("coffee_name")[target_col].shift(lag)
        )
    return df


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "quantity",
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Adiciona médias e desvios padrão móveis ao dataframe diário por produto.

    Usa shift(1) antes da janela, garantindo que a janela de tamanho w
    cobre [t-w, t-1] — apenas valores passados. Sem leakage.

    Parameters
    ----------
    windows : janelas em dias (padrão: [7, 14])
    """
    if windows is None:
        windows = [7, 14]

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


def build_train_test_features(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str = "quantity",
    lags: list[int] | None = None,
    windows: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computa features de lag/rolling com proteção rigorosa contra data leakage.

    Estratégia
    ----------
    Lags e médias móveis são calculados sobre a série combinada
    (treino + teste), ordenada por data. Isso é **necessário** para
    que as primeiras linhas do teste tenham lags válidos
    (ex: lag_1d do 1º dia de teste = último dia de treino).

    A proteção contra leakage é garantida pelo `shift(≥1)` em todas
    as operações: cada linha em t só enxerga valores de t-1 ou
    anteriores — nunca o seu próprio valor ou datas futuras.
    O split por data é feito após o cálculo.

    Parameters
    ----------
    df_train : dados de treino [date, coffee_name, <target_col>]
    df_test  : dados de teste  [date, coffee_name, <target_col>]

    Returns
    -------
    df_feat_train, df_feat_test : DataFrames com features prontas para uso
    """
    cutoff = pd.to_datetime(df_train["date"]).max()

    # Combina e ordena para garantir lags corretos na fronteira treino/teste
    df_combined = (
        pd.concat([df_train, df_test], ignore_index=True)
        .sort_values(["coffee_name", "date"])
        .reset_index(drop=True)
    )

    df_combined = add_lag_features(
        df_combined, target_col=target_col, lags=lags
    )
    df_combined = add_rolling_features(
        df_combined, target_col=target_col, windows=windows
    )
    df_combined = add_calendar_features(df_combined)

    df_combined["date"] = pd.to_datetime(df_combined["date"])

    # Separa de volta — dropna apenas no treino
    # (linhas iniciais sem histórico suficiente)
    df_feat_train = (
        df_combined[df_combined["date"] <= cutoff]
        .dropna()
        .reset_index(drop=True)
    )
    df_feat_test = (
        df_combined[df_combined["date"] > cutoff]
        .reset_index(drop=True)
    )
    return df_feat_train, df_feat_test


def build_xgboost_features(
    df: pd.DataFrame,
    target_col: str = "quantity",
    lags: list[int] | None = None,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Pipeline de features para uso em contexto sem divisão explícita
    (ex: treino final em todo o histórico antes de prever o futuro).

    Para validação com conjunto de teste, use `build_train_test_features`.
    """
    df = add_lag_features(df, target_col=target_col, lags=lags)
    df = add_rolling_features(df, target_col=target_col, windows=windows)
    df = add_calendar_features(df)
    df = df.dropna().reset_index(drop=True)
    return df
