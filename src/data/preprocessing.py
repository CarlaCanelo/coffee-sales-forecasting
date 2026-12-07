"""Módulo de pré-processamento do dataset de vendas de café."""

import pandas as pd
import numpy as np
from pathlib import Path


DEFAULT_DATA_PATH = Path("data/coffee_sales.csv")


def load_raw_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Carrega o CSV bruto do dataset de vendas de café."""
    df = pd.read_csv(path)
    return df


def parse_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Converte colunas de data/hora para o tipo datetime."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica limpeza básica ao dataframe.

    - Remove duplicatas exatas
    - Filtra transações com valor <= 0
    - Padroniza nomes de produtos
    """
    df = df.copy()
    df = df.drop_duplicates()
    df = df[df["money"] > 0]
    df["coffee_name"] = df["coffee_name"].str.strip().str.title()
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona colunas derivadas de tempo úteis para análise e modelagem."""
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_name()
    df["day_of_week_num"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["month_name"] = df["datetime"].dt.month_name()
    df["week_of_year"] = df["datetime"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = df["day_of_week_num"].isin([5, 6])
    df["period_of_day"] = pd.cut(
        df["hour"],
        bins=[0, 6, 11, 14, 18, 24],
        labels=["madrugada", "manhã", "almoço", "tarde", "noite"],
        right=False,
    )
    return df


def aggregate_daily_by_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega transações em vendas diárias por produto.

    Returns
    -------
    DataFrame com colunas: date, coffee_name, quantity, revenue
    """
    daily = (
        df.groupby(["date", "coffee_name"])
        .agg(quantity=("money", "count"), revenue=("money", "sum"))
        .reset_index()
    )
    # Garante que todos os produtos apareçam em todos os dias
    # (preenche 0 onde não houve venda)
    full_index = pd.MultiIndex.from_product(
        [daily["date"].unique(), daily["coffee_name"].unique()],
        names=["date", "coffee_name"],
    )
    daily = (
        daily.set_index(["date", "coffee_name"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    daily = daily.sort_values(["coffee_name", "date"]).reset_index(drop=True)
    return daily


def run_preprocessing_pipeline(
    path: str | Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Executa o pipeline completo de pré-processamento.

    Returns
    -------
    df_clean : DataFrame com features de tempo adicionadas (nível transação)
    df_daily : DataFrame agregado diariamente por produto
    """
    df = load_raw_data(path)
    df = parse_datetime_columns(df)
    df = clean_data(df)
    df = add_time_features(df)
    df_daily = aggregate_daily_by_product(df)
    return df, df_daily
