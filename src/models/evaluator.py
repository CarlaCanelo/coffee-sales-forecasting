"""Métricas de avaliação para modelos de previsão de demanda."""

import numpy as np
import pandas as pd


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAE — erro absoluto médio."""
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE — raiz do erro quadrático médio."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-8,
) -> float:
    """MAPE — erro percentual absoluto médio. Ignora zeros no denominador."""
    mask = np.abs(y_true) > epsilon
    pct_errors = np.abs(
        (y_true[mask] - y_pred[mask]) / y_true[mask]
    )
    return float(np.mean(pct_errors) * 100)


def weighted_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    WAPE — erro percentual absoluto ponderado.
    Preferível ao MAPE em séries com zeros ou baixo volume,
    pois pondera pelo total real.
    """
    abs_errors = np.sum(np.abs(y_true - y_pred))
    return float(
        abs_errors / (np.sum(np.abs(y_true)) + 1e-8) * 100
    )


def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE, MAPE e WAPE de uma só vez."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred),
        "WAPE (%)": weighted_absolute_percentage_error(y_true, y_pred),
    }


def evaluate_per_product(
    df: pd.DataFrame,
    actual_col: str = "actual",
    predicted_col: str = "predicted",
    product_col: str = "coffee_name",
) -> pd.DataFrame:
    """
    Calcula métricas de avaliação por produto.

    Parameters
    ----------
    df : DataFrame com colunas de produto, valor real e predito

    Returns
    -------
    DataFrame com métricas por produto, ordenado por WAPE crescente
    """
    records = []
    for product, group in df.groupby(product_col):
        metrics = evaluate_all(
            y_true=group[actual_col].values,
            y_pred=group[predicted_col].values,
        )
        metrics[product_col] = product
        records.append(metrics)
    return (
        pd.DataFrame(records)
        .sort_values("WAPE (%)")
        .reset_index(drop=True)
        [[product_col, "MAE", "RMSE", "MAPE (%)", "WAPE (%)"]]
    )
