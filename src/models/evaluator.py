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
    """
    MAPE — erro percentual absoluto médio.

    Ignora observações com valor real ≈ 0 para evitar divisão por zero.
    Não recomendado como trigger de retreino em produção quando há
    produtos de baixo volume: um único dia com 0 vendas pode inflar o
    MAPE ao infinito e gerar alarmes falsos. Use `revenue_weighted_wape`
    para triggers de produção.
    """
    mask = np.abs(y_true) > epsilon
    pct_errors = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
    return float(np.mean(pct_errors) * 100)


def weighted_absolute_percentage_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    WAPE — erro percentual absoluto ponderado.

    Mais robusto que MAPE em séries com zeros: usa a soma total
    como denominador, não cada observação individualmente.
    Ainda assim pode ser enganoso quando o volume total do período é
    muito baixo (ex: Cortado com 3 vendas em 30 dias).
    Para triggers de retreino multi-produto, prefira `revenue_weighted_wape`.
    """
    return float(
        np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8) * 100
    )


def revenue_weighted_wape(
    df: pd.DataFrame,
    actual_col: str = "actual",
    predicted_col: str = "predicted",
    revenue_col: str = "revenue",
) -> float:
    """
    WAPE ponderado por receita — métrica recomendada para triggers de retreino.

    Pondera o erro de cada produto pelo seu peso na receita total,
    garantindo que produtos de baixo volume (Espresso, Cortado) não
    inflem o indicador com zeros no denominador.

    Formula
    -------
    RW-WAPE = Σ(receita_i * |real_i - pred_i|) / Σ(receita_i * real_i)

    Propriedade
    -----------
    Com Latte + Americano with Milk representando ~45% da receita,
    um alarme falso em Espresso (0,24% da receita) tem impacto
    desprezível no indicador global.

    Parameters
    ----------
    df : DataFrame com colunas de erro real, predito e receita por observação.
         Pode estar no nível diário (uma linha por produto/dia) ou
         no nível de produto (uma linha por produto com totais do período).
    """
    weights = df[revenue_col].values
    numerator = np.sum(weights * np.abs(df[actual_col].values - df[predicted_col].values))
    denominator = np.sum(weights * np.abs(df[actual_col].values)) + 1e-8
    return float(numerator / denominator * 100)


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

    Returns
    -------
    DataFrame com métricas por produto, ordenado por WAPE crescente.
    Para avaliação global em produção, combine com `revenue_weighted_wape`.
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
