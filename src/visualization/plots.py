"""Visualizações reutilizáveis para análise e apresentação dos resultados."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Optional

FIGSIZE_DEFAULT = (12, 5)

# Cores fixas por produto — mantidas consistentes em todos os gráficos
PRODUCT_COLORS: dict[str, str] = {
    "Americano":           "#1f77b4",  # azul
    "Americano with Milk": "#ff7f0e",  # laranja
    "Cappuccino":          "#2ca02c",  # verde
    "Cocoa":               "#d62728",  # vermelho
    "Cortado":             "#9467bd",  # roxo
    "Espresso":            "#8c564b",  # marrom
    "Hot Chocolate":       "#e377c2",  # rosa
    "Latte":               "#bcbd22",  # amarelo-verde
}
_FALLBACK_COLOR = "#888888"


def plot_revenue_by_product(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Gráfico de barras horizontais com receita total por produto."""
    revenue = (
        df.groupby("coffee_name")["money"]
        .sum()
        .sort_values()
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    colors = [PRODUCT_COLORS.get(p, _FALLBACK_COLOR) for p in revenue.index]
    revenue.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Receita Total por Produto", fontsize=14, fontweight="bold")
    ax.set_xlabel("Receita (R$)")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"R${x:,.0f}")
    )
    for bar in ax.patches:
        ax.text(
            bar.get_width() + revenue.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"R${bar.get_width():,.0f}",
            va="center", fontsize=9,
        )
    return ax


def plot_abc_curve(
    abc_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Curva ABC com % cumulativa de receita por produto."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    colors = {"A": "#2ecc71", "B": "#f39c12", "C": "#e74c3c"}
    bar_colors = [colors[c] for c in abc_df["abc_class"]]
    ax.bar(
        abc_df["coffee_name"],
        abc_df["revenue_pct"],
        color=bar_colors,
        alpha=0.8,
    )
    ax2 = ax.twinx()
    ax2.plot(
        abc_df["coffee_name"],
        abc_df["cumulative_pct"],
        color="navy",
        marker="o",
        linewidth=2,
    )
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax2.set_ylabel("Receita Cumulativa (%)")
    ax.set_title(
        "Curva ABC — Classificação de Produtos por Receita",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Produto")
    ax.set_ylabel("Participação na Receita (%)")
    ax.tick_params(axis="x", rotation=30)
    handles = [
        mpatches.Patch(facecolor=color, alpha=0.8, label=f"Classe {cls}")
        for cls, color in colors.items()
    ]
    ax.legend(handles=handles, loc="upper left")
    return ax


def plot_daily_sales_heatmap(
    df_daily: pd.DataFrame,
    product: str,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Heatmap de vendas diárias (dia da semana x semana do ano)."""
    sub = df_daily[df_daily["coffee_name"] == product].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub["dow"] = sub["date"].dt.day_name()
    sub["week"] = sub["date"].dt.isocalendar().week.astype(int)
    pivot = sub.pivot_table(
        index="dow", columns="week", values="quantity", aggfunc="sum"
    )
    day_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday",
    ]
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])
    if ax is None:
        _, ax = plt.subplots(figsize=(16, 4))
    sns.heatmap(
        pivot, ax=ax, cmap="YlOrRd",
        linewidths=0.3, cbar_kws={"label": "Unidades"},
    )
    ax.set_title(
        f"Heatmap de Vendas — {product}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Semana do Ano")
    ax.set_ylabel("")
    return ax


def plot_forecast(
    forecast_df: pd.DataFrame,
    product: str,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plota a previsão diária com intervalo de confiança para um produto."""
    sub = (
        forecast_df[forecast_df["coffee_name"] == product]
        .sort_values("date")
    )
    if ax is None:
        _, ax = plt.subplots(figsize=FIGSIZE_DEFAULT)
    ax.plot(
        sub["date"], sub["yhat"],
        color="royalblue", linewidth=2, label="Previsão",
    )
    ax.fill_between(
        sub["date"], sub["yhat_lower"], sub["yhat_upper"],
        alpha=0.2, color="royalblue", label="IC 90%"
    )
    ax.set_title(
        f"Previsão de Demanda — {product}",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Data")
    ax.set_ylabel("Unidades Previstas")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    return ax


def plot_monthly_comparison(
    monthly_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Barras com previsão mensal por produto, com intervalos de confiança."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    colors = [PRODUCT_COLORS.get(p, _FALLBACK_COLOR) for p in monthly_df["coffee_name"]]
    ax.bar(
        monthly_df["coffee_name"],
        monthly_df["predicted_quantity"],
        color=colors,
        alpha=0.85,
    )
    ax.errorbar(
        monthly_df["coffee_name"],
        monthly_df["predicted_quantity"],
        yerr=[
            monthly_df["predicted_quantity"] - monthly_df["predicted_lower"],
            monthly_df["predicted_upper"] - monthly_df["predicted_quantity"],
        ],
        fmt="none", color="black", capsize=5, linewidth=1.5,
    )
    ax.set_title(
        "Previsão de Demanda Mensal por Produto",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Produto")
    ax.set_ylabel("Unidades Previstas (próximo mês)")
    ax.tick_params(axis="x", rotation=30)
    return ax
