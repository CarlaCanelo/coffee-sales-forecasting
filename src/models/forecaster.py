"""Treinamento e previsão de demanda por produto de café."""

import pandas as pd
import numpy as np
from typing import Any

_ADDITIVE_PRODUCTS = {"Espresso", "Cortado", "Hot Chocolate", "Cocoa"}


class MovingAverageBaseline:
    """
    Baseline de média móvel por produto.

    Estratégia: prevê cada dia do teste como a média dos últimos `window`
    dias do conjunto de treino. Valor constante por produto — sem
    tendência nem sazonalidade.

    Referência mínima: um modelo preditivo só justifica sua complexidade
    se superar este baseline em WAPE nos produtos Classe A.
    """

    def __init__(self, window: int = 7):
        self.window = window
        self.last_mean_: dict[str, float] = {}

    def fit(self, df_daily: pd.DataFrame, target_col: str = "quantity") -> "MovingAverageBaseline":
        """Calcula a média dos últimos `window` dias por produto."""
        for product, group in df_daily.groupby("coffee_name"):
            series = group.sort_values("date")[target_col]
            self.last_mean_[product] = float(series.tail(self.window).mean())
        return self

    def predict(self, df_test: pd.DataFrame, target_col: str = "quantity") -> pd.DataFrame:
        """
        Prevê cada dia do teste com o valor constante calculado no treino.

        Returns
        -------
        DataFrame com colunas: date, coffee_name, actual, predicted
        """
        result = df_test[["date", "coffee_name", target_col]].copy()
        result["predicted"] = result["coffee_name"].map(self.last_mean_).clip(lower=0)
        return result.rename(columns={target_col: "actual"})


class ProphetForecaster:
    """
    Wrapper para treinamento e previsão por produto usando Facebook Prophet.

    Treina um modelo Prophet independente para cada produto (SKU).
    O modo de sazonalidade é escolhido automaticamente por produto:
    - 'multiplicative': produtos de alto volume (Classe A).
    - 'additive': produtos de baixo volume (Classe B/C) — evita amplificar
      ruído quando a tendência está próxima de zero.
    """

    def __init__(
        self,
        seasonality_mode: str = "multiplicative",
        yearly_seasonality: bool = False,
        additive_products: set[str] | None = None,
    ):
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.additive_products = (
            additive_products if additive_products is not None else _ADDITIVE_PRODUCTS
        )
        self.models_: dict[str, Any] = {}
        self.seasonality_modes_used_: dict[str, str] = {}

    def _seasonality_mode_for(self, product: str) -> str:
        return "additive" if product in self.additive_products else self.seasonality_mode

    def fit(self, df_daily: pd.DataFrame, target_col: str = "quantity") -> "ProphetForecaster":
        """Treina um modelo Prophet para cada produto."""
        try:
            from prophet import Prophet
        except ImportError as e:
            raise ImportError("Instale prophet: pip install prophet") from e

        for product in df_daily["coffee_name"].unique():
            mode = self._seasonality_mode_for(product)
            self.seasonality_modes_used_[product] = mode
            series = (
                df_daily[df_daily["coffee_name"] == product][["date", target_col]]
                .rename(columns={"date": "ds", target_col: "y"})
                .sort_values("ds")
                .reset_index(drop=True)
            )
            model = Prophet(
                seasonality_mode=mode,
                yearly_seasonality=self.yearly_seasonality,
                weekly_seasonality=True,
                daily_seasonality=False,
                interval_width=0.90,
            )
            model.fit(series)
            self.models_[product] = model
        return self

    def predict(self, horizon_days: int = 30) -> pd.DataFrame:
        """
        Gera previsões para os próximos `horizon_days` dias para cada produto.

        Returns
        -------
        DataFrame com colunas: date, coffee_name, yhat, yhat_lower, yhat_upper
        """
        all_forecasts = []
        for product, model in self.models_.items():
            future = model.make_future_dataframe(periods=horizon_days, freq="D")
            forecast = model.predict(future)
            forecast = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon_days)
            forecast["yhat"] = forecast["yhat"].clip(lower=0)
            forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
            forecast["coffee_name"] = product
            forecast = forecast.rename(columns={"ds": "date"})
            all_forecasts.append(forecast)
        return pd.concat(all_forecasts, ignore_index=True)

    def get_monthly_forecast(
        self,
        horizon_days: int = 30,
        safety_floor_pct: float = 0.20,
    ) -> pd.DataFrame:
        """
        Agrega a previsão diária em totais mensais por produto.

        Para produtos de baixo volume, o IC lower bound do Prophet colapsa
        para zero após o clip (a distribuição de incerteza cruza o zero
        quando a média diária é próxima de zero). Isso é matematicamente
        correto mas operacionalmente inútil — "repor 0 unidades" não é
        uma recomendação acionável.

        O parâmetro `safety_floor_pct` garante que o mínimo recomendado
        nunca caia abaixo de X% da previsão central, funcionando como
        estoque de segurança baseado em dados:

            min_stock = max(predicted_lower, safety_floor_pct * predicted_quantity)

        Valor padrão (20%) escolhido para ser conservador sem distorcer
        os intervalos dos produtos Classe A, onde o IC já é significativo.

        A solução definitiva seria usar `growth='logistic'` no Prophet com
        `floor=0` e `cap` calibrado por produto — indicada como evolução
        futura.

        Parameters
        ----------
        safety_floor_pct : fração da previsão central usada como mínimo.
                           0.20 = mínimo nunca abaixo de 20% do valor central.
        """
        daily = self.predict(horizon_days=horizon_days)
        monthly = (
            daily.groupby("coffee_name")
            .agg(
                predicted_quantity=("yhat", "sum"),
                predicted_lower=("yhat_lower", "sum"),
                predicted_upper=("yhat_upper", "sum"),
            )
            .reset_index()
            .sort_values("predicted_quantity", ascending=False)
        )
        # Aplica piso de segurança: evita lower=0 em produtos de baixo volume
        floor = safety_floor_pct * monthly["predicted_quantity"]
        monthly["predicted_lower"] = monthly[["predicted_lower"]].join(floor.rename("floor")).max(axis=1)
        return monthly

    def get_seasonality_modes(self) -> pd.DataFrame:
        """Retorna o modo de sazonalidade usado por produto (auditoria)."""
        return pd.DataFrame(
            list(self.seasonality_modes_used_.items()),
            columns=["coffee_name", "seasonality_mode"],
        )


class XGBoostForecaster:
    """
    Modelo XGBoost com features de calendário e lags para previsão de demanda.
    Treinado no nível diário com encoding de produto (one-hot).
    """

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05, max_depth: int = 5):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.model_ = None
        self.feature_cols_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        """Treina o modelo XGBoost."""
        try:
            from xgboost import XGBRegressor
        except ImportError as e:
            raise ImportError("Instale xgboost: pip install xgboost") from e

        self.feature_cols_ = list(X.columns)
        self.model_ = XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Gera previsões. Retorna valores não-negativos."""
        return np.clip(self.model_.predict(X[self.feature_cols_]), 0, None)

    def get_feature_importance(self) -> pd.DataFrame:
        """Retorna importância das features ordenada de forma decrescente."""
        return (
            pd.DataFrame({
                "feature": self.feature_cols_,
                "importance": self.model_.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
