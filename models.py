"""
models.py
---------
Model definitions and wrappers for the dengue forecasting project.
Includes:
  - RandomForestForecaster
  - XGBoostForecaster
  - LightGBMForecaster
  - SARIMAForecaster
  - ModelRegistry  (central dict of all models)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Sklearn-compatible wrappers
# ─────────────────────────────────────────────

class RandomForestForecaster(BaseEstimator, RegressorMixin):
    """Thin sklearn wrapper for RandomForest with clip-to-zero post-processing."""

    def __init__(self, n_estimators=200, max_depth=10,
                 min_samples_leaf=4, random_state=42):
        self.n_estimators    = n_estimators
        self.max_depth       = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state    = random_state
        self._model          = None

    def fit(self, X, y):
        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(np.round(preds), 0, None)

    def get_feature_importances(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


class XGBoostForecaster(BaseEstimator, RegressorMixin):
    """XGBoost wrapper with optional early stopping."""

    def __init__(self, n_estimators=300, learning_rate=0.05,
                 max_depth=6, subsample=0.8,
                 colsample_bytree=0.8, random_state=42):
        self.n_estimators    = n_estimators
        self.learning_rate   = learning_rate
        self.max_depth       = max_depth
        self.subsample       = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state    = random_state
        self._model          = None

    def fit(self, X, y, eval_set=None):
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("xgboost is required. Run: pip install xgboost")

        self._model = XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            verbosity=0,
            n_jobs=-1,
        )
        fit_kwargs = {}
        if eval_set:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["verbose"]  = False
        self._model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(np.round(preds), 0, None)

    def get_feature_importances(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


class LightGBMForecaster(BaseEstimator, RegressorMixin):
    """LightGBM wrapper."""

    def __init__(self, n_estimators=300, learning_rate=0.05,
                 num_leaves=31, min_child_samples=20, random_state=42):
        self.n_estimators     = n_estimators
        self.learning_rate    = learning_rate
        self.num_leaves       = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state     = random_state
        self._model           = None

    def fit(self, X, y):
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            raise ImportError("lightgbm is required. Run: pip install lightgbm")

        self._model = LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=-1,
        )
        self._model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        preds = self._model.predict(X)
        return np.clip(np.round(preds), 0, None)

    def get_feature_importances(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


class SARIMAForecaster:
    """
    SARIMA wrapper using pmdarima's auto_arima for baseline comparison.
    Note: SARIMA is trained on the raw target series only (no exogenous features).
    """

    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 52)):
        self.order         = order
        self.seasonal_order = seasonal_order
        self._model        = None

    def fit(self, y: pd.Series):
        try:
            import pmdarima as pm
        except ImportError:
            raise ImportError("pmdarima is required. Run: pip install pmdarima")

        logger.info("Fitting SARIMA — this may take a while...")
        self._model = pm.auto_arima(
            y,
            start_p=1, start_q=1,
            max_p=3,   max_q=3,
            d=None,    D=1,
            m=52,
            seasonal=True,
            stepwise=True,
            error_action="ignore",
            suppress_warnings=True,
        )
        logger.info(f"SARIMA best order: {self._model.order} x {self._model.seasonal_order}")
        return self

    def predict(self, n_periods: int) -> np.ndarray:
        preds = self._model.predict(n_periods=n_periods)
        return np.clip(np.round(preds), 0, None)


# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

def get_model_registry(config: dict) -> dict:
    """
    Return a dict of all ML models (name → instantiated model).
    SARIMA is excluded here — it's handled separately in train.py.
    """
    cfg_rf  = config["models"]["random_forest"]
    cfg_xgb = config["models"]["xgboost"]
    cfg_lgb = config["models"]["lightgbm"]

    return {
        "RandomForest": RandomForestForecaster(
            n_estimators=cfg_rf["n_estimators"],
            max_depth=cfg_rf["max_depth"],
            min_samples_leaf=cfg_rf["min_samples_leaf"],
            random_state=cfg_rf["random_state"],
        ),
        "XGBoost": XGBoostForecaster(
            n_estimators=cfg_xgb["n_estimators"],
            learning_rate=cfg_xgb["learning_rate"],
            max_depth=cfg_xgb["max_depth"],
            subsample=cfg_xgb["subsample"],
            colsample_bytree=cfg_xgb["colsample_bytree"],
            random_state=cfg_xgb["random_state"],
        ),
        "LightGBM": LightGBMForecaster(
            n_estimators=cfg_lgb["n_estimators"],
            learning_rate=cfg_lgb["learning_rate"],
            num_leaves=cfg_lgb["num_leaves"],
            min_child_samples=cfg_lgb["min_child_samples"],
            random_state=cfg_lgb["random_state"],
        ),
    }
