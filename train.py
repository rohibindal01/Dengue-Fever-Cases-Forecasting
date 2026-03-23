"""
train.py
--------
Training pipeline:
  1. Train all models via cross-validation
  2. Hyperparameter tuning with Optuna (or GridSearch fallback)
  3. Save the best model to disk
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import make_scorer, mean_absolute_error

from src.models import XGBoostForecaster, LightGBMForecaster, RandomForestForecaster

logger = logging.getLogger(__name__)

MAE_SCORER = make_scorer(mean_absolute_error, greater_is_better=False)


# ─────────────────────────────────────────────
# Cross-Validation
# ─────────────────────────────────────────────

def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> dict:
    """
    Time-series-aware cross-validation (no shuffle, forward chaining).

    Returns
    -------
    dict with mean_mae, std_mae, all_scores
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = cross_val_score(model, X, y, cv=tscv, scoring=MAE_SCORER, n_jobs=-1)
    mae_scores = -scores  # scorer returns negative MAE

    return {
        "mean_mae": float(np.mean(mae_scores)),
        "std_mae":  float(np.std(mae_scores)),
        "all_scores": mae_scores.tolist(),
    }


# ─────────────────────────────────────────────
# Hyperparameter Tuning — Optuna
# ─────────────────────────────────────────────

def tune_with_optuna(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 50,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """
    Tune XGBoost hyperparameters with Optuna (TPE sampler).

    Returns
    -------
    dict with best_params and best_mae
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        raise ImportError("optuna is required. Run: pip install optuna")

    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial):
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 600),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":       trial.suggest_int("max_depth", 3, 10),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state":    seed,
        }
        model = XGBoostForecaster(**params)
        scores = []
        for train_idx, val_idx in tscv.split(X):
            X_tr, X_vl = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_vl = y.iloc[train_idx], y.iloc[val_idx]
            model.fit(X_tr, y_tr)
            preds = model.predict(X_vl)
            scores.append(mean_absolute_error(y_vl, preds))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    best_mae    = study.best_value
    logger.info(f"Optuna best MAE: {best_mae:.2f} | params: {best_params}")
    return {"best_params": best_params, "best_mae": best_mae}


def tune_with_grid(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> dict:
    """GridSearchCV fallback for hyperparameter tuning."""
    from sklearn.model_selection import GridSearchCV

    param_grid = {
        "n_estimators":  [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth":     [4, 6, 8],
    }
    base_model = XGBoostForecaster()
    tscv = TimeSeriesSplit(n_splits=n_splits)

    gs = GridSearchCV(
        base_model, param_grid,
        cv=tscv, scoring=MAE_SCORER,
        n_jobs=-1, verbose=1,
    )
    gs.fit(X, y)

    best_params = gs.best_params_
    best_mae    = -gs.best_score_
    logger.info(f"Grid best MAE: {best_mae:.2f} | params: {best_params}")
    return {"best_params": best_params, "best_mae": best_mae}


# ─────────────────────────────────────────────
# Save & Load Model
# ─────────────────────────────────────────────

def save_model(model, path: str) -> None:
    """Serialise a fitted model to disk with pickle."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved → {path}")


def load_model(path: str):
    """Load a previously saved model from disk."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Model loaded ← {path}")
    return model


# ─────────────────────────────────────────────
# Main Training Orchestrator
# ─────────────────────────────────────────────

def train_all_models(
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> dict[str, dict]:
    """
    Train every model and cross-validate. Returns a results dict.

    Parameters
    ----------
    models   : {name: model_instance}
    X_train  : Training features
    y_train  : Training target
    config   : Project config

    Returns
    -------
    results  : {model_name: {mean_mae, std_mae, model}}
    """
    n_splits = config["tuning"]["cv_splits"]
    results  = {}

    for name, model in models.items():
        logger.info(f"Training {name}...")
        cv_result = cross_validate_model(model, X_train, y_train, n_splits=n_splits)
        model.fit(X_train, y_train)  # refit on full train set

        results[name] = {
            "model":    model,
            "mean_mae": cv_result["mean_mae"],
            "std_mae":  cv_result["std_mae"],
        }
        logger.info(
            f"  {name}: CV MAE = {cv_result['mean_mae']:.2f} "
            f"± {cv_result['std_mae']:.2f}"
        )

    return results


def tune_best_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> XGBoostForecaster:
    """
    Tune the best model (XGBoost) and return a refitted instance.
    Uses Optuna by default, GridSearch as fallback.
    """
    method   = config["tuning"]["method"]
    n_trials = config["tuning"]["n_trials"]
    n_splits = config["tuning"]["cv_splits"]
    seed     = config["project"]["seed"]

    logger.info(f"Hyperparameter tuning with: {method}")

    if method == "optuna":
        result = tune_with_optuna(X_train, y_train, n_trials=n_trials,
                                  n_splits=n_splits, seed=seed)
    else:
        result = tune_with_grid(X_train, y_train, n_splits=n_splits)

    best_params = result["best_params"]
    best_model  = XGBoostForecaster(**best_params)
    best_model.fit(X_train, y_train)

    logger.info(f"Tuned model re-fitted. Best MAE: {result['best_mae']:.2f}")
    return best_model
