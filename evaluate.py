"""
evaluate.py
-----------
Model evaluation, comparison plots, and feature importance charts.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CITY_NAMES = {"sj": "San Juan (Puerto Rico)", "iq": "Iquitos (Peru)"}


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """
    Compute MAE, RMSE, and MAPE.
    MAE is the official DengAI competition metric.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() else np.nan

    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)}


# ─────────────────────────────────────────────
# Prediction vs Actual Plot
# ─────────────────────────────────────────────

def plot_predictions(
    y_true: pd.Series,
    predictions: dict[str, np.ndarray],
    city: str = "",
    filename: str = "predictions.png",
) -> None:
    """
    Line plot of actual vs predicted values for all models.
    """
    n_models = len(predictions)
    fig, axes = plt.subplots(n_models, 1, figsize=(14, 4 * n_models), sharex=True)
    if n_models == 1:
        axes = [axes]

    palette = sns.color_palette("tab10", n_models)
    x_idx   = np.arange(len(y_true))

    for ax, (name, preds), color in zip(axes, predictions.items(), palette):
        ax.plot(x_idx, y_true.values, label="Actual",    color="#2C3E50", linewidth=1.5, alpha=0.9)
        ax.plot(x_idx, preds,         label=f"{name}",   color=color,     linewidth=1.2, alpha=0.85,
                linestyle="--")
        mae = mean_absolute_error(y_true, preds)
        ax.set_title(
            f"{name} — MAE: {mae:.1f}"
            + (f" | {CITY_NAMES.get(city, city)}" if city else ""),
            fontweight="bold"
        )
        ax.set_ylabel("Cases")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Validation Weeks")
    plt.tight_layout()
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=150)
    logger.info(f"Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Model Comparison Bar Chart
# ─────────────────────────────────────────────

def plot_model_comparison(results_df: pd.DataFrame, city: str = "") -> None:
    """
    Grouped bar chart comparing MAE and RMSE across all models.

    Parameters
    ----------
    results_df : DataFrame with columns [Model, MAE, RMSE]
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    x     = np.arange(len(results_df))
    width = 0.35

    bars1 = ax.bar(x - width / 2, results_df["MAE"],  width, label="MAE",  color="#E07B54", alpha=0.85)
    bars2 = ax.bar(x + width / 2, results_df["RMSE"], width, label="RMSE", color="#4C8BB5", alpha=0.85)

    # Annotate bar values
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Error")
    title = "Model Comparison — MAE & RMSE"
    if city:
        title += f" ({CITY_NAMES.get(city, city)})"
    ax.set_title(title, fontweight="bold")
    ax.legend()

    plt.tight_layout()
    suffix = f"_{city}" if city else ""
    path = FIG_DIR / f"08_model_comparison{suffix}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    logger.info(f"Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Feature Importance
# ─────────────────────────────────────────────

def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 20,
    city: str = "",
) -> None:
    """
    Horizontal bar chart of top-N feature importances.
    Works with any model that has get_feature_importances().
    """
    if not hasattr(model, "get_feature_importances"):
        logger.warning("Model has no get_feature_importances() method.")
        return

    importances = model.get_feature_importances(feature_names).head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
    palette = sns.color_palette("YlOrRd_r", len(importances))
    importances[::-1].plot.barh(ax=ax, color=palette[::-1], edgecolor="white")

    ax.set_xlabel("Importance Score")
    title = f"Top {top_n} Feature Importances"
    if city:
        title += f" ({CITY_NAMES.get(city, city)})"
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()

    suffix = f"_{city}" if city else ""
    path = FIG_DIR / f"09_feature_importance{suffix}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    logger.info(f"Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Residual Analysis
# ─────────────────────────────────────────────

def plot_residuals(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "",
    city: str = "",
) -> None:
    """Scatter + histogram residual plot."""
    residuals = y_true.values - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter
    ax1.scatter(y_pred, residuals, alpha=0.4, color="#6B6B9B", s=20)
    ax1.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Predicted Cases")
    ax1.set_ylabel("Residuals")
    ax1.set_title(f"Residuals vs Fitted — {model_name}", fontweight="bold")

    # Histogram
    ax2.hist(residuals, bins=35, color="#6B6B9B", edgecolor="white", alpha=0.8)
    ax2.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution", fontweight="bold")

    plt.tight_layout()
    suffix = f"_{city}" if city else ""
    path = FIG_DIR / f"10_residuals{suffix}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    logger.info(f"Saved: {path}")
    plt.close(fig)


# ─────────────────────────────────────────────
# Evaluation Summary
# ─────────────────────────────────────────────

def evaluate_all_models(
    models: dict,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    city: str = "",
) -> pd.DataFrame:
    """
    Evaluate all models on the validation set and return a summary DataFrame.

    Parameters
    ----------
    models  : {name: fitted_model}
    X_val   : Validation features
    y_val   : Validation target
    city    : City code for plot titles

    Returns
    -------
    pd.DataFrame with columns [Model, MAE, RMSE, MAPE (%)]
    """
    rows        = []
    predictions = {}

    for name, model in models.items():
        preds  = model.predict(X_val)
        metrics = compute_metrics(y_val, preds)
        rows.append({"Model": name, **metrics})
        predictions[name] = preds
        logger.info(f"  {name}: {metrics}")

    results_df = pd.DataFrame(rows).sort_values("MAE")

    # Save plots
    plot_predictions(y_val, predictions, city=city,
                     filename=f"08_predictions_{city}.png" if city else "08_predictions.png")
    plot_model_comparison(results_df, city=city)

    return results_df
