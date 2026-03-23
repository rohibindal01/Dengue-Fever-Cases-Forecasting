"""
eda.py
------
Exploratory Data Analysis and Visualisation functions.
All plots are saved to reports/figures/.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# ── Global style ───────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
CITY_COLORS = {"sj": "#E07B54", "iq": "#4C8BB5"}
CITY_NAMES  = {"sj": "San Juan (Puerto Rico)", "iq": "Iquitos (Peru)"}
FIG_DIR     = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _savefig(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    logger.info(f"Saved: {path}")
    plt.close(fig)


# ── 1. Cases Over Time ─────────────────────────────────────────────────────────

def plot_cases_over_time(df: pd.DataFrame) -> None:
    """Line plot of weekly dengue cases for each city."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    for ax, (city, gdf) in zip(axes, df.groupby("city")):
        ax.plot(
            gdf["week_start_date"], gdf["total_cases"],
            color=CITY_COLORS[city], linewidth=1.2, alpha=0.85
        )
        ax.fill_between(
            gdf["week_start_date"], gdf["total_cases"],
            alpha=0.15, color=CITY_COLORS[city]
        )
        ax.set_title(f"Weekly Dengue Cases — {CITY_NAMES[city]}", fontweight="bold")
        ax.set_ylabel("Total Cases")
        ax.xaxis.set_major_locator(mticker.AutoLocator())

    plt.tight_layout()
    _savefig(fig, "01_cases_over_time.png")


# ── 2. Seasonal Decomposition ──────────────────────────────────────────────────

def plot_seasonal_pattern(df: pd.DataFrame) -> None:
    """Average cases by week-of-year — reveals seasonality."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax, (city, gdf) in zip(axes, df.groupby("city")):
        weekly_avg = gdf.groupby("weekofyear")["total_cases"].mean()
        ax.bar(
            weekly_avg.index, weekly_avg.values,
            color=CITY_COLORS[city], alpha=0.8, edgecolor="white", linewidth=0.5
        )
        ax.set_title(f"Avg Cases by Week — {CITY_NAMES[city]}", fontweight="bold")
        ax.set_xlabel("Week of Year")
        ax.set_ylabel("Average Cases")

    plt.suptitle("Seasonal Pattern in Dengue Cases", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _savefig(fig, "02_seasonal_pattern.png")


# ── 3. Missing Values Heatmap ─────────────────────────────────────────────────

def plot_missing_values(df: pd.DataFrame) -> None:
    """Heatmap showing proportion of missing values per column."""
    miss = df.isnull().mean().sort_values(ascending=False)
    miss = miss[miss > 0]

    if miss.empty:
        logger.info("No missing values to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, max(4, len(miss) * 0.35)))
    colors = ["#FF6B6B" if v > 0.2 else "#FFA07A" for v in miss.values]
    miss.plot.barh(ax=ax, color=colors)
    ax.set_title("Missing Value Rate per Column", fontweight="bold")
    ax.set_xlabel("Fraction Missing")
    ax.axvline(0.05, color="red", linestyle="--", alpha=0.6, label="5% threshold")
    ax.legend()
    plt.tight_layout()
    _savefig(fig, "03_missing_values.png")


# ── 4. Feature Correlation Heatmap ───────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 20) -> None:
    """Heatmap of top-N features correlated with target."""
    numeric_df = df.select_dtypes(include=[np.number])

    if "total_cases" not in numeric_df.columns:
        logger.warning("target 'total_cases' not found — skipping correlation plot")
        return

    top_cols = (
        numeric_df.corr()["total_cases"]
        .abs()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )
    corr_matrix = numeric_df[top_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, ax=ax,
        linewidths=0.4, annot_kws={"size": 7},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(f"Correlation Heatmap (Top {top_n} Features)", fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "04_correlation_heatmap.png")


# ── 5. Target Distribution ───────────────────────────────────────────────────

def plot_target_distribution(df: pd.DataFrame) -> None:
    """Histogram + KDE of total_cases (log-scaled) per city."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (city, gdf) in zip(axes, df.groupby("city")):
        data = np.log1p(gdf["total_cases"])
        sns.histplot(data, kde=True, ax=ax, color=CITY_COLORS[city], bins=30, edgecolor="white")
        ax.set_title(f"log(1 + Cases) — {CITY_NAMES[city]}", fontweight="bold")
        ax.set_xlabel("log1p(total_cases)")
        ax.set_ylabel("Frequency")

    plt.suptitle("Target Distribution (log-transformed)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "05_target_distribution.png")


# ── 6. Climate Feature Trends ─────────────────────────────────────────────────

def plot_climate_trends(df: pd.DataFrame) -> None:
    """Plot key climate drivers alongside case counts for visual correlation."""
    climate_features = [
        "reanalysis_avg_temp_k",
        "reanalysis_relative_humidity_percent",
        "station_precip_mm",
        "ndvi_ne",
    ]
    available = [c for c in climate_features if c in df.columns]
    if not available:
        logger.warning("No climate columns found for trend plot.")
        return

    for city, gdf in df.groupby("city"):
        n_plots = len(available) + 1
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 3 * n_plots), sharex=True)

        axes[0].plot(
            gdf["week_start_date"], gdf["total_cases"],
            color=CITY_COLORS[city], linewidth=1.2
        )
        axes[0].set_ylabel("Cases")
        axes[0].set_title(f"Climate Drivers vs Cases — {CITY_NAMES[city]}", fontweight="bold")

        labels = {
            "reanalysis_avg_temp_k": "Avg Temp (K)",
            "reanalysis_relative_humidity_percent": "Humidity (%)",
            "station_precip_mm": "Precipitation (mm)",
            "ndvi_ne": "NDVI (Vegetation)",
        }

        for ax, col in zip(axes[1:], available):
            ax.plot(
                gdf["week_start_date"], gdf[col],
                color="#6B6B9B", linewidth=1.0, alpha=0.85
            )
            ax.set_ylabel(labels.get(col, col))

        axes[-1].set_xlabel("Date")
        plt.tight_layout()
        _savefig(fig, f"06_climate_trends_{city}.png")


# ── 7. Lag Correlation ───────────────────────────────────────────────────────

def plot_lag_correlation(df: pd.DataFrame, max_lag: int = 16) -> None:
    """Autocorrelation of total_cases to justify lag feature selection."""
    from pandas.plotting import autocorrelation_plot

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (city, gdf) in zip(axes, df.groupby("city")):
        lags  = range(1, max_lag + 1)
        acorr = [gdf["total_cases"].autocorr(lag=l) for l in lags]
        ax.stem(lags, acorr, linefmt=f"C0-", markerfmt="C0o", basefmt="k-")
        ax.axhline(0.2,  color="red",   linestyle="--", alpha=0.5, label="±0.2 threshold")
        ax.axhline(-0.2, color="red",   linestyle="--", alpha=0.5)
        ax.set_title(f"Autocorrelation — {CITY_NAMES[city]}", fontweight="bold")
        ax.set_xlabel("Lag (weeks)")
        ax.set_ylabel("Autocorrelation")
        ax.legend()

    plt.tight_layout()
    _savefig(fig, "07_lag_autocorrelation.png")


# ── Master EDA runner ────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    """Execute the full EDA suite and save all figures."""
    logger.info("Starting EDA...")
    plot_cases_over_time(df)
    plot_seasonal_pattern(df)
    plot_missing_values(df)
    plot_correlation_heatmap(df)
    plot_target_distribution(df)
    plot_climate_trends(df)
    plot_lag_correlation(df)
    logger.info(f"EDA complete. Figures saved to: {FIG_DIR}")
