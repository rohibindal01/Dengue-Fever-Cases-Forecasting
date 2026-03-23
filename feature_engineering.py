"""
feature_engineering.py
-----------------------
Builds rich time series features from the cleaned DengAI dataset:
  - Lag features
  - Rolling statistics (mean, std)
  - Cyclical encoding of week-of-year
  - Temperature / humidity interaction terms
  - Exponentially weighted moving averages (EWMA)
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lag Features
# ─────────────────────────────────────────────

def add_lag_features(
    df: pd.DataFrame,
    lag_cols: list[str],
    lag_weeks: list[int],
) -> pd.DataFrame:
    """
    Add lag features for specified columns and lag intervals.

    E.g. lag_col='total_cases', lag=4  →  new col 'total_cases_lag4'
    IMPORTANT: lags are computed within city group to avoid data leakage.
    """
    df = df.copy()
    for col in lag_cols:
        for lag in lag_weeks:
            new_col = f"{col}_lag{lag}"
            df[new_col] = df.groupby("city")[col].shift(lag)
            logger.debug(f"Created lag feature: {new_col}")
    return df


# ─────────────────────────────────────────────
# Rolling Statistics
# ─────────────────────────────────────────────

def add_rolling_features(
    df: pd.DataFrame,
    roll_cols: list[str],
    windows: list[int],
) -> pd.DataFrame:
    """
    Add rolling mean and standard deviation features.

    min_periods=1 ensures we don't introduce extra NaNs at the start.
    """
    df = df.copy()
    for col in roll_cols:
        for w in windows:
            df[f"{col}_roll_mean{w}"] = (
                df.groupby("city")[col]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )
            df[f"{col}_roll_std{w}"] = (
                df.groupby("city")[col]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0))
            )
            logger.debug(f"Created rolling features for '{col}' window={w}")
    return df


# ─────────────────────────────────────────────
# Cyclical Encoding
# ─────────────────────────────────────────────

def add_cyclical_features(
    df: pd.DataFrame,
    col: str,
    max_val: int,
) -> pd.DataFrame:
    """
    Encode a cyclical integer variable (e.g. weekofyear) as sin/cos pair
    so models understand the circular nature of time.

    weekofyear 1 and 52 should be "close" — raw integers hide this.
    """
    df = df.copy()
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    logger.debug(f"Cyclical encoding: {col}_sin, {col}_cos")
    return df


# ─────────────────────────────────────────────
# Interaction Features
# ─────────────────────────────────────────────

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Domain-informed interaction features for dengue fever:
      - High temperature AND high humidity → ideal mosquito breeding conditions
      - Temperature range (max - min) as proxy for weather volatility
    """
    df = df.copy()

    temp_col  = "reanalysis_avg_temp_k"
    tdtr_col  = "reanalysis_tdtr_k"       # diurnal temperature range
    humid_col = "reanalysis_relative_humidity_percent"
    precip_col = "station_precip_mm"

    if temp_col in df.columns and humid_col in df.columns:
        df["temp_x_humidity"] = df[temp_col] * df[humid_col]

    if tdtr_col in df.columns:
        df["temp_range"] = df[tdtr_col]   # already a range metric

    if precip_col in df.columns and temp_col in df.columns:
        df["precip_x_temp"] = df[precip_col] * df[temp_col]

    logger.debug("Interaction features added: temp_x_humidity, precip_x_temp")
    return df


# ─────────────────────────────────────────────
# EWMA Features
# ─────────────────────────────────────────────

def add_ewma_features(
    df: pd.DataFrame,
    cols: list[str],
    spans: list[int] = [4, 8],
) -> pd.DataFrame:
    """
    Exponentially weighted moving average — downweights older observations
    more gracefully than a simple rolling mean for epidemiological data.
    """
    df = df.copy()
    for col in cols:
        for span in spans:
            df[f"{col}_ewma{span}"] = (
                df.groupby("city")[col]
                .transform(lambda x: x.shift(1).ewm(span=span, min_periods=1).mean())
            )
    logger.debug(f"EWMA features added for: {cols}")
    return df


# ─────────────────────────────────────────────
# City Label Encoding
# ─────────────────────────────────────────────

def encode_city(df: pd.DataFrame) -> pd.DataFrame:
    """Encode city as a binary integer (sj=0, iq=1)."""
    df = df.copy()
    df["city_enc"] = (df["city"] == "iq").astype(int)
    return df


# ─────────────────────────────────────────────
# Master Pipeline
# ─────────────────────────────────────────────

def build_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Run the full feature engineering pipeline in order.

    Parameters
    ----------
    df     : Cleaned DataFrame (all cities combined)
    config : Project config dict

    Returns
    -------
    Feature-enriched DataFrame
    """
    target     = config["features"]["target"]
    lag_weeks  = config["features"]["lag_weeks"]
    windows    = config["features"]["rolling_windows"]
    drop_cols  = config["features"]["drop_cols"]

    # Climate columns to create lags & rolling stats on
    climate_cols = [
        "station_avg_temp_c",
        "station_precip_mm",
        "reanalysis_avg_temp_k",
        "reanalysis_relative_humidity_percent",
        "reanalysis_precip_amt_kg_per_m2",
        "ndvi_ne",
        "ndvi_sw",
    ]
    # Only use columns that actually exist in the dataset
    climate_cols = [c for c in climate_cols if c in df.columns]

    # Lag on target and key climate drivers
    lag_source_cols = [target] + climate_cols[:3] if target in df.columns else climate_cols[:3]

    df = add_lag_features(df, lag_cols=lag_source_cols, lag_weeks=lag_weeks)
    df = add_rolling_features(df, roll_cols=climate_cols, windows=windows)
    df = add_ewma_features(df, cols=climate_cols[:3])
    df = add_interaction_features(df)
    df = encode_city(df)

    for col in config["features"]["cyclical_cols"]:
        if col in df.columns:
            max_val = 52 if col == "weekofyear" else 12
            df = add_cyclical_features(df, col=col, max_val=max_val)

    # Drop high-cardinality / leaky metadata
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Drop rows with NaN introduced by lag (first N rows per city)
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        f"Feature engineering complete. Rows: {initial_len} → {len(df)} "
        f"(dropped {initial_len - len(df)} NaN-lag rows)"
    )
    logger.info(f"Total features: {df.shape[1]}")
    return df
