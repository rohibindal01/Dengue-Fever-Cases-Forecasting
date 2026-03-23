"""
data_loader.py
--------------
Handles loading, merging, cleaning, and splitting the DengAI dataset.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_raw_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and merge raw feature + label CSVs into a single DataFrame per city.

    Returns
    -------
    train_df : pd.DataFrame  — merged train features + labels
    test_df  : pd.DataFrame  — test features (no labels)
    """
    raw_dir = Path(config["data"]["raw_dir"])

    features_train = pd.read_csv(raw_dir / config["data"]["train_features"])
    labels_train   = pd.read_csv(raw_dir / config["data"]["train_labels"])
    features_test  = pd.read_csv(raw_dir / config["data"]["test_features"])

    # Merge on city + year + weekofyear
    merge_keys = ["city", "year", "weekofyear"]
    train_df = features_train.merge(labels_train, on=merge_keys)

    logger.info(f"Train shape: {train_df.shape}")
    logger.info(f"Test  shape: {features_test.shape}")
    return train_df, features_test


def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Clean raw data:
      - Parse week_start_date as datetime
      - Forward-fill missing values (within city group)
      - Median-fill any remaining NaNs

    Parameters
    ----------
    df     : Raw merged DataFrame
    config : Project config dict

    Returns
    -------
    Cleaned DataFrame
    """
    df = df.copy()

    # Parse date column
    if "week_start_date" in df.columns:
        df["week_start_date"] = pd.to_datetime(df["week_start_date"])
        df = df.sort_values(["city", "week_start_date"]).reset_index(drop=True)

    # Forward-fill within each city (temporal order preserved)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = (
        df.groupby("city")[numeric_cols]
        .transform(lambda g: g.ffill())
    )

    # Fallback: median imputation for any remaining NaN
    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"Median-imputed column: {col}")

    n_missing = df.isna().sum().sum()
    logger.info(f"Missing values after cleaning: {n_missing}")
    return df


def split_by_city(df: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """
    Split the combined DataFrame into per-city DataFrames.

    Returns
    -------
    dict mapping city code → DataFrame, e.g. {"sj": ..., "iq": ...}
    """
    city_dfs = {}
    for city in config["data"]["cities"]:
        city_dfs[city] = df[df["city"] == city].reset_index(drop=True)
        logger.info(f"City '{city}': {len(city_dfs[city])} rows")
    return city_dfs


def temporal_train_val_split(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    target_col: str = "total_cases",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Chronological train/validation split — no shuffling for time series.

    Returns
    -------
    X_train, X_val, y_train, y_val
    """
    split_idx = int(len(df) * (1 - val_fraction))
    train = df.iloc[:split_idx]
    val   = df.iloc[split_idx:]

    feature_cols = [c for c in df.columns if c != target_col and c != "week_start_date"]

    X_train = train[feature_cols]
    X_val   = val[feature_cols]
    y_train = train[target_col]
    y_val   = val[target_col]

    logger.info(f"Train: {len(X_train)} rows | Val: {len(X_val)} rows")
    return X_train, X_val, y_train, y_val


def get_feature_cols(df: pd.DataFrame, config: dict) -> list[str]:
    """Return the list of feature column names (excludes target + metadata)."""
    exclude = {config["features"]["target"], "week_start_date", "city"}
    return [c for c in df.columns if c not in exclude]
