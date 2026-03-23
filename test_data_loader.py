"""
tests/test_data_loader.py
--------------------------
Unit tests for data loading and cleaning functions.
Uses synthetic mini-DataFrames — no Kaggle download needed.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import clean_data, split_by_city, temporal_train_val_split, get_feature_cols

# ── Fixtures ──────────────────────────────────────────────────────────────────

MOCK_CONFIG = {
    "data": {
        "raw_dir": "data/raw",
        "train_features": "dengue_features_train.csv",
        "train_labels": "dengue_labels_train.csv",
        "test_features": "dengue_features_test.csv",
        "cities": ["sj", "iq"],
        "validation_split": 0.2,
    },
    "features": {
        "target": "total_cases",
        "lag_weeks": [1, 2],
        "rolling_windows": [4],
        "cyclical_cols": ["weekofyear"],
        "drop_cols": ["week_start_date"],
    },
}


def make_mock_df(n_per_city: int = 50) -> pd.DataFrame:
    """Create a minimal DataFrame mimicking the DengAI structure."""
    rows = []
    for city in ["sj", "iq"]:
        for week in range(n_per_city):
            rows.append({
                "city": city,
                "year": 2000 + week // 52,
                "weekofyear": (week % 52) + 1,
                "week_start_date": pd.Timestamp("2000-01-01") + pd.Timedelta(weeks=week),
                "station_avg_temp_c": 25 + np.random.randn(),
                "station_precip_mm": max(0, 10 + np.random.randn() * 5),
                "reanalysis_avg_temp_k": 298 + np.random.randn(),
                "reanalysis_relative_humidity_percent": 70 + np.random.randn() * 5,
                "ndvi_ne": 0.3 + np.random.randn() * 0.05,
                "total_cases": max(0, int(20 + np.random.randn() * 10)),
            })
    return pd.DataFrame(rows)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestCleanData:
    def test_no_nans_after_clean(self):
        df = make_mock_df()
        # Introduce some NaNs
        df.loc[5, "station_avg_temp_c"]  = np.nan
        df.loc[10, "station_precip_mm"]  = np.nan
        cleaned = clean_data(df, MOCK_CONFIG)
        assert cleaned.select_dtypes(include=[np.number]).isna().sum().sum() == 0

    def test_sort_order_preserved(self):
        df = make_mock_df()
        cleaned = clean_data(df, MOCK_CONFIG)
        for city, gdf in cleaned.groupby("city"):
            dates = gdf["week_start_date"].values
            assert all(dates[i] <= dates[i + 1] for i in range(len(dates) - 1)), \
                f"Dates not sorted for city {city}"

    def test_shape_preserved(self):
        df = make_mock_df(n_per_city=40)
        cleaned = clean_data(df, MOCK_CONFIG)
        assert len(cleaned) == len(df)


class TestSplitByCity:
    def test_correct_cities(self):
        df = make_mock_df()
        splits = split_by_city(df, MOCK_CONFIG)
        assert set(splits.keys()) == {"sj", "iq"}

    def test_no_data_leakage(self):
        df = make_mock_df()
        splits = split_by_city(df, MOCK_CONFIG)
        for city, gdf in splits.items():
            assert (gdf["city"] == city).all()


class TestTemporalSplit:
    def test_no_shuffle(self):
        df = make_mock_df(n_per_city=60)
        sj = df[df["city"] == "sj"].reset_index(drop=True)
        feature_cols = ["station_avg_temp_c", "station_precip_mm"]
        sj_feat = sj[feature_cols + ["total_cases"]]
        X_tr, X_vl, y_tr, y_vl = temporal_train_val_split(
            sj_feat, val_fraction=0.2, target_col="total_cases"
        )
        assert len(X_tr) + len(X_vl) == len(sj_feat)
        assert len(X_tr) > len(X_vl)

    def test_target_not_in_features(self):
        df = make_mock_df(n_per_city=60)
        sj = df[df["city"] == "sj"].reset_index(drop=True)
        feature_cols = ["station_avg_temp_c", "station_precip_mm", "total_cases"]
        sj_feat = sj[feature_cols]
        X_tr, X_vl, y_tr, y_vl = temporal_train_val_split(sj_feat)
        assert "total_cases" not in X_tr.columns
        assert "total_cases" not in X_vl.columns
