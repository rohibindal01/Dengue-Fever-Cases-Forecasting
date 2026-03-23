"""
tests/test_features.py
-----------------------
Unit tests for feature engineering functions.
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    add_lag_features,
    add_rolling_features,
    add_cyclical_features,
    add_interaction_features,
    add_ewma_features,
    encode_city,
)


# ── Fixture ───────────────────────────────────────────────────────────────────

def make_df(n: int = 30) -> pd.DataFrame:
    """Minimal DataFrame for feature testing."""
    rng = np.random.default_rng(42)
    rows = []
    for city in ["sj", "iq"]:
        for i in range(n):
            rows.append({
                "city": city,
                "weekofyear": (i % 52) + 1,
                "total_cases": int(rng.integers(5, 50)),
                "station_avg_temp_c": 25.0 + rng.standard_normal(),
                "station_precip_mm": max(0, rng.standard_normal() * 5 + 10),
                "reanalysis_avg_temp_k": 298.0 + rng.standard_normal(),
                "reanalysis_relative_humidity_percent": 70 + rng.standard_normal() * 3,
                "reanalysis_tdtr_k": rng.uniform(2, 6),
                "ndvi_ne": rng.uniform(0.1, 0.5),
                "reanalysis_precip_amt_kg_per_m2": max(0, rng.standard_normal() * 20 + 50),
                "ndvi_sw": rng.uniform(0.1, 0.5),
            })
    return pd.DataFrame(rows)


# ── Lag Features ──────────────────────────────────────────────────────────────

class TestLagFeatures:
    def test_columns_created(self):
        df  = make_df()
        out = add_lag_features(df, ["total_cases"], [1, 2, 4])
        assert "total_cases_lag1" in out.columns
        assert "total_cases_lag2" in out.columns
        assert "total_cases_lag4" in out.columns

    def test_lag1_shifted_correctly(self):
        df  = make_df(n=20)
        out = add_lag_features(df, ["total_cases"], [1])
        sj  = out[out["city"] == "sj"].reset_index(drop=True)
        # Row 0 lag1 should be NaN (nothing before)
        assert pd.isna(sj.loc[0, "total_cases_lag1"])
        # Row 1 lag1 should equal row 0 total_cases
        assert sj.loc[1, "total_cases_lag1"] == sj.loc[0, "total_cases"]

    def test_no_cross_city_leakage(self):
        df  = make_df(n=20)
        out = add_lag_features(df, ["total_cases"], [1])
        # First row of iq should have NaN lag (not borrowed from sj's last row)
        iq  = out[out["city"] == "iq"].reset_index(drop=True)
        assert pd.isna(iq.loc[0, "total_cases_lag1"])


# ── Rolling Features ──────────────────────────────────────────────────────────

class TestRollingFeatures:
    def test_columns_created(self):
        df  = make_df()
        out = add_rolling_features(df, ["station_avg_temp_c"], [4])
        assert "station_avg_temp_c_roll_mean4" in out.columns
        assert "station_avg_temp_c_roll_std4"  in out.columns

    def test_values_are_finite(self):
        df  = make_df()
        out = add_rolling_features(df, ["station_avg_temp_c"], [4, 8])
        roll_cols = [c for c in out.columns if "roll_mean" in c or "roll_std" in c]
        assert out[roll_cols].isna().sum().sum() == 0


# ── Cyclical Encoding ─────────────────────────────────────────────────────────

class TestCyclicalFeatures:
    def test_sin_cos_range(self):
        df  = make_df()
        out = add_cyclical_features(df, "weekofyear", max_val=52)
        assert out["weekofyear_sin"].between(-1, 1).all()
        assert out["weekofyear_cos"].between(-1, 1).all()

    def test_week1_and_week52_close(self):
        """Weeks 1 and 52 should have nearly identical sin/cos values."""
        df1 = pd.DataFrame({"city": ["sj"], "weekofyear": [1]})
        df2 = pd.DataFrame({"city": ["sj"], "weekofyear": [52]})
        out1 = add_cyclical_features(df1, "weekofyear", max_val=52)
        out2 = add_cyclical_features(df2, "weekofyear", max_val=52)
        # sin(2π*1/52) ≈ sin(2π*52/52)=0 but cos should be similar
        assert abs(out1["weekofyear_cos"].iloc[0] - out2["weekofyear_cos"].iloc[0]) < 0.1


# ── Interaction Features ──────────────────────────────────────────────────────

class TestInteractionFeatures:
    def test_temp_x_humidity_created(self):
        df  = make_df()
        out = add_interaction_features(df)
        assert "temp_x_humidity" in out.columns

    def test_no_nans_in_interactions(self):
        df  = make_df()
        out = add_interaction_features(df)
        interaction_cols = [c for c in ["temp_x_humidity", "precip_x_temp"] if c in out.columns]
        assert out[interaction_cols].isna().sum().sum() == 0


# ── City Encoding ─────────────────────────────────────────────────────────────

class TestCityEncoding:
    def test_binary_encoding(self):
        df  = make_df()
        out = encode_city(df)
        assert set(out["city_enc"].unique()).issubset({0, 1})
        assert (out[out["city"] == "iq"]["city_enc"] == 1).all()
        assert (out[out["city"] == "sj"]["city_enc"] == 0).all()
