"""
main.py
-------
Entry point — orchestrates the full dengue forecasting pipeline:
  1. Load & clean data
  2. EDA
  3. Feature engineering
  4. Train & compare models (with CV)
  5. Hyperparameter tuning
  6. Final evaluation + plots
  7. Save best model
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log"),
    ],
)
logger = logging.getLogger("main")


def main(config_path: str = "config.yaml") -> None:
    # ── 0. Load Config ────────────────────────────────────────────────────────
    from src.data_loader import load_config
    config = load_config(config_path)
    logger.info(f"Project: {config['project']['name']}")
    Path(config["output"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["output"]["figures_dir"]).mkdir(parents=True, exist_ok=True)

    # ── 1. Load & Clean ───────────────────────────────────────────────────────
    from src.data_loader import load_raw_data, clean_data

    logger.info("━━━ Step 1: Loading & Cleaning Data ━━━")
    train_raw, test_raw = load_raw_data(config)
    train_clean = clean_data(train_raw, config)

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    from src.eda import run_eda

    logger.info("━━━ Step 2: Exploratory Data Analysis ━━━")
    run_eda(train_clean)

    # ── 3. Feature Engineering ────────────────────────────────────────────────
    from src.feature_engineering import build_features
    from src.data_loader import get_feature_cols

    logger.info("━━━ Step 3: Feature Engineering ━━━")
    train_fe = build_features(train_clean, config)

    # ── 4 & 5. Per-city Training, Comparison & Tuning ─────────────────────────
    from src.data_loader import split_by_city, temporal_train_val_split
    from src.models import get_model_registry
    from src.train import train_all_models, tune_best_model, save_model
    from src.evaluate import evaluate_all_models, plot_feature_importance, plot_residuals

    all_city_results = {}

    for city in config["data"]["cities"]:
        logger.info(f"\n{'━'*50}")
        logger.info(f"  City: {city.upper()}")
        logger.info(f"{'━'*50}")

        city_df     = train_fe[train_fe["city"] == city].reset_index(drop=True)
        target_col  = config["features"]["target"]
        feature_cols = get_feature_cols(city_df, config)

        X = city_df[feature_cols]
        y = city_df[target_col]

        val_frac   = config["data"]["validation_split"]
        split_idx  = int(len(X) * (1 - val_frac))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        # ── Model Training + CV ───────────────────────────────────────────────
        logger.info("── Training models with cross-validation...")
        models   = get_model_registry(config)
        cv_results = train_all_models(models, X_train, y_train, config)

        # ── Model Comparison on Val ───────────────────────────────────────────
        logger.info("── Evaluating on validation set...")
        fitted_models = {name: res["model"] for name, res in cv_results.items()}
        results_df    = evaluate_all_models(fitted_models, X_val, y_val, city=city)

        logger.info(f"\n{results_df.to_string(index=False)}")
        all_city_results[city] = results_df

        # ── Hyperparameter Tuning on Best Model ───────────────────────────────
        logger.info("── Hyperparameter tuning (XGBoost with Optuna)...")
        tuned_model = tune_best_model(X_train, y_train, config)
        tuned_preds = tuned_model.predict(X_val)

        from sklearn.metrics import mean_absolute_error
        tuned_mae = mean_absolute_error(y_val, tuned_preds)
        logger.info(f"── Tuned XGBoost MAE: {tuned_mae:.2f}")

        # ── Plots ─────────────────────────────────────────────────────────────
        plot_feature_importance(tuned_model, feature_cols, top_n=20, city=city)
        plot_residuals(y_val, tuned_preds, model_name="Tuned XGBoost", city=city)

        # ── Save Best Model ───────────────────────────────────────────────────
        model_path = f"{config['output']['models_dir']}/xgboost_tuned_{city}.pkl"
        save_model(tuned_model, model_path)

    # ── 6. Final Summary ──────────────────────────────────────────────────────
    logger.info("\n━━━ Final Results Summary ━━━")
    all_results = []
    for city, df in all_city_results.items():
        df = df.copy()
        df.insert(0, "City", city.upper())
        all_results.append(df)

    summary = pd.concat(all_results, ignore_index=True)
    logger.info(f"\n{summary.to_string(index=False)}")

    results_path = config["output"]["results_csv"]
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_path, index=False)
    logger.info(f"\nResults saved → {results_path}")
    logger.info("Pipeline complete ✓")


if __name__ == "__main__":
    main()
