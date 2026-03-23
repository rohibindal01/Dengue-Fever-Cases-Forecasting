# 🦟 Dengue Fever Cases Forecasting

An end-to-end healthcare time series forecasting project using the [DengAI dataset from Kaggle](https://www.kaggle.com/competitions/dengai-predicting-disease-spread). The goal is to predict the number of weekly dengue fever cases in two cities — **San Juan (Puerto Rico)** and **Iquitos (Peru)** — using environmental and climate features.

---

## 📁 Project Structure

```
dengue-forecast/
├── data/
│   ├── raw/                    # Original Kaggle CSV files (not committed)
│   └── processed/              # Cleaned & engineered features
├── models/                     # Saved model artifacts (.pkl)
├── notebooks/
│   └── 01_exploration.ipynb    # Interactive EDA notebook
├── reports/
│   └── figures/                # All saved plots
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Load & split raw data
│   ├── feature_engineering.py  # Lag, rolling, cyclical features
│   ├── eda.py                  # EDA & visualisation functions
│   ├── models.py               # Model definitions & wrappers
│   ├── train.py                # Training + hyperparameter tuning
│   └── evaluate.py             # Metrics & comparison plots
├── tests/
│   ├── test_data_loader.py
│   └── test_features.py
├── main.py                     # Entry point — runs full pipeline
├── config.yaml                 # Central configuration
├── requirements.txt
└── .gitignore
```

---

## 📦 Dataset

**Source:** [DengAI — Predicting Disease Spread (DrivenData / Kaggle)](https://www.kaggle.com/competitions/dengai-predicting-disease-spread)

| File | Description |
|------|-------------|
| `dengue_features_train.csv` | Weekly climate & vegetation features (train) |
| `dengue_labels_train.csv`   | Weekly dengue case counts (target)           |
| `dengue_features_test.csv`  | Features for held-out prediction             |

**Download via Kaggle CLI:**
```bash
kaggle competitions download -c dengai-predicting-disease-spread
unzip dengai-predicting-disease-spread.zip -d data/raw/
```

---

## 🔧 Setup

```bash
git clone https://github.com/your-username/dengue-forecast.git
cd dengue-forecast

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## 🚀 Run the Full Pipeline

```bash
python main.py
```

This will:
1. Load & clean data
2. Engineer features (lags, rolling stats, cyclical encoding)
3. Run EDA and save plots to `reports/figures/`
4. Train & compare models (Random Forest, XGBoost, SARIMA)
5. Tune the best model with GridSearchCV / Optuna
6. Save final model to `models/`
7. Print evaluation metrics

---

## 📊 Models Compared

| Model | Type | Notes |
|-------|------|-------|
| `RandomForestRegressor` | ML | Baseline ensemble |
| `XGBoostRegressor` | ML | Gradient boosting |
| `LightGBM` | ML | Fast gradient boosting |
| `SARIMA` | Statistical | Seasonal ARIMA baseline |

**Evaluation Metric:** Mean Absolute Error (MAE) — the official competition metric.

---

## 📈 Key Features Engineered

- **Lag features** — cases/temp at t-1, t-2, t-4 weeks
- **Rolling statistics** — 4-week & 8-week rolling mean/std
- **Cyclical encoding** — `sin/cos` of week-of-year for seasonality
- **Interaction terms** — humidity × temperature
- **Missing value imputation** — forward-fill + median fallback

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 📄 License

MIT License. See `LICENSE` for details.
