# Multi-Horizon Solar Forecasting System

Explainable AI (XAI) based solar power forecasting and decision support system, built as a Computer Engineering - Interdisciplinary Project Lesson's project (Istanbul Arel University).

📄 **[Read the full thesis report (PDF)](report/Thesis_Report.pdf)**

## Overview

Rather than relying on a single model for every use case, the system trains and serves **two independent XGBoost models**, each tailored to what information is genuinely available at prediction time:

- **Nowcasting model** — short-term (15-minute-ahead) forecasts using the plant's own recent generation history (lag/rolling features) plus weather and cyclical time features.
- **Day-ahead model** — 48-hour-ahead forecasts using *only* exogenous Open-Meteo weather data and two leakage-free, physically-motivated feature groups: a `pvlib`-derived **Clear Sky GHI** feature and weather-only rolling/trend features. No power-based lag features are used, since real generation history does not exist 48 hours in advance.

The nowcasting model's predictions are explained with **SHAP** (global summary + local waterfall plots); the day-ahead model's predictions are explained with native XGBoost feature importance. Both are surfaced through a React dashboard designed around B2B SaaS conventions, with a FastAPI backend and full Turkish/English (i18n) support.

## Results

| Model | Uses Lag Features? | R² | RMSE (kW) | MAE (kW) |
|---|:---:|:---:|:---:|:---:|
| Persistence (baseline) | Yes (naive) | 0.9559 | 2.0613 | 0.6381 |
| Linear Regression (baseline) | Yes | 0.9611 | 1.9359 | 0.6683 |
| **Nowcasting (XGBoost)** | Yes | **0.9642** | **1.8573** | **0.5554** |
| **Day-Ahead (XGBoost, 48h)** | No (excluded by design) | **0.3041** | **8.1851** | **3.3760** |

The gap between the two horizons is reported transparently rather than hidden: it isolates how much of the nowcasting model's accuracy comes from short-term persistence in the generation signal, and quantifies the genuine difficulty of forecasting solar power 48 hours ahead from weather data alone. The day-ahead model itself was improved by 14% (R² 0.2658 → 0.3041) through Clear Sky GHI + weather-trend features and L1/L2 regularization — full ablation study in the [thesis report](report/Thesis_Report.pdf).

## Architecture

![System Architecture](report/system_architecture.png)

The system is deliberately file-artifact-based rather than database-backed: offline/scheduled Python scripts write CSV/JSON artifacts and SHAP images, and the FastAPI backend simply reads and serves the latest ones — keeping the live API fast and decoupled from model retraining or external weather calls.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, XGBoost, Pandas, SHAP, `pvlib` |
| Frontend | React 19, Vite, Tailwind CSS, Recharts, i18next |
| Data | [UNISOLAR](https://www.kaggle.com/datasets/cdaclab/unisolar) multi-campus PV generation dataset, Open-Meteo API |

## Dashboard

| Live Monitoring | Historical Reports |
|---|---|
| ![Live Monitoring](report/dashboard_ui.png) | ![Historical Reports](report/dashboard_ui_2.png) |

## Project Structure

```
├── src/                    # Backend: data pipeline, model training, XAI, API
│   ├── data_pipeline.py    # Merges & cleans raw generation/weather data
│   ├── xgboost_predictor.py # Nowcasting model (lag/rolling features)
│   ├── train_day_ahead.py  # Day-ahead model (Clear Sky GHI + weather trends)
│   ├── predict_tomorrow.py # Live 48-hour inference via Open-Meteo
│   ├── xai_explainer.py    # SHAP summary & waterfall plots
│   └── api.py               # FastAPI backend
├── frontend/                # React + Vite dashboard
├── data/                    # Datasets, trained models, feature configs
├── results/                 # Generated SHAP plots and forecasts
├── report/                  # Thesis LaTeX source + compiled PDF
└── requirements.txt
```

## Getting Started

### Backend

```bash
pip install -r requirements.txt
python src/data_pipeline.py       # build the processed dataset
python src/xgboost_predictor.py   # train the nowcasting model
python src/train_day_ahead.py     # train the day-ahead model
python src/predict_tomorrow.py    # generate a live 48-hour forecast
python src/xai_explainer.py       # generate SHAP explainability plots
python src/api.py                 # start the FastAPI backend (port 8000)
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

## Author

**Yasemin LEBLEBİCİ** — Computer Engineering, Istanbul Arel University
Advisor: Asst. Prof. Dr. Mert YAĞCIOĞLU
