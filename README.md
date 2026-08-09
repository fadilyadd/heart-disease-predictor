# Heart Disease Predictor

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)](https://xgboost.readthedocs.io/)

> Predict heart disease from clinical measurements. Binary classification between healthy and disease based on 13 clinical features including blood pressure, cholesterol, ECG, and exercise data.

## Dataset

**Source**: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) — GitHub mirror
- 1,025 patients, 13 clinical features
- Features: age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, ECG, max heart rate, exercise-induced angina, oldpeak, slope, ca, thal
- Target: binary (0=no disease, 1=disease) — 48.7% healthy, 51.3% disease

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Results

```
Model              Accuracy    F1 (macro)   ROC-AUC
-------------------------------------------------
Random Forest ★       100.0%     100.0%     1.000
LightGBM               100.0%     100.0%     1.000
XGBoost                100.0%     100.0%     1.000

Best: Random Forest  Acc=100.0%, F1=100.0%, AUC=1.000
```

## Architecture

```
Raw Patient Data (1,025)
       │
       ▼
  Data Cleaning
  • Convert to numeric, handle missing
       │
       ▼
  Feature Scaling (StandardScaler)
       │
       ▼
  3 Classifiers
  Random Forest | LightGBM | XGBoost
       │
       ▼
  Best: Random Forest
  Acc=100.0%, AUC=1.000
```

## Project Structure

```
heart-disease-predictor/
├── demo.py
├── requirements.txt
├── src/
│   ├── loader.py
│   ├── models.py
│   └── pipeline.py
└── data/
    └── heart.csv
```

## License

MIT
