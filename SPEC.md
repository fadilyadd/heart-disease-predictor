# Heart Disease Predictor

## Overview

Predict heart disease from clinical measurements. Multi-class classification across 5 severity levels (0-4) using 13 clinical features including blood pressure, cholesterol, ECG results, and exercise data.

## Dataset

**Source**: [UCI Heart Disease Dataset via GitHub mirror](https://github.com/dileep-lingamallu/Heart-Disease-Prediction-Dataset)
- 1,025 patients, 13 clinical features
- Features: age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, ECG, max heart rate, exercise, etc.
- Target: 0 = no heart disease, 1-4 = increasing severity

## Objective

- Multi-class classification (0-4 severity levels)
- Feature importance: which clinical markers predict heart disease
- Risk scoring: probability of each severity level
- Deploy as API for clinical screening

## Tech Stack

- Python 3.11, scikit-learn, pandas, numpy
- lightgbm, random_forest, xgboost
- matplotlib, seaborn
- FastAPI

## Run

```bash
pip install -r requirements.txt
python demo.py
```
