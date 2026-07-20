# Task 10 - Monetization Integration & Revenue Dashboard

## Overview

This project implements a machine learning pipeline for Quality Sign-off using the Breast Cancer Wisconsin dataset. A Random Forest classifier is trained, evaluated, and deployed through a Flask API for live prediction and verification.

## Features

- Real dataset
- Data preprocessing
- Random Forest classifier
- Model serialization
- Explainable prediction
- Flask API
- Evaluation metrics
- Error handling

## Project Structure

```
Task_10_Monetization_Integration_Revenue_Dashboard
│
├── data/
├── models/
├── outputs/
├── src/
├── app.py
├── requirements.txt
└── README.md
```

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Flask
- Joblib

## Installation

```bash
pip install -r requirements.txt
```

## Run

Train Model

```bash
python src/train.py
```

Evaluate Model

```bash
python src/evaluate.py
```

Prediction

```bash
python src/predict.py
```

Explain Prediction

```bash
python src/explain.py
```

Run Flask API

```bash
python app.py
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `/` | Home |
| `/health` | Health Check |
| `/predict` | Live Prediction |

## Results

| Metric | Value |
|---------|-------|
| Accuracy | 97.37% |
| Precision | 100.00% |
| Recall | 92.86% |
| False Positive Rate | 0.00% |
| ROC-AUC | 99.29% |

## Failure & Edge Case Handling

- File validation
- Empty dataset handling
- Missing values detection
- Model validation
- Exception handling
- Logging

## Output Files

- model.pkl
- scaler.pkl
- feature_importance.csv
- confusion_matrix.png
- metrics.txt

## Conclusion

A complete end-to-end machine learning pipeline with data preprocessing, model training, evaluation, explainable prediction, Flask API deployment, and proper error handling.