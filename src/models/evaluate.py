# src/models/evaluate.py
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, mean_squared_error, mean_absolute_error, r2_score

def evaluate_classification(model, pipeline, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds)
    return dict(report=report, confusion_matrix=cm.tolist())

def evaluate_regression(model, pipeline, X_test, y_test):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds)/(y_test+1e-8))) * 100
    return dict(rmse=rmse, mae=mae, r2=r2, mape=mape)