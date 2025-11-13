# src/app/utils.py
import joblib

def load_pipeline(path):
    return joblib.load(path)