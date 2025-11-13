# src/models/train_regression.py
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_pipeline.preprocess import basic_clean
from data_pipeline.featurize import add_financial_ratios, build_pipeline, transform
import numpy as np

def load_data(path):
    df = pd.read_csv(path)
    df = basic_clean(df)
    df = add_financial_ratios(df)
    return df

def train_and_log_models(train_csv, val_csv, mlflow_uri=None, experiment_name='emi_regression'):
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)

    df_train = load_data(train_csv)
    df_val = load_data(val_csv)

    pipeline = build_pipeline(df_train)
    X_train = transform(df_train, pipeline)
    X_val = transform(df_val, pipeline)
    y_train = df_train['max_monthly_emi']
    y_val = df_val['max_monthly_emi']

    models = {
        'linear': LinearRegression(),
        'rf': RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        'xgb': XGBRegressor(n_estimators=200, random_state=42)
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            mae = mean_absolute_error(y_val, preds)
            r2 = r2_score(y_val, preds)
            mape = np.mean(np.abs((y_val - preds) / (y_val + 1e-8))) * 100

            mlflow.log_param('model', name)
            mlflow.log_metric('val_rmse', float(rmse))
            mlflow.log_metric('val_mae', float(mae))
            mlflow.log_metric('val_r2', float(r2))
            mlflow.log_metric('val_mape', float(mape))

            mlflow.sklearn.log_model({'model': model, 'pipeline': pipeline}, f"{name}_bundle")
            print(f"Logged {name}: rmse={rmse:.2f}, mae={mae:.2f}, r2={r2:.3f}")

    joblib.dump(pipeline, 'data/processed/pipeline_regression.joblib')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/processed/train.csv')
    parser.add_argument('--val', default='data/processed/val.csv')
    parser.add_argument('--mlflow_uri', default=None)
    args = parser.parse_args()
    train_and_log_models(args.train, args.val, args.mlflow_uri)