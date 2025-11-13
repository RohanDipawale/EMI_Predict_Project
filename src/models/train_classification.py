# src/models/train_classification.py
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from data_pipeline.preprocess import basic_clean
from data_pipeline.featurize import add_financial_ratios, build_pipeline, transform

def load_data(path):
    df = pd.read_csv(path)
    df = basic_clean(df)
    df = add_financial_ratios(df)
    return df

def train_and_log_models(train_csv, val_csv, mlflow_uri=None, experiment_name='emi_classification'):
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)

    df_train = load_data(train_csv)
    df_val = load_data(val_csv)

    pipeline = build_pipeline(df_train)
    X_train = transform(df_train, pipeline)
    X_val = transform(df_val, pipeline)
    y_train = df_train['emi_eligibility']
    y_val = df_val['emi_eligibility']

    # models to run
    models = {
        'logistic': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'rf': RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        'xgb': XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            probs = model.predict_proba(X_val) if hasattr(model, 'predict_proba') else None
            acc = accuracy_score(y_val, preds)
            f1 = f1_score(y_val, preds, average='macro')
            cls_report = classification_report(y_val, preds, output_dict=True)

            mlflow.log_param('model', name)
            mlflow.log_metric('val_accuracy', float(acc))
            mlflow.log_metric('val_f1_macro', float(f1))
            mlflow.log_dict(cls_report, 'classification_report.json')

            # log pipeline and model
            mlflow.sklearn.log_model({'model': model, 'pipeline': pipeline}, f"{name}_bundle")
            print(f"Logged {name}: acc={acc:.4f}, f1_macro={f1:.4f}")

    # save pipeline
    joblib.dump(pipeline, 'data/processed/pipeline_classification.joblib')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/processed/train.csv')
    parser.add_argument('--val', default='data/processed/val.csv')
    parser.add_argument('--mlflow_uri', default=None)
    args = parser.parse_args()
    train_and_log_models(args.train, args.val, args.mlflow_uri)