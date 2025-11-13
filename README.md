# EMIPredict AI

EMIPredict AI is an end-to-end platform for EMI eligibility classification and maximum monthly EMI regression.

## Quickstart

1. Place `emi_prediction_dataset.csv` into `data/raw/`
2. Preprocess:
   ```bash
   python src/data_pipeline/preprocess.py --input data/raw/emi_prediction_dataset.csv --outdir data/processed
   ```
3. Build pipeline:
   ```bash
   python src/data_pipeline/featurize.py --train data/processed/train.csv --out data/processed/pipeline_classification.joblib
   ```
4. Train classification and regression models:
   ```bash
   python src/models/train_classification.py --train data/processed/train.csv --val data/processed/val.csv
   python src/models/train_regression.py --train data/processed/train.csv --val data/processed/val.csv
   ```
5. Start Streamlit app (for local testing):
   ```bash
   streamlit run src/app/streamlit_app.py
   ```