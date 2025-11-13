#!/usr/bin/env bash
# Simple MLflow server using sqlite + local filesystem for artifacts (dev)
export MLFLOW_BACKEND_URI="sqlite:///mlflow.db"
export MLFLOW_ARTIFACT_ROOT="./mlruns"
mlflow server --backend-store-uri ${MLFLOW_BACKEND_URI} --default-artifact-root ${MLFLOW_ARTIFACT_ROOT} --host 0.0.0.0 --port 5000