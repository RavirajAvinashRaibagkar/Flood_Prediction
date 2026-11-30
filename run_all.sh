#!/usr/bin/env bash
# FloodSentinel AI — Full Reproducibility Pipeline
set -e

echo "=========================================================="
echo " FloodSentinel AI Pipeline Execution"
echo "=========================================================="

echo "[1/4] Data verification & pipeline v4 feature extraction..."
python flood_project/ml_training/scripts/download_data.py --verify-only
python flood_project/ml_training/data_pipeline_v4.py

echo "[2/4] Training models (GBM gauge, CNN classifier, learned risk)..."
python flood_project/ml_training/train_gbm.py
python flood_project/ml_training/train_cnn_clean.py
python flood_project/ml_training/train_risk_model.py

echo "[3/4] Evaluating models on held-out benchmarks..."
python flood_project/ml_training/eval_gbm.py
python flood_project/ml_training/eval_cnn_audit.py

echo "[4/4] Running test suite..."
pytest flood_project/ml_training/tests/ -v

echo "=========================================================="
echo " Pipeline execution completed successfully!"
echo "=========================================================="
