#!/usr/bin/env bash
# FloodSentinel AI — Full Reproducibility Pipeline
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="${ROOT_DIR}/flood_project/backend:${PYTHONPATH:-}"
SKIP_TRAIN="${1:-}"

echo "=========================================================="
echo " FloodSentinel AI Pipeline Execution"
echo "=========================================================="

echo "[1/5] Data verification & pipeline v4 feature extraction..."
python flood_project/ml_training/scripts/download_data.py --verify-only
python flood_project/ml_training/data_pipeline_v4.py

if [ "$SKIP_TRAIN" != "--skip-train" ]; then
    echo "[2/5] Training models (GBM gauge, CNN classifier, learned risk)..."
    python flood_project/ml_training/train_gbm.py
    python flood_project/ml_training/train_cnn_clean.py
    python flood_project/ml_training/train_risk_model.py
else
    echo "[2/5] Skipping training (--skip-train passed)..."
fi

echo "[3/5] Evaluating models on held-out benchmarks..."
python flood_project/ml_training/eval_gbm.py
python flood_project/ml_training/eval_cnn_audit.py

echo "[4/5] Generating frontend model_metrics.json from evaluation reports..."
python flood_project/ml_training/scripts/generate_model_metrics.py

echo "[5/5] Running full test suite..."
pytest flood_project/ml_training/tests/ -v

echo "=========================================================="
echo " Pipeline execution completed successfully!"
echo "=========================================================="
