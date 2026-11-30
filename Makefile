# FloodSentinel AI — Full Pipeline Makefile
.PHONY: all data train eval test clean help

help:
	@echo "Available commands:"
	@echo "  make data   - Verify datasets and build leak-free v4 features"
	@echo "  make train  - Train GBM gauge model, CNN classifier, and learned risk model"
	@echo "  make eval   - Run full evaluation on held-out benchmarks"
	@echo "  make test   - Run test suite"
	@echo "  make all    - Run entire pipeline (data -> train -> eval -> test)"

data:
	python flood_project/ml_training/scripts/download_data.py --verify-only
	python flood_project/ml_training/data_pipeline_v4.py

train:
	python flood_project/ml_training/train_gbm.py
	python flood_project/ml_training/train_cnn_clean.py
	python flood_project/ml_training/train_risk_model.py

eval:
	python flood_project/ml_training/eval_gbm.py
	python flood_project/ml_training/eval_cnn_audit.py

test:
	pytest flood_project/ml_training/tests/ -v

all: data train eval test
