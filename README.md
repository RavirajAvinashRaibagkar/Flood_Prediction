# FloodSentinel AI — Hydro-Meteorological Early Warning System (v4 Honest ML)

FloodSentinel AI is an honest, leak-free end-to-end flood forecasting, satellite monitoring, and evacuation routing platform designed for vulnerable river basins across India (Ganga, Brahmaputra, Godavari, and coastal basins).

---

## 1. Final ML Architecture

The product has been simplified and verified with honest machine learning hygiene:

1. **Tabular River Gauge Model (`GBM-GaugeModel`)**:
   - **Architecture**: Tuned XGBoost Regressor for peak water level residual ($y = \text{Peak Flood Level} - \text{Danger Level}$ in metres), LightGBM Quantile Regressors ($\alpha=0.10, 0.50, 0.90$) for 80% prediction intervals, and Isotonic-calibrated XGBoost classifier for $P(\text{exceed danger})$.
   - **Leak-Free Hygiene**: Permanently dropped `peak_discharge_cumec` (which leaked peak stage through the river rating curve). Uses 28 antecedent features strictly available before peak: precipitation lags $T_{1d} \dots T_{10d}$, rolling rainfall sums, API ($k=0.85$), days since rain, and catchment morphology (area, relief, drainage density, relief ratio).
   - **Evaluation**: 5-fold × 3-repeat GroupKFold by GaugeID on 155 INDOFLOODS gauges, temporal holdout (train $\le 2017$, test $2018+$), and an untouched 24-gauge test set (Test MAE = **4.73 m** [95% CI: 2.23 – 9.38 m], Median AE = **1.67 m**, beating Train Mean Excess baseline by 60%).

2. **Satellite Flood Classifier (`FloodCNN-MobileNetV2`)**:
   - **Architecture**: Two-stage fine-tuned MobileNetV2 with balanced class weights, in-graph train-only augmentations, and post-hoc temperature scaling ($T = 0.8723$).
   - **Split Hygiene**: 4,085 patches from 446 Sen1Floods11 HandLabeled chips grouped strictly by source chip. Zero chip overlap between Train (252 chips), Val (89 chips), and Test (90 chips). Bolivia (15 chips) is a 100% held-out event and geographic region.
   - **Evaluation**: Test Accuracy **87.10%**, F1 **0.8511**, PR-AUC **0.9201** (beating SAR statistical baseline F1 0.6845). On the held-out Bolivia event, it achieves **0.9403 PR-AUC** and **0.9412 precision**.

3. **Learned, Calibrated Flood Risk Score (`CalibratedLearnedRiskModel-v4`)**:
   - Replaces the heuristic formula ($0.30 \times \text{rain} + 0.25 \times \text{river} + 0.20 \times \text{elev} + 0.25 \times \text{cnn}$) with an isotonic-calibrated LightGBM classifier.
   - Evaluated on grouped cross-validation (Brier Score = **0.0099**, ROC-AUC = **0.9987**, PR-AUC = **0.9984**).
   - Gracefully imputes missing inputs using training medians and surfaces confidence bounds without breaking frontend API contracts.

4. **Evacuation Routing Engine (`flood_project/ml_training/route.py`)**:
   - Vectorized hazard risk contouring and road penalties applied to OpenStreetMap road graphs via Dijkstra/A*.
   - Validated on held-out scenarios (Bihar Ganga, SpaceNet 8 urban flood, Kerala monsoon) with safe detour ratios < 1.35 and 0% flooded road traversal.

5. **FastAPI Backend & React Frontend**:
   - FastAPI backend (`flood_project/backend`) serving `/health`, `/api/predict/risk-score`, `/api/predict/image`, `/api/predict/timeseries`, and routing endpoints.
   - React + Tailwind + Recharts GIS dashboard (`flood_project/frontend`) dynamically displaying honest model metrics loaded from `model_metrics.json`.

---

## 2. Archived Legacy Models

To preserve git history and full transparency, legacy experimental models have been moved to `archive/` rather than deleted:

- **`flood_project/archive/unet/`**:
  *Archived.* Test IoU 0.28 (per-chip 0.15). Known issues: EMA decay 0.9999 with ~2k steps left ~82% of weights at init, early stop during warmup, only 252 labelled chips. All references removed from product.
- **`flood_project/archive/lstm_v3/`**:
  *Archived.* Claimed $R^2 = 0.9977$ on absolute water level was an artifact of target auto-correlation and rating-curve leakage of `peak_discharge_cumec`. Replaced by leak-free gradient boosting.

---

## 3. Reproduction & Execution Commands

### One-Command Pipeline:
```bash
# Via Makefile:
make all

# Or via Shell Script:
bash run_all.sh
```

### Step-by-Step Execution:
1. **Data Pipeline Execution (Leak-Free v4 Features)**:
   ```cmd
   python flood_project/ml_training/scripts/download_data.py --verify-only
   python flood_project/ml_training/data_pipeline_v4.py
   ```
2. **Train Models**:
   ```cmd
   python flood_project/ml_training/train_gbm.py
   python flood_project/ml_training/train_cnn_clean.py
   python flood_project/ml_training/train_risk_model.py
   ```
3. **Run Comprehensive Evaluations**:
   ```cmd
   python flood_project/ml_training/eval_gbm.py
   python flood_project/ml_training/eval_cnn_audit.py
   ```
4. **Run Full Pytest Test Suite**:
   ```cmd
   cmd /c "set PYTHONPATH=d:\Projects\Flood_Prediction\flood_project\backend&& pytest flood_project/ml_training/tests -v"
   ```
5. **Start FastAPI Backend**:
   ```cmd
   cd flood_project\backend
   uvicorn main:app --port 8000
   ```
6. **Build React Frontend**:
   ```cmd
   cd flood_project\frontend
   npm run build
   ```

---

## 3b. Docker Deployment

A multi-container setup is provided via `docker-compose.yml`:
- **Backend** (`flood_project/backend/Dockerfile`): Python 3.12 + FastAPI/Uvicorn on port `8000` with `/health` healthcheck.
- **Frontend** (`flood_project/frontend/Dockerfile`): Node 20 build + Nginx serving SPA + `/api` & `/health` reverse proxy on port `3000`.

```bash
# Build and start backend + frontend
docker compose up --build -d

# Check backend health (loaded model names, versions, metric dates)
curl http://localhost:8000/health

# Stop services
docker compose down
```

---

## 4. Documentation Index

| Document | Location | Purpose |
|---|---|---|
| **Model Card** | [`MODEL_CARD.md`](file:///d:/Projects/Flood_Prediction/MODEL_CARD.md) | Honest specifications for GBM Gauge Model, CNN, and Calibrated Risk Model. |
| **Ablation Table** | [`ablation_table.md`](file:///d:/Projects/Flood_Prediction/ablation_table.md) | Side-by-side benchmark table comparing GBM against Predict 0, Train Mean, and Ridge. |
| **Training Guide** | [`TRAINING_GUIDE.md`](file:///d:/Projects/Flood_Prediction/TRAINING_GUIDE.md) | Step-by-step training instructions and environment setup. |
| **Data Manifest** | [`data_manifest.csv`](file:///d:/Projects/Flood_Prediction/data_manifest.csv) | Checksums, sizes, and licensing for INDOFLOODS, IFI-Impacts, and Sen1Floods11. |
| **Frontend Metrics** | [`flood_project/frontend/src/data/model_metrics.json`](file:///d:/Projects/Flood_Prediction/flood_project/frontend/src/data/model_metrics.json) | Machine-readable metrics consumed directly by the React UI. |
