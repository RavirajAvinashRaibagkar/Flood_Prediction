# FloodSentinel AI — Hydro-Meteorological Early Warning System (v4 Honest ML)

FloodSentinel AI is an audited, leak-free flood risk, satellite detection, and evacuation routing platform designed for vulnerable river basins across India (Ganga, Brahmaputra, Godavari, Krishna, and Pune/Mula-Mutha).

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph External["Live External APIs & Historical Datasets"]
        OM["Open-Meteo Weather & Elevation"]
        GF["Open-Meteo GloFAS River Discharge"]
        OSM["OpenStreetMap (Overpass) & OSRM"]
        INDO["INDOFLOODS + IFI-Impacts (153/155 Gauges)"]
        SEN["Sen1Floods11 SAR (446 Chips)"]
    end

    subgraph ML["Audited ML Stack (flood_project/ml_training)"]
        GBM["FloodGBM-v4 (XGBoost L1 + Split-Conformal + Isotonic Exceedance)"]
        CNN["FloodCNN-MobileNetV2 (cnn_v2_best.keras, T=0.8723)"]
        RISK["Composite Risk Model (Demo-Calibrated, Unvalidated)"]
    end

    subgraph API["FastAPI Backend (flood_project/backend)"]
        EP_H["GET /health (models, versions, metric_date)"]
        EP_TS["POST /api/predict/timeseries"]
        EP_IMG["POST /api/predict/image"]
        EP_RS["GET /api/predict/risk-score (degraded fallback)"]
        EP_RT["GET /api/map/evacuation-route (OSRM + Shapely + Risk)"]
    end

    subgraph UI["React + Leaflet + Recharts Dashboard"]
        DASH["Live Map, Evacuation Routing & AIModels Audit"]
        JSON["model_metrics.json (auto-generated from eval reports)"]
    end

    INDO --> GBM
    SEN --> CNN
    OM & GF --> EP_RS
    OSM --> EP_RT
    GBM --> EP_TS
    CNN --> EP_IMG
    RISK --> EP_RS
    EP_RS --> EP_RT
    EP_H & EP_TS & EP_IMG & EP_RS & EP_RT --> DASH
    JSON --> DASH
```

---

## 2. Final ML Stack (Honest Benchmarks)

1. **Tabular River Gauge Model (`FloodGBM-v4`)**:
   - **Product Presentation**: `"danger-level baseline + calibrated uncertainty"` (not an absolute stage forecast).
   - **Leak-Free Hygiene**: Permanently removed `peak_discharge_cumec` rating-curve leakage. Uses **36** pre-peak features (10-day antecedent precipitation lags, rolling sums, API $k=0.85$, seasonality, catchment morphology, and threshold geometry).
   - **Honest Stage Finding**: On 22 unseen test gauges (549 events), tuned XGBoost L1 (Test MAE **2.68 m**, MedAE **0.69 m**) and LightGBM Q50 (Test MAE **2.62 m**, MedAE **0.39 m**) do **not** beat the primary **Predict 0** (crests at danger level) baseline (Test MAE **2.77 m**, MedAE **0.75 m**). Paired gauge-bootstrap difference is `-0.068 m` [95% CI: `-0.257, +0.171 m`], which contains zero.
   - **Where It Has Skill**:
     - **Danger Exceedance Classification**: PR-AUC **0.6336** vs. test base rate **0.3206** (+0.3130 skill above no-skill line); ROC-AUC **0.7549**; Top-20% risk alert precision **69.72%** (recall **43.18%**).
     - **Conformal 80% Intervals (Shipped)**: Gauge-grouped equal-weight split-conformal margin **$q_{\text{conf}} = \pm 2.516\text{ m}$** (width **5.03 m**), achieving **85.73%** [74.85%, 94.32%] gauge-mean coverage and **92.90%** [85.00%, 97.25%] event-level coverage (replacing the event-pooled $\pm 1.882\text{ m}$ interval which under-covered small gauges at 77.38%).

2. **Satellite Flood Classifier (`FloodCNN-MobileNetV2`, `cnn_v2_best.keras`)**:
   - **Split Hygiene**: 4,085 patches from Sen1Floods11 HandLabeled chips grouped strictly by source chip: Train (252 chips), Val (89 chips), Test (88 chips with patches out of 90 in CSV), and Bolivia Holdout (15 chips, 132 patches).
   - **Calibration**: Temperature scaling ($T = 0.8723$), decision threshold $\tau = 0.6000$ on calibrated validation probabilities.
   - **Evaluation (Chip-Resampled 95% CIs)**:
     - **Test (88 chips)**: Accuracy **87.22%** [81.83%, 91.41%], F1 **0.8519** [0.7765, 0.9046], PR-AUC **0.9201** [0.8518, 0.9659].
     - **Bolivia Holdout (15 chips)**: Accuracy **78.03%** [67.39%, 89.09%], F1 **0.7680** [0.6619, 0.8733], PR-AUC **0.9403** [0.8725, 0.9833].
   - **11-Event Leave-One-Event-Out Spread**: Accuracy `[0.7061, 0.9688]`, PR-AUC `[0.6494, 0.9857]`. Global thresholds do not transfer uniformly across events (oracle thresholds span `0.26–0.72`).

3. **Composite Flood Risk Score (`CalibratedLearnedRiskModel-v4`) — `Unvalidated` Badge**:
   - Demo-calibrated on synthetic hydrological profiles; **not validated against real non-event days** because INDOFLOODS is strictly event-only. All circular synthetic evaluation metrics have been removed.
   - External API failures (timeout, empty payload, HTTP 429 rate limit) degrade gracefully to a valid numeric score with a lower `confidence_score` and `degraded: true`.

4. **Evacuation Routing Engine**:
   - Integrates OSRM road alternatives, Shapely flood-zone overlap scoring, and the live regional `current_risk_score` output, with direct-line fallback on `NoRoute` or OSRM outages.

---

## 3. Visualizations & Screenshots

### Dashboard & Map View
![Dashboard](docs/screenshots/dashboard.png)

### AI Models Audit & Honest Benchmarks (Desktop & Mobile)
![AI Models Desktop](docs/screenshots/ai_models_desktop.png)
![AI Models Mobile](docs/screenshots/ai_models_mobile.png)

### GBM Feature Importance (SHAP Summary)
![GBM SHAP Summary](flood_project/ml_training/saved_models/gbm_shap.png)

*Interactive model audit tables, conformal intervals, and unvalidated-risk notices are rendered live in the React frontend (`AIModels.jsx`) from [`model_metrics.json`](file:///d:/Projects/Flood_Prediction/flood_project/frontend/src/data/model_metrics.json).*

---

## 4. Known Limitations

1. **Event-Only River Gauge Data**: INDOFLOODS contains discrete historical flood peak events rather than continuous daily hydrographs, preventing real-label non-event negative validation for the composite risk model.
2. **Weak Cross-Basin Stage Generalization**: River rating curves are unique to local cross-sections; on unseen gauges, antecedent meteorology + catchment proxies do not beat the station danger-level baseline (`Predict 0`).
3. **Small Sample Sizes on Holdouts**: Only 22 unseen test gauges (549 events) and 15 Bolivia satellite chips (132 patches) exist, resulting in wide cluster-bootstrap confidence intervals.
4. **Synthetic Risk Labels**: The composite risk model carries an `Unvalidated` badge until continuous daily gauge/rainfall series are ingested.
5. **Non-Transferable CNN Thresholds**: Optimal flood-classification decision thresholds vary from `0.26` to `0.72` across flood events, and small-subset per-event calibration degrades F1 on 7 of 11 events.

---

## 5. Archived Legacy Models

- **`flood_project/archive/unet/`**: Archived. Test IoU 0.28 (per-chip 0.15). EMA decay 0.9999 with ~2k steps left ~82% of weights mostly at initial (ImageNet/random) values.
- **`flood_project/archive/lstm_v3/`**: Archived. Claimed $R^2 = 0.9977$ was an artifact of `peak_discharge_cumec` rating-curve leakage.
- **`flood_project/archive/stale_benchmarks/`**: Archived duplicate `cnn_clean_benchmark.json` so `cnn_audit_report.json` is the single source of truth.

---

## 6. Reproduction, Testing & Docker Deployment

### One-Command Pipeline:
```bash
bash run_all.sh              # Full pipeline (verify -> train -> eval -> metrics JSON -> pytest)
bash run_all.sh --skip-train # Fast verification (verify -> eval -> metrics JSON -> pytest)
```

### Docker Deployment:
```bash
# Build and start FastAPI backend (:8000) + React/Nginx frontend (:3000)
docker compose up --build -d

# Verify loaded model names, versions, and metric dates
curl http://localhost:8000/health

# Stop services
docker compose down
```

For direct browser-to-backend development, set `CORS_ORIGINS` to the exact frontend origins. The defaults include both `http://localhost:5173` and `http://127.0.0.1:5173`; restart the backend after changing this setting.

### Documentation Index

| Document | Location | Purpose |
|---|---|---|
| **Model Card** | [`MODEL_CARD.md`](file:///d:/Projects/Flood_Prediction/MODEL_CARD.md) | Honest specifications, conformal analysis, and limitations. |
| **Ablation Table** | [`ablation_table.md`](file:///d:/Projects/Flood_Prediction/ablation_table.md) | Side-by-side benchmarks, heavy-tail ablations, and paired bootstrap tests. |
| **Frontend Metrics** | [`model_metrics.json`](file:///d:/Projects/Flood_Prediction/flood_project/frontend/src/data/model_metrics.json) | Single-source-of-truth metrics generated by `generate_model_metrics.py`. |
