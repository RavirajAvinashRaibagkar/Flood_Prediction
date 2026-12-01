"""
data_pipeline_v4.py -- FloodSentinel AI Phase 1 Leak-Free Tabular Data Pipeline
================================================================================
Constructs honest, leak-free event-level features from INDOFLOODS, IFI-Impacts,
and Catchment Characteristics.

Target:
  residual = peak_flood_level_m - danger_level_m (metres)
  exceeds_danger = (residual > 0).astype(int)

Split hygiene:
  All medians, scalers, and encoders are fit on the TRAIN split only.
  Primary evaluation = repeated GroupKFold by GaugeID (5 folds, 3 repeats).
  Secondary evaluation = temporal holdout (train <= 2017, test 2018+).
  One final untouched gauge-grouped test set kept for final evaluation.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import KFold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from models.gbm_feature_math import derive_gauge_features

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed_v4"
PROC.mkdir(parents=True, exist_ok=True)

INDOFLOODS_DIR = RAW / "indofloods"
IFI_DIR = RAW / "ifi_impacts"

RANDOM_SEED = 42

ALLOWED_FEATURE_NAMES = [
    # Precipitation T1d..T10d (daily rainfall on days 1..10 leading up to event)
    "rainfall_t1d", "rainfall_t2d", "rainfall_t3d", "rainfall_t4d", "rainfall_t5d",
    "rainfall_t6d", "rainfall_t7d", "rainfall_t8d", "rainfall_t9d", "rainfall_t10d",
    # Rainfall window sums
    "rainfall_sum_1d",
    "rainfall_sum_3d",
    "rainfall_sum_5d",
    "rainfall_sum_10d",
    # Max daily rainfall in the 10-day window
    "rainfall_max_daily",
    # Days since last rain (> 1mm)
    "days_since_last_rain",
    # Antecedent Precipitation Index (k=0.85)
    "antecedent_precipitation_index",
    # Event duration (days)
    "event_duration_days",
    # DFSI severity index
    "dfsi_severity_index",
    # Geographic coordinates
    "lat",
    "lon",
    # Thresholds
    "danger_level_m",
    "warning_level_m",
    # Catchment characteristics
    "catchment_area_km2",
    "catchment_relief_m",
    "drainage_density",
    "relief_ratio",
    "annual_precipitation_mm",
    # Honest features carrying real signal for unseen gauges
    "start_month",
    "is_monsoon",
    "rainfall_intensity",
    "antecedent_rain_ratio",
    "catchment_rain_norm_3d",
    "catchment_rain_norm_10d",
    "danger_warning_spread",
    "danger_relief_ratio",
]


def load_raw_data():
    flood = pd.read_csv(INDOFLOODS_DIR / "floodevents_indofloods.csv")
    precip = pd.read_csv(INDOFLOODS_DIR / "precipitation_variables_indofloods.csv")
    meta = pd.read_csv(INDOFLOODS_DIR / "metadata_indofloods.csv")
    dfsi = pd.read_csv(IFI_DIR / "DFSI.csv")
    catch_path = INDOFLOODS_DIR / "catchment_characteristics_indofloods.csv"
    catch = pd.read_csv(catch_path) if catch_path.exists() else None
    return flood, precip, meta, dfsi, catch


def build_dfsi_lookup(dfsi: pd.DataFrame) -> dict:
    col = "State_Name" if "State_Name" in dfsi.columns else dfsi.columns[1]
    agg = dfsi.groupby(col)["DFSI"].mean().reset_index()
    mn, mx = agg["DFSI"].min(), agg["DFSI"].max()
    agg["DFSI_norm"] = (agg["DFSI"] - mn) / (mx - mn + 1e-8)
    return dict(zip(agg[col].str.upper().str.strip(), agg["DFSI_norm"]))


def build_catchment_lookups(catch: pd.DataFrame):
    if catch is None:
        return {}, {}, {}, {}, {}
    catch["GID"] = catch["GaugeID"].astype(str)
    area_dict = dict(zip(catch["GID"], catch["Drainage Area"]))
    relief_dict = dict(zip(catch["GID"], catch["Catchment Relief"]))
    drainage_dict = dict(zip(catch["GID"], catch["Drainage Density"]))
    slope_dict = dict(zip(catch["GID"], catch["Relief Ratio"]))
    ann_p_dict = dict(zip(catch["GID"], catch["Annual Precipitation"]))
    return area_dict, relief_dict, drainage_dict, slope_dict, ann_p_dict


def build_tabular_dataset():
    print("[PIPELINE v4] Loading raw datasets...")
    flood, precip, meta, dfsi, catch = load_raw_data()
    dfsi_lookup = build_dfsi_lookup(dfsi)
    area_dict, relief_dict, drainage_dict, slope_dict, ann_p_dict = build_catchment_lookups(catch)

    # Merge flood events with precipitation variables
    merged = flood.merge(precip, on="EventID", how="inner")
    merged["GaugeID"] = merged["EventID"].str.rsplit("-", n=1).str[0]

    # Merge metadata
    meta_slim = meta[["GaugeID", "Danger Level", "Warning Level", "State", "Latitude", "Longitude"]].copy()
    merged = merged.merge(meta_slim, on="GaugeID", how="left")

    # Dates
    merged["Start Date"] = pd.to_datetime(merged["Start Date"], errors="coerce")
    merged["year"] = merged["Start Date"].dt.year.fillna(2000).astype(int)

    # Compute target: residual in metres
    merged["residual"] = merged["Peak Flood Level (m)"] - merged["Danger Level"]
    merged["exceeds_danger"] = (merged["residual"] > 0).astype(int)

    # Drop missing targets or coordinates
    merged = merged.dropna(subset=["residual", "Latitude", "Longitude"]).reset_index(drop=True)
    print(f"   Total valid events: {len(merged):,} across {merged['GaugeID'].nunique()} gauges.")

    # Engineer Features
    # T1d..T10d in precipitation are cumulative rainfall up to day i.
    # Convert to daily incremental rainfall on days 1..10
    daily_precip = []
    p_cum_cols = [f"T{i}d" for i in range(1, 11)]
    for i, c in enumerate(p_cum_cols):
        if i == 0:
            daily_precip.append(merged[c].clip(lower=0.0))
        else:
            daily = (merged[c] - merged[p_cum_cols[i - 1]]).clip(lower=0.0)
            daily_precip.append(daily)

    daily_matrix = np.column_stack([s.to_numpy() for s in daily_precip])  # shape (N, 10)

    # 1. Daily rainfall T1d..T10d
    for day_idx in range(10):
        merged[f"rainfall_t{day_idx+1}d"] = daily_matrix[:, day_idx]

    # 2. Window sums (from daily rainfall)
    # T10 is the day before peak / event onset, T1 is 10 days prior
    merged["rainfall_sum_1d"] = daily_matrix[:, -1]
    merged["rainfall_sum_3d"] = daily_matrix[:, -3:].sum(axis=1)
    merged["rainfall_sum_5d"] = daily_matrix[:, -5:].sum(axis=1)
    merged["rainfall_sum_10d"] = daily_matrix.sum(axis=1)

    # 3. Max daily rain
    merged["rainfall_max_daily"] = daily_matrix.max(axis=1)

    # 4. Days since last rain (> 1mm)
    days_since = []
    for row in daily_matrix:
        rain_days = np.where(row[::-1] >= 1.0)[0]  # count backward from day 10
        if len(rain_days) > 0:
            days_since.append(float(rain_days[0]))
        else:
            days_since.append(10.0)
    merged["days_since_last_rain"] = days_since

    # 5. Antecedent Precipitation Index (k=0.85)
    apis = []
    for row in daily_matrix:
        val = 0.0
        for d in row:
            val = val * 0.85 + d
        apis.append(val)
    merged["antecedent_precipitation_index"] = apis

    # 6. Event duration
    merged["event_duration_days"] = merged["Event Duration (days)"].fillna(5.0)

    # 7. DFSI severity index
    merged["dfsi_severity_index"] = (
        merged["State"].str.upper().str.strip().map(dfsi_lookup).fillna(0.5)
    )

    # 8. Coordinates
    merged["lat"] = merged["Latitude"]
    merged["lon"] = merged["Longitude"]

    # 9. Levels
    merged["danger_level_m"] = merged["Danger Level"]
    merged["warning_level_m"] = merged["Warning Level"].fillna(merged["Danger Level"] * 0.95)

    # 10. Catchment characteristics
    gid_str = merged["GaugeID"].astype(str)
    merged["catchment_area_km2"] = gid_str.map(area_dict)
    merged["catchment_relief_m"] = gid_str.map(relief_dict)
    merged["drainage_density"] = gid_str.map(drainage_dict)
    merged["relief_ratio"] = gid_str.map(slope_dict)
    merged["annual_precipitation_mm"] = gid_str.map(ann_p_dict)

    # 11. Honest features carrying real signal for unseen gauges
    merged["start_month"] = merged["Start Date"].dt.month.astype(float)
    merged["is_monsoon"] = merged["Start Date"].dt.month.isin([6, 7, 8, 9]).astype(float)
    merged["rainfall_intensity"] = merged["rainfall_max_daily"] / (merged["rainfall_sum_10d"] + 1e-4)
    merged["antecedent_rain_ratio"] = (merged["rainfall_sum_10d"] - merged["rainfall_sum_3d"]) / (merged["rainfall_sum_10d"] + 1e-4)
    area_safe = np.maximum(merged["catchment_area_km2"].fillna(1000.0), 1.0)
    merged["catchment_rain_norm_3d"] = merged["rainfall_sum_3d"] / np.log1p(area_safe)
    merged["catchment_rain_norm_10d"] = merged["rainfall_sum_10d"] / (np.sqrt(area_safe) + 1.0)
    merged["danger_warning_spread"] = merged["danger_level_m"] - merged["warning_level_m"]
    merged["danger_relief_ratio"] = merged["danger_level_m"] / (merged["catchment_relief_m"].fillna(100.0) + 1.0)

    # Keep all precipitation-derived math identical to online inference.
    shared = []
    for rainfall, (_, row) in zip(daily_matrix, merged.iterrows()):
        derived = derive_gauge_features(
            rainfall,
            month=row["Start Date"].month if pd.notna(row["Start Date"]) else None,
            event_duration=row.get("Event Duration (days)", 5.0),
            dfsi=row.get("dfsi_severity_index", 0.5), lat=row.get("Latitude"),
            lon=row.get("Longitude"), danger=row.get("Danger Level"),
            warning=row.get("Warning Level"), area=row.get("catchment_area_km2"),
            relief=row.get("catchment_relief_m"), drainage=row.get("drainage_density"),
            relief_ratio=row.get("relief_ratio"), annual_rain=row.get("annual_precipitation_mm"),
        )
        shared.append(derived)
    shared_frame = pd.DataFrame(shared, index=merged.index)
    for feature in ALLOWED_FEATURE_NAMES:
        merged[feature] = shared_frame[feature]
    return merged


def split_data(df: pd.DataFrame, test_frac=0.15, seed=RANDOM_SEED):
    """
    Split into Train+Val gauges and final untouched Test gauges.
    """
    gauge_first_year = (
        df.groupby("GaugeID")["Start Date"].min().dt.year
        .reset_index().rename(columns={"Start Date": "first_year"})
    )
    gauge_event_count = df.groupby("GaugeID").size().reset_index(name="n_events")
    gauge_info = gauge_first_year.merge(gauge_event_count, on="GaugeID")
    gauge_info = gauge_info.sort_values("first_year")
    gauge_ids = gauge_info["GaugeID"].values

    rng = np.random.RandomState(seed)
    n_gauges = len(gauge_ids)
    n_test = int(n_gauges * test_frac)

    perm = rng.permutation(n_gauges)
    test_gauges = set(gauge_ids[perm[:n_test]])
    train_val_gauges = set(gauge_ids[perm[n_test:]])

    assert not (test_gauges & train_val_gauges), "LEAK: test and train_val overlap"

    df["is_test"] = df["GaugeID"].isin(test_gauges)
    print(f"   Train+Val gauges: {len(train_val_gauges)} ({len(df[~df['is_test']]):,} events)")
    print(f"   Untouched Test gauges: {len(test_gauges)} ({len(df[df['is_test']]):,} events)")

    return df, sorted(train_val_gauges), sorted(test_gauges)


def prepare_and_save():
    df = build_tabular_dataset()
    df, train_val_gauges, test_gauges = split_data(df)

    train_val_mask = ~df["is_test"]
    train_val_df = df[train_val_mask]

    # Compute imputation medians strictly on TRAIN_VAL split
    imputation_medians = {}
    for col in ALLOWED_FEATURE_NAMES:
        median_val = float(train_val_df[col].median())
        imputation_medians[col] = median_val
        df[col] = df[col].fillna(median_val)

    # Save imputation medians
    with open(PROC / "imputation_medians.json", "w") as f:
        json.dump(imputation_medians, f, indent=2)

    # Save feature specification
    feature_spec = {
        "version": "v4_tabular",
        "features": ALLOWED_FEATURE_NAMES,
        "n_features": len(ALLOWED_FEATURE_NAMES),
        "target_continuous": "residual",
        "target_binary": "exceeds_danger",
        "description": "Leak-free tabular features for peak level residual and danger exceedance.",
    }
    with open(PROC / "feature_spec.json", "w") as f:
        json.dump(feature_spec, f, indent=2)

    # Save dataset CSV
    cols_to_save = ["EventID", "GaugeID", "Start Date", "year", "is_test", "residual", "exceeds_danger", "Peak Flood Level (m)"] + ALLOWED_FEATURE_NAMES
    df[cols_to_save].to_csv(PROC / "events_tabular_v4.csv", index=False)
    print(f"   Saved processed dataset -> {PROC / 'events_tabular_v4.csv'}")

    # Generate split manifest
    manifest_rows = []
    for gid in train_val_gauges:
        manifest_rows.append({"GaugeID": gid, "split": "train_val"})
    for gid in test_gauges:
        manifest_rows.append({"GaugeID": gid, "split": "test"})
    pd.DataFrame(manifest_rows).to_csv(PROC / "split_manifest_v4.csv", index=False)
    print(f"   Saved split manifest -> {PROC / 'split_manifest_v4.csv'}")


if __name__ == "__main__":
    prepare_and_save()
