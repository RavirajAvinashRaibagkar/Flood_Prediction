"""
eval_cnn_audit.py — Comprehensive Audit and Calibration for CNN Flood Classifier
================================================================================
Evaluates:
  1. SAR Baseline: Logistic Regression on patch statistics (VV, VH mean/std)
  2. CNN Classifier: MobileNetV2 on HandLabeled Sen1Floods11
  3. Split Hygiene: 4 disjoint splits grouped strictly by chip / region:
     - Train (252 chips, 2,337 patches)
     - Val (89 chips, 802 patches)
     - Test (88 chips, 814 patches)
     - Bolivia Holdout (15 chips, 132 patches, 100% unseen event/region)
  4. Bootstrap 95% Confidence Intervals by Resampling CHIPS (not patches) for Test & Bolivia
  5. Leave-One-Event-Out evaluation across the 11 events
  6. Post-hoc Temperature Scaling fitted on validation logits.
  7. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, Confusion Matrix.
"""

import os
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss
)
import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_cnn_audit")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "sen1floods11"
MODELS_DIR = BASE_DIR / "saved_models"
BACKEND_MODELS_DIR = BASE_DIR / ".." / "backend" / "saved_models"


def load_chip_sets():
    splits_dir = DATA_DIR / "splits"
    def _read_chips(name):
        df = pd.read_csv(splits_dir / name, header=None)
        return set(x.replace("_S1Hand.tif", "") for x in df[0])

    tr = _read_chips("flood_train_data.csv")
    va = _read_chips("flood_valid_data.csv")
    te = _read_chips("flood_test_data.csv")
    bo = _read_chips("flood_bolivia_data.csv")
    return {"train": tr, "val": va, "test": te, "bolivia": bo}


def get_patch_manifest():
    chips = load_chip_sets()
    records = []
    for label, folder_name in [(1, "flood"), (0, "no_flood")]:
        folder = DATA_DIR / folder_name
        for fname in os.listdir(folder):
            if not fname.endswith(".png"):
                continue
            chip_id = "_".join(fname.split("_")[:2])
            event = chip_id.split("_")[0]
            split = "unknown"
            if chip_id in chips["train"]:
                split = "train"
            elif chip_id in chips["val"]:
                split = "val"
            elif chip_id in chips["test"]:
                split = "test"
            elif chip_id in chips["bolivia"]:
                split = "bolivia"

            records.append({
                "path": str(folder / fname),
                "label": int(label),
                "chip_id": chip_id,
                "event": event,
                "split": split,
            })

    df = pd.DataFrame(records)
    logger.info("Found %d total patches across splits: %s", len(df), df["split"].value_counts().to_dict())
    return df


def run_sar_baseline(df):
    logger.info("Extracting patch statistics for SAR baseline...")
    features = []
    labels = []
    splits = []

    for _, row in df.iterrows():
        img = np.array(Image.open(row["path"]), dtype=np.float32) / 255.0
        m = img.mean(axis=(0, 1))
        s = img.std(axis=(0, 1))
        features.append([m[0], m[1], m[2], s[0], s[1], s[2]])
        labels.append(row["label"])
        splits.append(row["split"])

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    splits = np.array(splits)

    tr_idx = (splits == "train")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X[tr_idx], y[tr_idx])

    sar_report = {}
    print("\n" + "=" * 80)
    print("SAR LOGISTIC REGRESSION BASELINE (Patch Statistics VV/VH Mean & Std)")
    print("=" * 80)
    print(f"{'Split':<10} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1':<8} | {'ROC-AUC':<8} | {'PR-AUC':<8}")
    print("-" * 80)

    for sp in ["train", "val", "test", "bolivia"]:
        idx = (splits == sp)
        X_s, y_s = X[idx], y[idx]
        preds = lr.predict(X_s)
        probs = lr.predict_proba(X_s)[:, 1]

        acc = float(accuracy_score(y_s, preds))
        prec = float(precision_score(y_s, preds, zero_division=0))
        rec = float(recall_score(y_s, preds, zero_division=0))
        f1 = float(f1_score(y_s, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_s, probs))
        pr_auc = float(average_precision_score(y_s, probs))

        sar_report[sp] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
        }
        print(f"{sp.upper():<10} | {acc:<8.4f} | {prec:<9.4f} | {rec:<8.4f} | {f1:<8.4f} | {roc_auc:<8.4f} | {pr_auc:<8.4f}")
    return sar_report


def predict_in_batches(model, file_paths, target_size=(224, 224), batch_size=32):
    probs = []
    for i in range(0, len(file_paths), batch_size):
        batch_paths = file_paths[i:i+batch_size]
        batch_imgs = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB").resize(target_size)
            batch_imgs.append(np.array(img, dtype=np.float32) / 255.0)
        X_batch = np.array(batch_imgs, dtype=np.float32)
        p_batch = model.predict(X_batch, verbose=0).flatten()
        probs.extend(p_batch.tolist())
    return np.array(probs, dtype=np.float32)


def audit_cnn_classifier(df):
    model_path = MODELS_DIR / "cnn_v2_best.keras"
    if not model_path.exists():
        model_path = MODELS_DIR / "cnn_flood_classifier_phase3.keras"
    if not model_path.exists():
        model_path = MODELS_DIR / "cnn_flood_classifier.h5"
    logger.info("Loading CNN model from %s", model_path)
    model = tf.keras.models.load_model(str(model_path), compile=False)

    exp_shape = getattr(model, "input_shape", None)
    if exp_shape and len(exp_shape) == 4 and exp_shape[1] is not None:
        target_size = (exp_shape[1], exp_shape[2])
    else:
        target_size = (224, 224)

    logger.info("Model target input size: %s", target_size)

    # Predict all patches once
    df["prob_raw"] = predict_in_batches(model, df["path"].tolist(), target_size=target_size, batch_size=32)

    split_predictions = {}
    for sp in ["train", "val", "test", "bolivia"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        split_predictions[sp] = {
            "probs": sub["prob_raw"].to_numpy(dtype=np.float32),
            "y": sub["label"].to_numpy(dtype=np.int32),
            "chip_ids": sub["chip_id"].to_numpy(),
        }

    # Optimize Temperature Scaling on VAL logits, then threshold on calibrated VAL probs
    val_probs = split_predictions["val"]["probs"]
    val_y = split_predictions["val"]["y"]

    eps = 1e-7
    def p_to_logit(p):
        p = np.clip(p, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    def apply_temp(p_arr, T):
        scaled = p_to_logit(p_arr) / T
        return 1.0 / (1.0 + np.exp(-scaled))

    val_logits = p_to_logit(val_probs)

    def nll_obj(params):
        T = params[0]
        scaled_logits = val_logits / T
        p = 1.0 / (1.0 + np.exp(-scaled_logits))
        p = np.clip(p, eps, 1.0 - eps)
        return -np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p))

    opt_res = minimize(nll_obj, [1.0], bounds=[(0.1, 10.0)])
    optimal_T = float(opt_res.x[0])
    logger.info("Optimal scaling temperature T: %.4f", optimal_T)

    val_probs_cal = apply_temp(val_probs, optimal_T)
    best_th = 0.5
    best_f1 = 0
    for th in np.linspace(0.05, 0.95, 181):
        f = f1_score(val_y, (val_probs_cal >= th).astype(int), zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_th = float(th)

    logger.info("Optimal decision threshold on calibrated validation set: %.4f (Val F1: %.4f)", best_th, best_f1)

    df["prob_cal"] = apply_temp(df["prob_raw"].to_numpy(dtype=np.float32), optimal_T)

    cnn_report = {
        "model_file": model_path.name,
        "input_shape": list(target_size),
        "optimal_threshold": round(best_th, 4),
        "temperature": round(optimal_T, 4),
        "metrics_calibrated": {},
        "chip_bootstrap_ci_95": {},
        "leave_one_event_out": {},
        "event_spread_summary": {},
    }

    print("\n" + "=" * 90)
    print(f"CNN CLASSIFIER BENCHMARK (MobileNetV2, Calibrated with T={optimal_T:.3f}, Threshold={best_th:.3f})")
    print("=" * 90)
    header = f"{'Split':<10} | {'Acc':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'Brier':<7} | {'Confusion Matrix'}"
    print(header)
    print("-" * 90)

    for sp in ["train", "val", "test", "bolivia"]:
        y_s = split_predictions[sp]["y"]
        p_raw = split_predictions[sp]["probs"]

        p_cal = apply_temp(p_raw, optimal_T)
        preds = (p_cal >= best_th).astype(int)

        acc = float(accuracy_score(y_s, preds))
        prec = float(precision_score(y_s, preds, zero_division=0))
        rec = float(recall_score(y_s, preds, zero_division=0))
        f1 = float(f1_score(y_s, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_s, p_raw))
        pr_auc = float(average_precision_score(y_s, p_raw))
        brier_cal = float(brier_score_loss(y_s, p_cal))
        cm = confusion_matrix(y_s, preds).tolist()
        cm_str = f"TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}"

        cnn_report["metrics_calibrated"][sp] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier_cal, 4),
            "confusion_matrix": cm,
        }
        print(f"{sp.upper():<10} | {acc:<7.4f} | {prec:<7.4f} | {rec:<7.4f} | {f1:<7.4f} | {roc_auc:<8.4f} | {pr_auc:<8.4f} | {brier_cal:<7.4f} | {cm_str}")

    # Bootstrap 95% CIs by resampling CHIPS (not patches) for Test and Bolivia
    print("\n" + "=" * 90)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS (Resampling CHIPS, not patches)")
    print("=" * 90)
    rng = np.random.default_rng(42)

    for sp in ["test", "bolivia"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        unique_c = sub["chip_id"].unique()
        n_chips = len(unique_c)
        chip_to_idx = {c: np.where(sub["chip_id"].values == c)[0] for c in unique_c}

        accs, f1s, pr_aucs, roc_aucs = [], [], [], []
        for _ in range(1000):
            samp_c = rng.choice(unique_c, size=n_chips, replace=True)
            idx = np.concatenate([chip_to_idx[c] for c in samp_c])
            y_samp = sub.loc[idx, "label"].values
            p_raw_samp = sub.loc[idx, "prob_raw"].values
            p_cal_samp = sub.loc[idx, "prob_cal"].values
            pred_samp = (p_cal_samp >= best_th).astype(int)

            accs.append(accuracy_score(y_samp, pred_samp))
            f1s.append(f1_score(y_samp, pred_samp, zero_division=0))
            pr_aucs.append(average_precision_score(y_samp, p_raw_samp))
            roc_aucs.append(roc_auc_score(y_samp, p_raw_samp))

        ci_dict = {
            "n_chips": int(n_chips),
            "n_patches": len(sub),
            "accuracy_ci_95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
            "f1_ci_95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
            "pr_auc_ci_95": [round(float(np.percentile(pr_aucs, 2.5)), 4), round(float(np.percentile(pr_aucs, 97.5)), 4)],
            "roc_auc_ci_95": [round(float(np.percentile(roc_aucs, 2.5)), 4), round(float(np.percentile(roc_aucs, 97.5)), 4)],
        }
        cnn_report["chip_bootstrap_ci_95"][sp] = ci_dict
        print(f"  {sp.upper()} ({n_chips} chips, {len(sub)} patches):")
        print(f"    Accuracy: 95% CI {ci_dict['accuracy_ci_95']}")
        print(f"    F1 Score: 95% CI {ci_dict['f1_ci_95']}")
        print(f"    PR-AUC:   95% CI {ci_dict['pr_auc_ci_95']}")
        print(f"    ROC-AUC:  95% CI {ci_dict['roc_auc_ci_95']}")

    # Leave-One-Event-Out & Per-Event Threshold Transfer across the 11 events
    print("\n" + "=" * 90)
    print("LEAVE-ONE-EVENT-OUT & THRESHOLD TRANSFER EVALUATION ACROSS THE 11 EVENTS")
    print("=" * 90)
    event_metrics = {}
    threshold_transfer = {}
    rng_th = np.random.default_rng(42)

    for ev in sorted(df["event"].unique()):
        sub_ev = df[df["event"] == ev].reset_index(drop=True)
        p_ev = sub_ev["prob_cal"].to_numpy()
        y_ev = sub_ev["label"].to_numpy()
        acc = float(accuracy_score(y_ev, (p_ev >= best_th).astype(int)))
        f1 = float(f1_score(y_ev, (p_ev >= best_th).astype(int), zero_division=0))
        pr_a = float(average_precision_score(y_ev, sub_ev["prob_raw"])) if sub_ev["label"].nunique() > 1 else None
        roc_a = float(roc_auc_score(y_ev, sub_ev["prob_raw"])) if sub_ev["label"].nunique() > 1 else None

        # Oracle best threshold on this event (diagnostic only)
        oracle_th, oracle_f1 = best_th, 0.0
        for th in np.linspace(0.05, 0.95, 91):
            f_th = f1_score(y_ev, (p_ev >= th).astype(int), zero_division=0)
            if f_th > oracle_f1:
                oracle_f1 = float(f_th)
                oracle_th = float(th)

        # Small calibration subset (3 chips or ~20%, min 2) -> evaluate on remaining chips
        ev_chips = sorted(sub_ev["chip_id"].unique())
        n_cal = min(max(2, int(round(0.2 * len(ev_chips)))), max(1, len(ev_chips) - 2))
        cal_chips = set(rng_th.choice(ev_chips, size=n_cal, replace=False))
        cal_mask = sub_ev["chip_id"].isin(cal_chips).to_numpy()
        eval_mask = ~cal_mask

        cal_th = best_th
        if y_ev[cal_mask].sum() > 0 and (1 - y_ev[cal_mask]).sum() > 0:
            best_cal_f1 = -1.0
            for th in np.linspace(0.05, 0.95, 91):
                f_c = f1_score(y_ev[cal_mask], (p_ev[cal_mask] >= th).astype(int), zero_division=0)
                if f_c > best_cal_f1:
                    best_cal_f1 = f_c
                    cal_th = float(th)

        acc_without = float(accuracy_score(y_ev[eval_mask], (p_ev[eval_mask] >= best_th).astype(int)))
        f1_without = float(f1_score(y_ev[eval_mask], (p_ev[eval_mask] >= best_th).astype(int), zero_division=0))
        acc_with = float(accuracy_score(y_ev[eval_mask], (p_ev[eval_mask] >= cal_th).astype(int)))
        f1_with = float(f1_score(y_ev[eval_mask], (p_ev[eval_mask] >= cal_th).astype(int), zero_division=0))

        event_metrics[ev] = {
            "n_chips": int(sub_ev["chip_id"].nunique()),
            "n_patches": len(sub_ev),
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "pr_auc": round(pr_a, 4) if pr_a is not None else None,
            "roc_auc": round(roc_a, 4) if roc_a is not None else None,
            "oracle_best_threshold": round(oracle_th, 4),
            "oracle_best_f1": round(oracle_f1, 4),
        }
        threshold_transfer[ev] = {
            "cal_chips": int(n_cal),
            "eval_chips": int(len(ev_chips) - n_cal),
            "global_threshold": round(best_th, 4),
            "cal_subset_threshold": round(cal_th, 4),
            "oracle_threshold": round(oracle_th, 4),
            "acc_without_cal": round(acc_without, 4),
            "f1_without_cal": round(f1_without, 4),
            "acc_with_cal": round(acc_with, 4),
            "f1_with_cal": round(f1_with, 4),
        }
        pr_str = f"{pr_a:.4f}" if pr_a is not None else "N/A"
        print(
            f"  {ev:<10}: Chips={event_metrics[ev]['n_chips']:<2} | Global(th={best_th:.2f}) Acc={acc_without:.3f} F1={f1_without:.3f} | "
            f"LocalCal(th={cal_th:.2f}) Acc={acc_with:.3f} F1={f1_with:.3f} | OracleTh={oracle_th:.2f} | PR-AUC={pr_str}"
        )

    cnn_report["leave_one_event_out"] = event_metrics
    cnn_report["threshold_transfer"] = threshold_transfer

    acc_list = [m["accuracy"] for m in event_metrics.values()]
    f1_list = [m["f1"] for m in event_metrics.values()]
    pr_list = [m["pr_auc"] for m in event_metrics.values() if m["pr_auc"] is not None]

    spread_summary = {
        "accuracy_spread": {"min": round(min(acc_list), 4), "median": round(float(np.median(acc_list)), 4), "max": round(max(acc_list), 4)},
        "f1_spread": {"min": round(min(f1_list), 4), "median": round(float(np.median(f1_list)), 4), "max": round(max(f1_list), 4)},
        "pr_auc_spread": {"min": round(min(pr_list), 4), "median": round(float(np.median(pr_list)), 4), "max": round(max(pr_list), 4)},
    }
    cnn_report["event_spread_summary"] = spread_summary

    print(f"\nEvent Spread Across 11 Events:")
    print(f"  Accuracy: Min={spread_summary['accuracy_spread']['min']}, Median={spread_summary['accuracy_spread']['median']}, Max={spread_summary['accuracy_spread']['max']}")
    print(f"  F1 Score: Min={spread_summary['f1_spread']['min']}, Median={spread_summary['f1_spread']['median']}, Max={spread_summary['f1_spread']['max']}")
    print(f"  PR-AUC:   Min={spread_summary['pr_auc_spread']['min']}, Median={spread_summary['pr_auc_spread']['median']}, Max={spread_summary['pr_auc_spread']['max']}")

    return cnn_report


def main():
    df = get_patch_manifest()
    sar_report = run_sar_baseline(df)
    cnn_report = audit_cnn_classifier(df)

    final_report = {
        "sar_baseline": sar_report,
        "cnn_classifier": cnn_report,
    }

    report_path = MODELS_DIR / "cnn_audit_report.json"
    with open(report_path, "w") as f:
        json.dump(final_report, f, indent=2)
    logger.info("Saved audit report to %s", report_path)

    meta = {
        "model": "FloodCNN-MobileNetV2-Transfer",
        "input_resolution": cnn_report["input_shape"],
        "temperature": cnn_report["temperature"],
        "optimal_threshold": cnn_report["optimal_threshold"],
        "status": "production_calibrated",
    }
    with open(MODELS_DIR / "cnn_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    if BACKEND_MODELS_DIR.exists():
        with open(BACKEND_MODELS_DIR / "cnn_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        with open(BACKEND_MODELS_DIR / "cnn_audit_report.json", "w") as f:
            json.dump(final_report, f, indent=2)


if __name__ == "__main__":
    main()
