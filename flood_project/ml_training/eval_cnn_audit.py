"""
eval_cnn_audit.py — Comprehensive Audit and Calibration for CNN Flood Classifier
================================================================================
Evaluates:
  1. SAR Baseline: Logistic Regression on patch statistics (VV, VH mean/std)
  2. CNN Classifier: MobileNetV2 on HandLabeled Sen1Floods11
  3. Split Hygiene: 4 disjoint splits grouped strictly by chip / region:
     - Train (252 chips, 2,337 patches)
     - Val (89 chips, 802 patches)
     - Test (90 chips, 814 patches)
     - Bolivia Holdout (15 chips, 132 patches, 100% unseen event/region)
  4. Post-hoc Temperature Scaling fitted on validation logits.
  5. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, Confusion Matrix.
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

    split_predictions = {}
    for sp in ["train", "val", "test", "bolivia"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        logger.info("Predicting %s split (%d patches)...", sp, len(sub))
        probs = predict_in_batches(model, sub["path"].tolist(), target_size=target_size, batch_size=32)
        split_predictions[sp] = {
            "probs": probs,
            "y": sub["label"].to_numpy(dtype=np.int32),
        }

    # Optimize Temperature Scaling and Threshold on VAL split
    val_probs = split_predictions["val"]["probs"]
    val_y = split_predictions["val"]["y"]

    eps = 1e-7
    def p_to_logit(p):
        p = np.clip(p, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    val_logits = p_to_logit(val_probs)

    # Optimal threshold for raw probs
    best_th = 0.5
    best_f1 = 0
    for th in np.linspace(0.05, 0.95, 181):
        f = f1_score(val_y, (val_probs >= th).astype(int), zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_th = float(th)

    logger.info("Optimal decision threshold on validation set: %.4f (Val F1: %.4f)", best_th, best_f1)

    # Temperature Scaling optimization on validation NLL
    def nll_obj(params):
        T = params[0]
        scaled_logits = val_logits / T
        p = 1.0 / (1.0 + np.exp(-scaled_logits))
        p = np.clip(p, eps, 1.0 - eps)
        return -np.mean(val_y * np.log(p) + (1.0 - val_y) * np.log(1.0 - p))

    opt_res = minimize(nll_obj, [1.5], bounds=[(0.1, 10.0)])
    optimal_T = float(opt_res.x[0])
    logger.info("Optimal scaling temperature T: %.4f", optimal_T)

    cnn_report = {
        "model_file": model_path.name,
        "input_shape": list(target_size),
        "optimal_threshold": round(best_th, 4),
        "temperature": round(optimal_T, 4),
        "metrics_raw_th05": {},
        "metrics_calibrated": {},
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

        # Apply temperature scaling
        scaled_logits = p_to_logit(p_raw) / optimal_T
        p_cal = 1.0 / (1.0 + np.exp(-scaled_logits))

        # Prediction using validation-calibrated threshold
        preds = (p_raw >= best_th).astype(int)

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

    # Save model metadata with temperature for backend loading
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
