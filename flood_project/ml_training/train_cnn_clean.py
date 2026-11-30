"""
train_cnn_clean.py — Two-Stage Fine-Tuning for MobileNetV2 Flood Classifier
===========================================================================
- Strict split hygiene: Train (252 chips), Val (89 chips), Test (90 chips), Bolivia (15 chips)
- Two-stage transfer learning:
    Stage 1: Frozen MobileNetV2 backbone, train head (Adam lr=1e-3, label_smoothing=0.05)
    Stage 2: Unfreeze top 25 layers (Adam lr=5e-5, ReduceLROnPlateau, EarlyStopping patience=10)
- In-graph train-only augmentation: flips, random rotations
- Balanced class weights
- Temperature scaling on validation logits
"""

import os
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    brier_score_loss
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_cnn_clean")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "sen1floods11"
MODELS_DIR = BASE_DIR / "saved_models"
BACKEND_MODELS_DIR = BASE_DIR / ".." / "backend" / "saved_models"
INPUT_SHAPE = (128, 128, 3)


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


def load_dataset_arrays():
    chips = load_chip_sets()
    data = {"train": ([], []), "val": ([], []), "test": ([], []), "bolivia": ([], [])}

    for label, folder_name in [(1, "flood"), (0, "no_flood")]:
        folder = DATA_DIR / folder_name
        for fname in os.listdir(folder):
            if not fname.endswith(".png"):
                continue
            chip_id = "_".join(fname.split("_")[:2])
            sp = None
            if chip_id in chips["train"]: sp = "train"
            elif chip_id in chips["val"]: sp = "val"
            elif chip_id in chips["test"]: sp = "test"
            elif chip_id in chips["bolivia"]: sp = "bolivia"
            if not sp: continue

            img = Image.open(folder / fname).convert("RGB").resize(INPUT_SHAPE[:2])
            arr = np.array(img, dtype=np.float32) / 255.0
            data[sp][0].append(arr)
            data[sp][1].append(int(label))

    out = {}
    for sp in data:
        X = np.array(data[sp][0], dtype=np.float32)
        y = np.array(data[sp][1], dtype=np.int32)
        out[sp] = (X, y)
        logger.info("Split %s: %d samples, flood fraction = %.3f", sp, len(y), float(np.mean(y)))
    return out


def build_mobilenet_v2(input_shape=INPUT_SHAPE):
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    # Augmentation layers active only during model training
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.2)(x)

    x = keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
    x = base_model(x, training=False)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="FloodCNN_MobileNetV2_Clean")
    return model, base_model


def train_and_evaluate():
    tf.random.set_seed(42)
    np.random.seed(42)

    dataset = load_dataset_arrays()
    X_tr, y_tr = dataset["train"]
    X_va, y_va = dataset["val"]
    X_te, y_te = dataset["test"]
    X_bo, y_bo = dataset["bolivia"]

    # Compute balanced class weights
    cw = compute_class_weight("balanced", classes=np.unique(y_tr), y=y_tr)
    class_weights = {0: float(cw[0]), 1: float(cw[1])}
    logger.info("Class weights: %s", class_weights)

    model, base_model = build_mobilenet_v2(INPUT_SHAPE)

    # Stage 1: Frozen backbone
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", keras.metrics.AUC(name="auc", curve="PR")],
    )

    cb_stage1 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    logger.info("--- Stage 1: Training classifier head (frozen backbone) ---")
    model.fit(
        X_tr, y_tr,
        batch_size=32,
        validation_data=(X_va, y_va),
        epochs=12,
        class_weight=class_weights,
        callbacks=cb_stage1,
        verbose=1,
    )

    # Stage 2: Unfreeze top layers
    base_model.trainable = True
    for layer in base_model.layers[:-25]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(5e-5),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", keras.metrics.AUC(name="auc", curve="PR")],
    )

    best_model_path = MODELS_DIR / "cnn_v2_best.keras"
    cb_stage2 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(str(best_model_path), monitor="val_loss", save_best_only=True, verbose=1),
    ]

    logger.info("--- Stage 2: Fine-tuning top 25 layers of MobileNetV2 ---")
    model.fit(
        X_tr, y_tr,
        batch_size=32,
        validation_data=(X_va, y_va),
        epochs=20,
        class_weight=class_weights,
        callbacks=cb_stage2,
        verbose=1,
    )

    # Load best checkpoint
    if best_model_path.exists():
        model = keras.models.load_model(str(best_model_path))

    # Temperature Scaling on Val logits
    val_probs = model.predict(X_va, batch_size=32, verbose=0).flatten()
    eps = 1e-7
    val_logits = np.log(np.clip(val_probs, eps, 1-eps) / np.clip(1-val_probs, eps, 1-eps))

    def nll_obj(T):
        scaled = val_logits / T[0]
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, eps, 1-eps)
        return -np.mean(y_va * np.log(p) + (1.0 - y_va) * np.log(1.0 - p))

    res = minimize(nll_obj, [1.0], bounds=[(0.1, 10.0)])
    opt_T = float(res.x[0])
    logger.info("Fitted Optimal Temperature T = %.4f", opt_T)

    # Optimal threshold on Val F1
    best_th = 0.5
    best_f1 = 0
    for th in np.linspace(0.1, 0.9, 81):
        f = f1_score(y_va, (val_probs >= th).astype(int), zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_th = float(th)
    logger.info("Optimal threshold = %.4f (Val F1 = %.4f)", best_th, best_f1)

    # Full Evaluation across all 4 splits
    results = {}
    print("\n" + "=" * 90)
    print("NEW CLEAN MOBILENETV2 BENCHMARK (Train vs Val vs Test vs Bolivia Holdout)")
    print("=" * 90)
    header = f"{'Split':<10} | {'Acc':<7} | {'Prec':<7} | {'Rec':<7} | {'F1':<7} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'Brier':<7} | {'Confusion Matrix'}"
    print(header)
    print("-" * 90)

    for sp, (X_s, y_s) in dataset.items():
        raw_probs = model.predict(X_s, batch_size=32, verbose=0).flatten()
        scaled_logits = np.log(np.clip(raw_probs, eps, 1-eps) / np.clip(1-raw_probs, eps, 1-eps)) / opt_T
        cal_probs = 1.0 / (1.0 + np.exp(-scaled_logits))

        preds = (cal_probs >= best_th).astype(int)
        acc = float(accuracy_score(y_s, preds))
        prec = float(precision_score(y_s, preds, zero_division=0))
        rec = float(recall_score(y_s, preds, zero_division=0))
        f1 = float(f1_score(y_s, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_s, raw_probs))
        pr_auc = float(average_precision_score(y_s, raw_probs))
        brier = float(brier_score_loss(y_s, cal_probs))
        cm = confusion_matrix(y_s, preds).tolist()

        cm_str = f"TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}"
        results[sp] = {
            "accuracy": round(acc, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4), "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4), "confusion_matrix": cm,
        }
        print(f"{sp.upper():<10} | {acc:<7.4f} | {prec:<7.4f} | {rec:<7.4f} | {f1:<7.4f} | {roc_auc:<8.4f} | {pr_auc:<8.4f} | {brier:<7.4f} | {cm_str}")

    # Save artifacts
    meta = {
        "model": "FloodCNN-MobileNetV2-Transfer",
        "input_resolution": list(INPUT_SHAPE[:2]),
        "temperature": round(opt_T, 4),
        "optimal_threshold": round(best_th, 4),
        "status": "production_calibrated",
    }
    with open(MODELS_DIR / "cnn_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(MODELS_DIR / "cnn_clean_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)

    # Copy to backend
    if BACKEND_MODELS_DIR.exists():
        with open(BACKEND_MODELS_DIR / "cnn_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        with open(BACKEND_MODELS_DIR / "cnn_clean_benchmark.json", "w") as f:
            json.dump(results, f, indent=2)
        keras.models.save_model(model, BACKEND_MODELS_DIR / "cnn_v2_best.keras")

    logger.info("Fine-tuning and evaluation complete!")


if __name__ == "__main__":
    train_and_evaluate()
