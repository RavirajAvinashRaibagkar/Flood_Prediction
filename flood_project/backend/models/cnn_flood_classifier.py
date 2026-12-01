"""
CNN Flood Classifier Model -- Anti-Overfitting Edition
=======================================================
Input : 128x128x3 float RGB values in 0-255; preprocessing is inside the model.
Output: flood_probability (float 0-1)

Architecture choices (research-backed, 2024):
  * MobileNetV2 transfer learning backbone (ImageNet pretrained)
      -> Freezable feature extractor; avoids re-learning low-level filters
      -> Massively reduces effective parameter count vs. custom 3-layer CNN
  * Global Average Pooling instead of Flatten
      -> Reduces 4x4x1280 feature map to 1280-dim vector (structural regularizer)
  * L2 weight-decay on dense head
  * Double dropout (0.5 + 0.4) in head
  * BatchNormalization in head (stabilizes distribution shift between backbone & head)
  * Input reduced to 128x128 to limit memorization capacity on small datasets

Why MobileNetV2?
  * Pre-trained on 1.28M ImageNet images -> rich multi-scale spatial features
  * Lightweight depthwise-separable convolutions -> fewer params than VGG/ResNet
  * Satellite flood imagery (water reflectance, texture) re-uses ImageNet low-level filters
  * Consistently top performer in flood classification papers (IISTR 2024, MDPI 2024)

References:
  - "MobileNetV2 for Flood Detection" -- iistr.org 2024
  - "Transfer Learning Strategies for Satellite Flood Classification" -- MDPI 2024
"""

import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Input resolution (smaller = less memorization capacity on small datasets)
INPUT_SHAPE = (128, 128, 3)

try:
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    def build_cnn_classifier(input_shape=INPUT_SHAPE, l2_factor=1e-4):
        """
        Build MobileNetV2-based flood classifier with anti-overfitting measures.

        Args:
            input_shape : (H, W, C) -- default (128, 128, 3)
            l2_factor   : L2 weight-decay strength on dense head (default 1e-4)

        Returns:
            Compiled Keras Model
        """
        # Backbone: MobileNetV2 (ImageNet pretrained, conv layers FROZEN initially)
        backbone = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,   # remove ImageNet classifier head
            weights="imagenet",
            pooling=None,
        )
        backbone.trainable = False   # freeze all conv layers in Phase 1

        # Build model
        inputs = keras.Input(shape=input_shape, name="image_input")

        # Preprocess: MobileNetV2 expects pixels in [-1, 1]
        x = keras.applications.mobilenet_v2.preprocess_input(inputs)

        # Feature extraction (frozen backbone)
        x = backbone(x, training=False)

        # Global Average Pooling -- structural regularizer (replaces Flatten)
        x = layers.GlobalAveragePooling2D(name="gap")(x)

        # BatchNorm before dense head -- stabilises backbone->head transition
        x = layers.BatchNormalization(name="bn_head")(x)

        # Dense classifier head with L2 regularization
        x = layers.Dense(
            128,
            activation="relu",
            kernel_regularizer=regularizers.l2(l2_factor),
            name="dense_128",
        )(x)
        x = layers.Dropout(0.5, name="dropout_1")(x)

        x = layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizers.l2(l2_factor),
            name="dense_64",
        )(x)
        x = layers.Dropout(0.4, name="dropout_2")(x)

        output = layers.Dense(1, activation="sigmoid", name="flood_prob")(x)

        model = keras.Model(inputs=inputs, outputs=output, name="FloodCNN_MobileNetV2")

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )
        return model

    def unfreeze_backbone_top(model, num_layers_to_unfreeze=30):
        """
        Selectively unfreeze the top N layers of the MobileNetV2 backbone
        for fine-tuning in Phase 2. Keeps low-level edge/texture detectors frozen.

        Args:
            model                  : compiled Keras model with MobileNetV2 backbone
            num_layers_to_unfreeze : how many top backbone layers to thaw (default 30)
        """
        # MobileNetV2 layer name pattern
        for layer in model.layers:
            if hasattr(layer, 'layers'):   # it's a sub-model (the backbone)
                backbone = layer
                break
        else:
            print("   [WARN] Could not find backbone sub-model layer.")
            return

        backbone.trainable = True
        # Freeze all except the last N layers
        for layer in backbone.layers[:-num_layers_to_unfreeze]:
            layer.trainable = False
        frozen = sum(1 for l in backbone.layers if not l.trainable)
        trainable = sum(1 for l in backbone.layers if l.trainable)
        print(f"   [UNFREEZE] Backbone: {frozen} frozen, {trainable} trainable (top {num_layers_to_unfreeze})")

    def load_trained_model():
        """Load the best available trained classifier checkpoint and calibration metadata."""
        global _TEMPERATURE, _OPTIMAL_THRESHOLD
        model_dirs = [
            Path(__file__).resolve().parent / ".." / "saved_models",
            Path(__file__).resolve().parents[2] / "ml_training" / "saved_models",
        ]
        
        # Load calibration metadata
        for mdir in model_dirs:
            meta_path = mdir / "cnn_metadata.json"
            if meta_path.is_file():
                try:
                    import json
                    with open(meta_path) as f:
                        meta = json.load(f)
                    _TEMPERATURE = float(meta.get("temperature", 1.0))
                    _OPTIMAL_THRESHOLD = float(meta.get("optimal_threshold", 0.5))
                    logger.info("Loaded CNN metadata: T=%.4f, threshold=%.4f", _TEMPERATURE, _OPTIMAL_THRESHOLD)
                    break
                except Exception as exc:
                    logger.warning("Error reading cnn_metadata.json: %s", exc)

        candidates = []
        for mdir in model_dirs:
            candidates.extend([
                mdir / "cnn_v2_best.keras",
                mdir / "cnn_flood_classifier_phase3.keras",
                mdir / "cnn_flood_classifier.h5",
            ])
            candidates.extend(sorted(mdir.glob("cnn_v2_seed*.keras"), reverse=True))

        for checkpoint in candidates:
            if checkpoint.is_file():
                try:
                    model = keras.models.load_model(str(checkpoint), compile=False)
                    logger.info("Loaded flood classifier checkpoint %s", checkpoint.name)
                    return model
                except Exception as exc:
                    logger.warning("Could not load classifier checkpoint %s: %s", checkpoint, exc)
        logger.warning("No usable trained CNN checkpoint found in %s", model_dirs)
        return None

    HAS_TENSORFLOW = True

except ImportError:
    HAS_TENSORFLOW = False

    def build_cnn_classifier(input_shape=INPUT_SHAPE, l2_factor=1e-4):
        """Stub -- TensorFlow not available."""
        return None

    def unfreeze_backbone_top(model, num_layers_to_unfreeze=30):
        """Stub -- TensorFlow not available."""
        pass

    def load_trained_model():
        return None

_TEMPERATURE = 0.8723
_OPTIMAL_THRESHOLD = 0.5900


def predict_flood_probability(image_array: np.ndarray, model=None) -> dict:
    """
    Run flood classification on raw 0-255 RGB values with temperature scaling.

    Args:
        image_array : np.ndarray of shape (H, W, 3) or (1, H, W, 3), float in 0-255 range
        model       : trained Keras model (optional)

    Returns:
        dict with flood_probability, confidence, model name, input_shape
    """
    if model is not None and HAS_TENSORFLOW:
        if len(image_array.shape) == 3:
            image_array = np.expand_dims(image_array, axis=0)
        # Determine expected shape from model if available
        exp_shape = getattr(model, "input_shape", None)
        if exp_shape and len(exp_shape) == 4 and exp_shape[1] is not None:
            target_size = (exp_shape[1], exp_shape[2])
        else:
            target_size = INPUT_SHAPE[:2]

        # Resize to expected shape if needed
        if image_array.shape[1:3] != target_size:
            import tensorflow as tf
            image_array = tf.image.resize(image_array, target_size).numpy()
        prediction = model.predict(image_array, verbose=0)
        raw_prob = float(prediction[0][0])

        # Temperature scaling on logit
        eps = 1e-7
        p_clip = np.clip(raw_prob, eps, 1.0 - eps)
        logit = np.log(p_clip / (1.0 - p_clip))
        calibrated_prob = float(1.0 / (1.0 + np.exp(-logit / _TEMPERATURE)))
        confidence = float(min(1.0, abs(calibrated_prob - _OPTIMAL_THRESHOLD) * 2.0))
        is_flood = bool(calibrated_prob >= _OPTIMAL_THRESHOLD)
    else:
        raise RuntimeError("Trained flood classifier is unavailable (TensorFlow or checkpoint missing).")

    return {
        "flood_probability": round(calibrated_prob, 4),
        "raw_probability": round(raw_prob, 4),
        "confidence": round(confidence, 4),
        "flood_detected": is_flood,
        "temperature": _TEMPERATURE,
        "optimal_threshold": _OPTIMAL_THRESHOLD,
        "model": "FloodCNN-MobileNetV2-Transfer (Calibrated)",
        "input_shape": f"{target_size[0]}x{target_size[1]}x3",
    }
