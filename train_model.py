"""
Train a lightweight MobileNetV2 CNN classifier ("Drone" vs "Background").

How it works:
1. Reads Pascal VOC XML annotations from `data/raw/drone_dataset_uav/`.
2. Extracts positive crops (actual drones) and negative crops (background patches
   that do not overlap any drone bounding box).
3. Splits the dataset 80% training / 20% validation (grouped by image to prevent leakage).
4. Uses MobileNetV2 (frozen ImageNet backbone) to extract features once, then trains
   a small classification head in just a few seconds on CPU.
5. Evaluates accuracy, precision, recall, F1-score, and saves both:
   - `models/drone_classifier.keras` (standard Keras model)
   - `models/drone_classifier.tflite` (ultra-fast CPU inference model)

Usage:
    python train_model.py
"""

from __future__ import annotations

import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_DIR = Path(__file__).resolve().parent / "data" / "raw" / "drone_dataset_uav"
MODELS_DIR = Path(__file__).resolve().parent / "models"
KERAS_MODEL_PATH = MODELS_DIR / "drone_classifier.keras"
TFLITE_MODEL_PATH = MODELS_DIR / "drone_classifier.tflite"

IMG_SIZE = 96
MOBILENET_ALPHA = 0.5
EPOCHS = 25
BATCH_SIZE = 32
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def crop_and_resize(image_rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop (x1, y1, x2, y2) from an RGB image and resize to IMG_SIZE x IMG_SIZE."""
    x1, y1, x2, y2 = box
    crop = image_rgb[y1:y2, x1:x2]
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def load_crops_from_voc(dataset_dir: Path) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Extract drone (1) and background (0) image crops from XML annotations."""
    xml_files = sorted(dataset_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotation files found in {dataset_dir}")

    images: list[np.ndarray] = []
    labels: list[int] = []
    image_groups: list[str] = []

    for xml_path in xml_files:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename = root.findtext("filename") or ""
        img_path = xml_path.with_name(filename) if filename else xml_path.with_suffix(".jpg")
        if not img_path.exists():
            img_path = xml_path.with_suffix(".jpg")
        if not img_path.exists():
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        gt_boxes: list[tuple[int, int, int, int]] = []
        for obj in root.findall("object"):
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            x1 = max(0, int(float(bnd.findtext("xmin", "0"))))
            y1 = max(0, int(float(bnd.findtext("ymin", "0"))))
            x2 = min(w, int(float(bnd.findtext("xmax", "0"))))
            y2 = min(h, int(float(bnd.findtext("ymax", "0"))))
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                gt_boxes.append((x1, y1, x2, y2))

        if not gt_boxes:
            continue

        group_id = xml_path.stem

        # 1. Positive samples (actual drone + slightly wider crop)
        for x1, y1, x2, y2 in gt_boxes:
            bw, bh = x2 - x1, y2 - y1
            pad_x = int(bw * 0.15)
            pad_y = int(bh * 0.15)
            px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            px2, py2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            images.append(crop_and_resize(rgb, (px1, py1, px2, py2)))
            labels.append(1)
            image_groups.append(group_id)

        # 2. Negative samples (random non-overlapping background patches)
        negatives_added = 0
        for _ in range(40):
            if negatives_added >= 2 * len(gt_boxes):
                break
            patch_w = random.randint(max(32, w // 10), max(64, w // 3))
            patch_h = random.randint(max(32, h // 10), max(64, h // 3))
            if w <= patch_w or h <= patch_h:
                continue
            nx1 = random.randint(0, w - patch_w)
            ny1 = random.randint(0, h - patch_h)
            cand = (nx1, ny1, nx1 + patch_w, ny1 + patch_h)
            if all(compute_iou(cand, gt) < 0.05 for gt in gt_boxes):
                images.append(crop_and_resize(rgb, cand))
                labels.append(0)
                image_groups.append(group_id)
                negatives_added += 1

    # Add synthetic plain sky & cloud patches so empty sky/clouds are classified as Background (0)
    for idx in range(30):
        sky = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        blue_val = random.randint(150, 225)
        sky[:, :] = (random.randint(90, 150), random.randint(135, 195), blue_val)
        if idx % 2 == 0:
            cv2.ellipse(
                sky,
                (random.randint(20, 75), random.randint(20, 75)),
                (random.randint(18, 40), random.randint(10, 22)),
                0,
                0,
                360,
                (235, 238, 242),
                -1,
            )
        images.append(sky)
        labels.append(0)
        image_groups.append(f"synthetic_sky_{idx // 5}")

    return images, labels, image_groups


def split_train_val(
    images: list[np.ndarray],
    labels: list[int],
    groups: list[str],
    val_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split samples by source image group so train and val share zero source images."""
    unique_groups = sorted(set(groups))
    random.shuffle(unique_groups)
    val_count = max(1, int(len(unique_groups) * val_ratio))
    val_groups = set(unique_groups[:val_count])

    x_train, y_train, x_val, y_val = [], [], [], []
    for img, lbl, grp in zip(images, labels, groups):
        if grp in val_groups:
            x_val.append(img)
            y_val.append(lbl)
        else:
            x_train.append(img)
            y_train.append(lbl)

    return (
        np.array(x_train, dtype=np.float32),
        np.array(y_train, dtype=np.float32),
        np.array(x_val, dtype=np.float32),
        np.array(y_val, dtype=np.float32),
    )


def build_feature_extractor() -> keras.Model:
    """Create a frozen MobileNetV2 feature extractor (outputs 1280-dim feature vector)."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="rgb_image")
    # Rescale [0, 255] -> [-1, 1] as expected by MobileNetV2
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)

    try:
        base = keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            alpha=MOBILENET_ALPHA,
            include_top=False,
            weights="imagenet",
        )
    except Exception:
        print("Warning: Could not load ImageNet weights; using random MobileNetV2 weights.")
        base = keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3),
            alpha=MOBILENET_ALPHA,
            include_top=False,
            weights=None,
        )

    base.trainable = False
    x = base(x, training=False)
    outputs = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_features")


def build_classifier_head(feature_dim: int) -> keras.Model:
    """Small neural network head trained on top of MobileNetV2 features."""
    feat_in = keras.Input(shape=(feature_dim,), name="features")
    x = layers.Dropout(0.3)(feat_in)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid", name="drone_probability")(x)

    head = keras.Model(inputs=feat_in, outputs=out, name="drone_head")
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return head


def augment_training_images(
    x_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fast OpenCV horizontal-flip augmentation to double training samples."""
    flipped = x_train[:, :, ::-1, :]  # mirror horizontally
    x_aug = np.concatenate([x_train, flipped], axis=0)
    y_aug = np.concatenate([y_train, y_train], axis=0)
    return x_aug, y_aug


def main() -> None:
    set_seed()
    print(f"Loading drone dataset from: {DATASET_DIR}")
    images, labels, groups = load_crops_from_voc(DATASET_DIR)

    x_train, y_train, x_val, y_val = split_train_val(images, labels, groups, val_ratio=0.2)
    x_train, y_train = augment_training_images(x_train, y_train)

    print(
        f"Dataset ready -> Train samples: {len(x_train)} "
        f"(drones={int(y_train.sum())}, bg={int((y_train == 0).sum())}) | "
        f"Val samples: {len(x_val)} "
        f"(drones={int(y_val.sum())}, bg={int((y_val == 0).sum())})"
    )

    # Transfer-learning speedup: extract MobileNetV2 features once instead of every epoch
    print("\nExtracting MobileNetV2 features (one-time pass)...")
    feature_extractor = build_feature_extractor()
    f_train = feature_extractor.predict(x_train, batch_size=BATCH_SIZE, verbose=0)
    f_val = feature_extractor.predict(x_val, batch_size=BATCH_SIZE, verbose=0)

    head = build_classifier_head(feature_dim=f_train.shape[1])

    # Balance class weights in case negatives outnumber positives
    pos_count = max(1, int(y_train.sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    class_weight = {
        0: len(y_train) / (2.0 * neg_count),
        1: len(y_train) / (2.0 * pos_count),
    }

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        )
    ]

    print("Training classifier head...")
    head.fit(
        f_train,
        y_train,
        validation_data=(f_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # Combine feature extractor + trained head into one clean end-to-end model
    full_inputs = feature_extractor.input
    full_outputs = head(feature_extractor.output)
    full_model = keras.Model(inputs=full_inputs, outputs=full_outputs, name="drone_classifier")

    # Evaluate on validation set
    probs = head.predict(f_val, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    y_true = y_val.astype(int)

    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))

    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    print("\n--- Validation Results ---")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1-Score : {f1 * 100:.2f}%")
    print(f"Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    full_model.save(KERAS_MODEL_PATH)
    print(f"\nSaved Keras model : {KERAS_MODEL_PATH}")

    converter = tf.lite.TFLiteConverter.from_keras_model(full_model)
    TFLITE_MODEL_PATH.write_bytes(converter.convert())
    print(f"Saved TFLite model: {TFLITE_MODEL_PATH}")


if __name__ == "__main__":
    main()
