"""
Training & evaluasi 2 model deep learning untuk klasifikasi varietas beras.

  1. CNN custom (dibangun dari nol)
  2. MobileNetV2 (transfer learning dari ImageNet + fine-tuning)

Pemakaian:
    python source_code/train.py --model cnn
    python source_code/train.py --model mobilenetv2

Output:
    model/<nama>.keras
    assets/<nama>/metrics.json, history.json, classification_report.txt,
                   confusion_matrix.png, training_curves.png
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "model"
RESULT_DIR = ROOT / "assets"
IMG_SIZE = 160
BATCH = 32
SEED = 42
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

tf.keras.utils.set_random_seed(SEED)
layers = tf.keras.layers


# ----------------------------------------------------------------------------- data
def load_datasets(fill_mode: str = "constant"):
    common = dict(image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
                  label_mode="categorical", class_names=CLASSES)
    train = tf.keras.utils.image_dataset_from_directory(DATA_DIR / "train", shuffle=True,
                                                        seed=SEED, **common)
    val = tf.keras.utils.image_dataset_from_directory(DATA_DIR / "val", shuffle=False, **common)
    test = tf.keras.utils.image_dataset_from_directory(DATA_DIR / "test", shuffle=False, **common)

    # Augmentasi on-the-fly (hanya data latih): butir beras bisa muncul
    # dalam orientasi apa pun, jadi flip, rotasi, dan zoom tetap realistis.
    # fill_mode menentukan cara mengisi area kosong hasil rotasi/zoom:
    #   "reflect"  -> memantulkan isi citra (default Keras)
    #   "constant" -> diisi hitam, sama dengan latar asli dataset
    # Keduanya diuji (lihat README bagian eksperimen).
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15, fill_mode=fill_mode, fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode=fill_mode, fill_value=0.0),
    ], name="augmentation")

    AUTOTUNE = tf.data.AUTOTUNE
    train = train.map(lambda x, y: (augment(x, training=True), y),
                      num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    return train, val.cache().prefetch(AUTOTUNE), test.cache().prefetch(AUTOTUNE)


# ----------------------------------------------------------------------------- models
def conv_block(x, filters, name, act_name=None):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation("relu", name=act_name or f"{name}_relu")(x)


def build_cnn():
    """CNN custom 4 blok konvolusi, ringan (~0,4 juta parameter)."""
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inp)
    x = conv_block(x, 32, "b1");  x = layers.MaxPooling2D(name="b1_pool")(x)
    x = conv_block(x, 64, "b2");  x = layers.MaxPooling2D(name="b2_pool")(x)
    x = conv_block(x, 128, "b3"); x = layers.MaxPooling2D(name="b3_pool")(x)
    x = conv_block(x, 256, "b4", act_name="last_conv_act")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    out = layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)
    return tf.keras.Model(inp, out, name="cnn_custom")


def build_mobilenetv2():
    """MobileNetV2 pretrained ImageNet sebagai feature extractor + head klasifikasi."""
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                                             include_top=False, weights="imagenet")
    base.trainable = False
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1, name="preprocess")(inp)  # skala [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop1")(x)
    out = layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)
    return tf.keras.Model(inp, out, name="mobilenetv2_transfer"), base


# ----------------------------------------------------------------------------- training
def callbacks(path):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2,
                                             min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(path, monitor="val_accuracy",
                                           save_best_only=True, verbose=0),
    ]


def merge_hist(*hists):
    out = {}
    for h in hists:
        for k, v in h.history.items():
            if k == "learning_rate":
                continue
            out.setdefault(k, []).extend(float(i) for i in v)
    return out


def train(model_name: str, epochs: int, fine_tune_epochs: int,
          fine_tune_layers: int = 60, fine_tune_lr: float = 1e-4,
          lr: float = 1e-3, fill_mode: str = "constant"):
    train_ds, val_ds, test_ds = load_datasets(fill_mode)
    MODEL_DIR.mkdir(exist_ok=True)
    out_dir = RESULT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{model_name}.keras"

    t0 = time.time()
    if model_name == "cnn":
        model = build_cnn()
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        model.summary()
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                      callbacks=callbacks(model_path))
        history = merge_hist(h)
        fine_tune_start = None
    else:
        model, base = build_mobilenetv2()
        # Tahap 1: latih head saja (base dibekukan)
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        model.summary()
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                       callbacks=callbacks(model_path))
        # Tahap 2: fine-tuning N layer teratas MobileNetV2 dengan learning rate kecil
        base.trainable = True
        for layer in base.layers[:-fine_tune_layers]:
            layer.trainable = False
        for layer in base.layers:  # BatchNorm tetap dibekukan agar statistik stabil
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(fine_tune_lr),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                       callbacks=callbacks(model_path))
        history = merge_hist(h1, h2)
        fine_tune_start = len(h1.history["loss"])
    train_time = time.time() - t0

    # Pakai bobot terbaik (val_accuracy) yang disimpan checkpoint
    model = tf.keras.models.load_model(model_path)
    evaluate(model, model_name, test_ds, history, fine_tune_start, train_time, model_path, out_dir)


# ----------------------------------------------------------------------------- evaluation
def save_eval_details(y_true, y_pred, out_dir):
    """Simpan confusion matrix & classification report (format JSON) untuk dashboard."""
    rep = classification_report(y_true, y_pred, target_names=CLASSES, digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()
    (out_dir / "evaluation.json").write_text(json.dumps(
        {"classes": CLASSES, "confusion_matrix": cm, "report": rep}, indent=2))


def evaluate(model, model_name, test_ds, history, fine_tune_start, train_time, model_path, out_dir):
    y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])
    model.predict(next(iter(test_ds))[0], verbose=0)  # warm-up agar waktu inferensi adil
    t0 = time.time()
    probs = model.predict(test_ds, verbose=0)
    infer_ms = (time.time() - t0) / len(y_true) * 1000
    y_pred = probs.argmax(axis=1)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "test_samples": int(len(y_true)),
        "params": int(model.count_params()),
        "trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "model_size_mb": round(model_path.stat().st_size / 1e6, 2),
        "train_time_min": round(train_time / 60, 1),
        "inference_ms_per_image": round(infer_ms, 2),
        "epochs_run": len(history["loss"]),
        "img_size": IMG_SIZE,
        "fine_tune_start": fine_tune_start,
    }
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    print("\n" + report)
    print(json.dumps(metrics, indent=2))

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "classification_report.txt").write_text(report)
    save_eval_details(y_true, y_pred, out_dir)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120); plt.close(fig)

    # Kurva training
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "accuracy", "Akurasi"), (axes[1], "loss", "Loss")]:
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        if fine_tune_start:
            ax.axvline(fine_tune_start - 0.5, ls="--", c="gray", label="mulai fine-tuning")
        ax.set_title(f"{title} - {model_name}"); ax.set_xlabel("Epoch"); ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "mobilenetv2"], required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--fine-tune-epochs", type=int, default=10)
    ap.add_argument("--fine-tune-layers", type=int, default=60)
    ap.add_argument("--fine-tune-lr", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fill-mode", choices=["reflect", "constant"], default="constant")
    a = ap.parse_args()
    train(a.model, a.epochs, a.fine_tune_epochs, a.fine_tune_layers, a.fine_tune_lr,
          a.lr, a.fill_mode)
