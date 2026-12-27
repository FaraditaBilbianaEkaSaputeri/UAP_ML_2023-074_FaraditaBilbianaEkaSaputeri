"""Analisis kesalahan model final pada data test.

Menghitung rata-rata keyakinan (confidence) prediksi benar vs salah, sebaran kesalahan
per tingkat keyakinan, pasangan kelas yang paling sering tertukar, dan menyimpan grid
contoh citra yang salah diklasifikasi.

Output: assets/<model>/error_analysis.json dan assets/<model>/misclassified.png
Jalankan: pdm run error-analysis
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "test"
MODEL_DIR = ROOT / "model"
RESULT_DIR = ROOT / "assets"
IMG_SIZE = 160
MODELS = {"cnn": "CNN Custom", "mobilenetv2": "MobileNetV2"}


def analyse(key: str, label: str):
    ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=32,
        label_mode="categorical", shuffle=False)
    classes = ds.class_names
    paths = ds.file_paths
    model = tf.keras.models.load_model(MODEL_DIR / f"{key}.keras", compile=False)
    y_true = np.concatenate([np.argmax(y, 1) for _, y in ds])
    prob = model.predict(ds, verbose=0)
    y_pred = prob.argmax(1)
    conf = prob.max(1)
    ok = y_true == y_pred
    wrong = np.where(~ok)[0]

    buckets = {"rendah (< 0,6)": int((conf[wrong] < 0.6).sum()),
               "sedang (0,6 - 0,8)": int(((conf[wrong] >= 0.6) & (conf[wrong] < 0.8)).sum()),
               "tinggi (>= 0,8)": int((conf[wrong] >= 0.8).sum())}
    pairs = Counter((classes[y_true[i]], classes[y_pred[i]]) for i in wrong)
    summary = {
        "model": key,
        "test_samples": int(len(y_true)),
        "errors": int(len(wrong)),
        "mean_conf_correct": float(conf[ok].mean()),
        "mean_conf_wrong": float(conf[wrong].mean()) if len(wrong) else None,
        "error_by_confidence": buckets,
        "top_confusions": [
            {"true": t, "pred": p, "count": c,
             "mean_conf": float(conf[[i for i in wrong
                                       if classes[y_true[i]] == t and classes[y_pred[i]] == p]].mean())}
            for (t, p), c in pairs.most_common(6)],
    }
    out = RESULT_DIR / key
    (out / "error_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    show = wrong[np.argsort(-conf[wrong])][:10]
    fig, axes = plt.subplots(2, 5, figsize=(13, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), show):
        img = tf.keras.utils.load_img(paths[i], target_size=(IMG_SIZE, IMG_SIZE))
        ax.imshow(img)
        ax.set_title(f"Asli: {classes[y_true[i]]}\nPrediksi: {classes[y_pred[i]]} ({conf[i]:.0%})",
                     fontsize=10, color="#a33")
    fig.suptitle(f"{label}: contoh citra salah klasifikasi (keyakinan tertinggi)", fontsize=13)
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out / "misclassified.png", dpi=110)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    for k, v in MODELS.items():
        analyse(k, v)
