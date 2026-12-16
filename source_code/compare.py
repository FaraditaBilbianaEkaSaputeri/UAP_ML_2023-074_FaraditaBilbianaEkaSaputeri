"""
Membandingkan hasil kedua model (CNN custom vs MobileNetV2).

Pemakaian:
    python source_code/compare.py
Output:
    assets/comparison.md, assets/comparison.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "assets"
MODELS = {"cnn": "CNN Custom", "mobilenetv2": "MobileNetV2 (Transfer Learning)"}


def main():
    m = {k: json.loads((RESULT_DIR / k / "metrics.json").read_text()) for k in MODELS}

    rows = [
        ("Accuracy", "accuracy", "{:.2%}"),
        ("Precision (macro)", "precision_macro", "{:.2%}"),
        ("Recall (macro)", "recall_macro", "{:.2%}"),
        ("F1-score (macro)", "f1_macro", "{:.2%}"),
        ("Total parameter", "params", "{:,}"),
        ("Parameter dilatih", "trainable_params", "{:,}"),
        ("Ukuran file model (MB)", "model_size_mb", "{}"),
        ("Waktu training (menit, CPU)", "train_time_min", "{}"),
        ("Inferensi (ms/citra, CPU)", "inference_ms_per_image", "{}"),
        ("Epoch dijalankan", "epochs_run", "{}"),
    ]
    lines = ["| Metrik | " + " | ".join(MODELS.values()) + " |",
             "|---|" + "---|" * len(MODELS)]
    for label, key, fmt in rows:
        lines.append(f"| {label} | " + " | ".join(fmt.format(m[k][key]) for k in MODELS) + " |")
    table = "\n".join(lines)
    (RESULT_DIR / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    # Grafik batang metrik klasifikasi
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(keys)); w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#c8a165", "#3f7d4e"]
    for i, (k, name) in enumerate(MODELS.items()):
        vals = [m[k][kk] * 100 for kk in keys]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=name, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    lo = min(m[k][kk] for k in MODELS for kk in keys) * 100
    ax.set_ylim(max(0, lo - 3), 100.5)
    ax.set_xticks(x, labels); ax.set_ylabel("Skor (%)")
    ax.set_title("Perbandingan Performa pada Data Test")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "comparison.png", dpi=120)


if __name__ == "__main__":
    main()
