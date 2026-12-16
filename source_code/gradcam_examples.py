"""
Membuat grid contoh Grad-CAM (1 citra per kelas) untuk kedua model.

Pemakaian:
    python source_code/gradcam_examples.py
Output:
    assets/gradcam_examples.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "streamlit_citra_uap"))
from gradcam import TARGET_LAYERS, compute_gradcam, overlay_heatmap  # noqa: E402
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
IMG_SIZE = 160


def main():
    models = {k: tf.keras.models.load_model(ROOT / "model" / f"{k}.keras")
              for k in ("cnn", "mobilenetv2")}
    titles = {"cnn": "CNN Custom", "mobilenetv2": "MobileNetV2"}
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(7.5, 12.5))
    for r, cls in enumerate(CLASSES):
        img = Image.open(ROOT / "assets" / "samples" / f"{cls}_1.jpg").convert("RGB")
        x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)[None]
        axes[r, 0].imshow(img); axes[r, 0].set_title(f"Asli: {cls}", fontsize=9)
        for c, key in enumerate(models, 1):
            cam, probs = compute_gradcam(models[key], x, TARGET_LAYERS[key])
            overlay, _ = overlay_heatmap(img, cam)
            pred = CLASSES[int(probs.argmax())]
            axes[r, c].imshow(overlay)
            axes[r, c].set_title(f"{titles[key]}: {pred} ({probs.max():.1%})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Grad-CAM: area yang menjadi dasar keputusan model", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "gradcam_examples.png", dpi=110)
    print("Tersimpan: assets/gradcam_examples.png")


if __name__ == "__main__":
    main()
