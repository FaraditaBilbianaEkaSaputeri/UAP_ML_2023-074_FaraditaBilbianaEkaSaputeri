"""
Grad-CAM (Gradient-weighted Class Activation Mapping) untuk kedua model.

Ide dasar (Selvaraju dkk., 2017):
  1. Ambil feature map A^k dari layer konvolusi terakhir.
  2. Hitung gradien skor kelas y^c terhadap A^k.
  3. Bobot alpha_k = rata-rata global gradien pada channel k.
  4. Heatmap = ReLU( sum_k alpha_k * A^k ), lalu dinormalisasi 0..1.

Kedua model di proyek ini berbentuk linear (layer tersusun berurutan), jadi
forward pass bisa dijalankan layer demi layer sambil "menangkap" output
layer target di dalam GradientTape.
"""
import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image

# Layer target Grad-CAM untuk tiap model:
#  - CNN custom  : aktivasi ReLU konvolusi terakhir ("last_conv_act")
#  - MobileNetV2 : seluruh backbone (sub-model) -> outputnya = feature map konvolusi
#                  terakhir MobileNetV2 (out_relu). None = cari sub-model otomatis.
TARGET_LAYERS = {
    "cnn": "last_conv_act",
    "mobilenetv2": None,
}


def resolve_target(model: tf.keras.Model, target_layer: str | None) -> str:
    """Kembalikan nama layer target; bila None, pakai sub-model (backbone) pertama."""
    if target_layer is not None:
        return target_layer
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer.name
    raise ValueError("Model tidak memiliki backbone (sub-model)")


def compute_gradcam(model: tf.keras.Model, img_batch: np.ndarray, target_layer: str | None,
                    class_index: int | None = None):
    """Mengembalikan (heatmap 2D 0..1, probabilitas prediksi)."""
    target_layer = resolve_target(model, target_layer)
    x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
    conv_out = None
    with tf.GradientTape() as tape:
        h = x
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            h = layer(h, training=False)
            if layer.name == target_layer:
                conv_out = h
                tape.watch(conv_out)
        preds = h
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]

    if conv_out is None:
        raise ValueError(f"Layer '{target_layer}' tidak ditemukan di model")

    grads = tape.gradient(score, conv_out)               # (1, H, W, C)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))      # (C,)
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)  # (H, W)
    cam = tf.nn.relu(cam).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, preds.numpy()[0]


def overlay_heatmap(original: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Menumpuk heatmap (colormap jet) di atas citra asli. Mengembalikan (overlay, heatmap)."""
    original = original.convert("RGB")
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(original.size, Image.BILINEAR)
    cam_arr = np.asarray(cam_img) / 255.0
    heat = np.uint8(colormaps["jet"](cam_arr)[..., :3] * 255)
    heat_img = Image.fromarray(heat)
    overlay = Image.blend(original, heat_img, alpha)
    return overlay, heat_img
