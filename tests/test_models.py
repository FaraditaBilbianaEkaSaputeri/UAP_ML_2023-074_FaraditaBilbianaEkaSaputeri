"""
Test otomatis untuk model, Grad-CAM, dan web app.

Jalankan:  pdm run test   (atau: python -m pytest -q)
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "streamlit_citra_uap"))
from gradcam import TARGET_LAYERS, compute_gradcam, overlay_heatmap  # noqa: E402

CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
IMG_SIZE = 160


@pytest.fixture(scope="module")
def models():
    return {k: tf.keras.models.load_model(ROOT / "model" / f"{k}.keras")
            for k in ("cnn", "mobilenetv2")}


def load_sample(name):
    img = Image.open(ROOT / "assets" / "samples" / f"{name}.jpg").convert("RGB")
    x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)[None]
    return img, x


@pytest.mark.parametrize("key", ["cnn", "mobilenetv2"])
def test_output_shape_and_softmax(models, key):
    _, x = load_sample("Basmati_1")
    p = models[key].predict(x, verbose=0)
    assert p.shape == (1, len(CLASSES))
    assert np.isclose(p.sum(), 1.0, atol=1e-4)


@pytest.mark.parametrize("key", ["cnn", "mobilenetv2"])
def test_gradcam_matches_prediction(models, key):
    _, x = load_sample("Ipsala_1")
    cam, probs = compute_gradcam(models[key], x, TARGET_LAYERS[key])
    assert cam.ndim == 2 and cam.min() >= 0 and cam.max() <= 1
    np.testing.assert_allclose(probs, models[key].predict(x, verbose=0)[0], atol=1e-4)


def test_overlay_keeps_image_size():
    img, _ = load_sample("Jasmine_1")
    overlay, heat = overlay_heatmap(img, np.random.rand(5, 5))
    assert overlay.size == img.size and heat.size == img.size


@pytest.mark.parametrize("key", ["cnn", "mobilenetv2"])
def test_sample_accuracy(models, key):
    """Minimal 9 dari 10 contoh citra (data test) diprediksi benar."""
    names = [f"{c}_{i}" for c in CLASSES for i in (1, 2)]
    x = np.concatenate([load_sample(n)[1] for n in names])
    pred = models[key].predict(x, verbose=0).argmax(1)
    correct = sum(CLASSES[p] == n.split("_")[0] for p, n in zip(pred, names))
    assert correct >= 9


def test_streamlit_app_runs():
    """Semua menu dashboard terbuka tanpa error, termasuk mode bandingkan dan sortir massal."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240)
    at.run()
    assert not at.exception
    menu = at.sidebar.radio[0]
    for option in menu.options:
        at.sidebar.radio[0].set_value(option).run()
        assert not at.exception, option
    pred = next(o for o in menu.options if "Klasifikasi" in o)
    at.sidebar.radio[0].set_value(pred).run()
    at.button_group[0].set_value("Bandingkan keduanya").run()
    assert not at.exception
