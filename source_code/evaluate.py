"""
Evaluasi ulang model final pada data test (tanpa training ulang).

Berguna untuk memperbarui metrik/grafik dengan kondisi pengukuran yang sama
(mis. waktu inferensi diukur setelah warm-up, pada mesin yang sedang idle).

Pemakaian:
    python source_code/evaluate.py                # kedua model
    python source_code/evaluate.py --model cnn
"""
import argparse
import json

import tensorflow as tf

from train import MODEL_DIR, RESULT_DIR, evaluate, load_datasets


def main(names):
    _, _, test_ds = load_datasets()
    for name in names:
        out_dir = RESULT_DIR / name
        old = json.loads((out_dir / "metrics.json").read_text())
        history = json.loads((out_dir / "history.json").read_text())
        model_path = MODEL_DIR / f"{name}.keras"
        model = tf.keras.models.load_model(model_path)
        evaluate(model, name, test_ds, history, old.get("fine_tune_start"),
                 old["train_time_min"] * 60, model_path, out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "mobilenetv2"], nargs="*",
                    default=["cnn", "mobilenetv2"])
    main(ap.parse_args().model)
