"""
Menyiapkan dataset Rice Image Dataset (Koklu, 2021).

Dataset asli: 75.000 citra (5 kelas x 15.000). Karena training dilakukan
di CPU, diambil subset acak berimbang sebanyak N citra per kelas, lalu dibagi
menjadi train / validation / test (70 / 15 / 15) secara stratified.

Pemakaian:
    python source_code/prepare_data.py --per-class 3000
"""
import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
SAMPLE_DIR = ROOT / "assets" / "samples"
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]


def find_class_root(raw_dir: Path) -> Path:
    """Cari folder yang berisi kelima folder kelas (lokasi bisa bersarang)."""
    for p in [raw_dir, *raw_dir.rglob("*")]:
        if p.is_dir() and all((p / c).is_dir() for c in CLASSES):
            return p
    raise FileNotFoundError(f"Folder kelas {CLASSES} tidak ditemukan di {raw_dir}")


def main(per_class: int, seed: int, val_ratio: float, test_ratio: float) -> None:
    random.seed(seed)
    src_root = find_class_root(RAW_DIR)
    print(f"Sumber data : {src_root}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    SAMPLE_DIR.mkdir(exist_ok=True)

    summary = {}
    for cls in CLASSES:
        files = sorted((src_root / cls).glob("*.jpg"))
        print(f"{cls:<10}: {len(files)} citra tersedia")
        chosen = random.sample(files, min(per_class, len(files)))

        n_test = int(len(chosen) * test_ratio)
        n_val = int(len(chosen) * val_ratio)
        splits = {
            "test": chosen[:n_test],
            "val": chosen[n_test:n_test + n_val],
            "train": chosen[n_test + n_val:],
        }
        for split, items in splits.items():
            dst = OUT_DIR / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, dst / f.name)
        summary[cls] = {k: len(v) for k, v in splits.items()}

        # 2 contoh citra test per kelas untuk demo di web
        for i, f in enumerate(splits["test"][:2], 1):
            shutil.copy2(f, SAMPLE_DIR / f"{cls}_{i}.jpg")

    print("\nRingkasan split:")
    print(f"{'Kelas':<10} {'train':>6} {'val':>6} {'test':>6}")
    for cls, s in summary.items():
        print(f"{cls:<10} {s['train']:>6} {s['val']:>6} {s['test']:>6}")
    total = sum(sum(s.values()) for s in summary.values())
    print(f"Total citra dipakai: {total}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    a = ap.parse_args()
    main(a.per_class, a.seed, a.val_ratio, a.test_ratio)
