"""
RiceVision — Web AI klasifikasi varietas beras (Arborio, Basmati, Ipsala, Jasmine, Karacadag)
dengan perbandingan CNN Custom vs MobileNetV2 dan penjelasan visual Grad-CAM.

Jalankan:  streamlit run app.py
"""
import io
import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "streamlit_citra_uap"))
from gradcam import TARGET_LAYERS, compute_gradcam, overlay_heatmap  # noqa: E402

IMG_SIZE = 160
CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
MODEL_FILES = {"cnn": ROOT / "model" / "cnn.keras",
               "mobilenetv2": ROOT / "model" / "mobilenetv2.keras"}
MODEL_LABELS = {"cnn": "CNN Custom", "mobilenetv2": "MobileNetV2"}
SAMPLE_DIR = ROOT / "assets" / "samples"
RESULT_DIR = ROOT / "assets"
LOW_CONF = 0.60

RICE_INFO = {
    "Arborio": {
        "emoji": "🇮🇹", "asal": "Italia (Lembah Po)",
        "ciri": "Butir pendek-sedang, gemuk dan oval, kadar amilopektin tinggi.",
        "olahan": "Risotto, arancini, puding nasi — teksturnya creamy.",
    },
    "Basmati": {
        "emoji": "🇮🇳", "asal": "India & Pakistan (kaki Himalaya)",
        "ciri": "Butir sangat panjang dan ramping, aromatik, memanjang saat dimasak.",
        "olahan": "Biryani, nasi kebuli, pilaf — nasinya pera dan terpisah.",
    },
    "Ipsala": {
        "emoji": "🇹🇷", "asal": "Turki (distrik İpsala, Edirne)",
        "ciri": "Butir besar dan lebar, berwarna putih bersih.",
        "olahan": "Pilav (nasi pilaf khas Turki).",
    },
    "Jasmine": {
        "emoji": "🇹🇭", "asal": "Thailand (Hom Mali)",
        "ciri": "Butir panjang, ujung meruncing, beraroma pandan/melati.",
        "olahan": "Nasi putih pendamping masakan Asia Tenggara — pulen dan wangi.",
    },
    "Karacadag": {
        "emoji": "🇹🇷", "asal": "Turki tenggara (wilayah Karacadağ, Diyarbakır)",
        "ciri": "Butir pendek dan membulat, varietas lokal tradisional.",
        "olahan": "Pilav dan hidangan nasi tradisional Anatolia.",
    },
}

# ----------------------------------------------------------------------------- page & style
st.set_page_config(page_title="RiceVision — Klasifikasi Varietas Beras", page_icon="🌾",
                   layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg,#2f5d3a 0%,#4f8a4b 55%,#c8a165 100%);
       padding: 1.6rem 2rem; border-radius: 18px; color: #fff; margin-bottom: 1.2rem;}
.hero h1 {margin: 0; font-size: 2.1rem; color:#fff;}
.hero p {margin: .35rem 0 0; opacity: .92; font-size: 1.02rem;}
.card {background: #fbf8f1; border: 1px solid #e8dfcc; border-radius: 14px;
       padding: 1rem 1.2rem; margin-bottom: .8rem; color:#2b2b2b;}
.pred {font-size: 1.9rem; font-weight: 700; color: #2f5d3a; margin: 0;}
.conf {font-size: 1rem; color: #6b5a3a;}
.tag {display:inline-block; background:#2f5d3a; color:#fff; border-radius:999px;
      padding:.1rem .7rem; font-size:.8rem; margin-right:.3rem;}
.small {font-size: .86rem; color:#5c5c5c;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌾 RiceVision</h1>
  <p>Klasifikasi 5 varietas beras dari citra butir dengan <b>CNN Custom</b> vs
  <b>MobileNetV2</b>, lengkap dengan penjelasan visual <b>Grad-CAM</b> (Explainable AI).</p>
</div>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Memuat model...")
def load_model(key: str):
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_FILES[key])


def preprocess(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
                     dtype=np.float32)
    return arr[None, ...]  # model sudah memiliki layer rescaling sendiri


def predict(key: str, img: Image.Image):
    model = load_model(key)
    t0 = time.time()
    cam, probs = compute_gradcam(model, preprocess(img), TARGET_LAYERS[key])
    ms = (time.time() - t0) * 1000
    return probs, cam, ms


def prob_chart(probs: np.ndarray):
    df = pd.DataFrame({"Varietas": CLASSES, "Probabilitas": probs * 100})
    top = CLASSES[int(np.argmax(probs))]
    return (alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
        y=alt.Y("Varietas:N", sort="-x", title=None),
        color=alt.condition(alt.datum.Varietas == top, alt.value("#2f5d3a"),
                            alt.value("#d9cdb3")),
        tooltip=["Varietas", alt.Tooltip("Probabilitas:Q", format=".2f")],
    ).properties(height=190))


def show_result(key: str, img: Image.Image, alpha: float):
    probs, cam, ms = predict(key, img)
    idx = int(np.argmax(probs)); label = CLASSES[idx]; conf = float(probs[idx])
    info = RICE_INFO[label]

    st.markdown(f"""
    <div class="card">
      <span class="tag">{MODEL_LABELS[key]}</span><span class="small">⏱ {ms:.0f} ms</span>
      <p class="pred">{info['emoji']} {label}</p>
      <span class="conf">Keyakinan model: <b>{conf:.2%}</b></span>
    </div>""", unsafe_allow_html=True)
    if conf < LOW_CONF:
        st.warning("Keyakinan rendah. Pastikan citra berisi **satu butir beras** dengan "
                   "latar belakang gelap seperti data latih.")

    st.altair_chart(prob_chart(probs), width="stretch")

    overlay, heat = overlay_heatmap(img, cam, alpha)
    c1, c2, c3 = st.columns(3)
    c1.image(img, caption="Citra asli", width="stretch")
    c2.image(heat, caption="Heatmap Grad-CAM", width="stretch")
    c3.image(overlay, caption="Overlay", width="stretch")
    st.caption("🔴 Merah = area yang paling memengaruhi keputusan model, "
               "🔵 biru = area yang hampir tidak berpengaruh.")
    return label, conf


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    mode = st.radio("Model", ["MobileNetV2", "CNN Custom", "Bandingkan keduanya"], index=0)
    alpha = st.slider("Transparansi heatmap Grad-CAM", 0.1, 0.9, 0.45, 0.05)
    st.divider()
    st.markdown("**Dataset:** Rice Image Dataset (Koklu dkk., 2021) — Kaggle")
    st.markdown("**Kelas:** " + ", ".join(CLASSES))
    st.caption("UAP Machine Learning 2026 — Laboratorium Informatika UMM")

selected = {"MobileNetV2": ["mobilenetv2"], "CNN Custom": ["cnn"],
            "Bandingkan keduanya": ["cnn", "mobilenetv2"]}[mode]

tab_pred, tab_batch, tab_perf, tab_info = st.tabs(
    ["🔍 Prediksi", "📦 Prediksi Batch", "📊 Performa Model", "🌾 Tentang Varietas"])

# ----------------------------------------------------------------------------- tab: prediksi
with tab_pred:
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        st.subheader("1. Pilih citra")
        source = st.radio("Sumber citra", ["Contoh dari dataset", "Unggah sendiri"],
                          horizontal=True, label_visibility="collapsed")
        img = None
        if source == "Unggah sendiri":
            up = st.file_uploader("Unggah citra butir beras (JPG/PNG)",
                                  type=["jpg", "jpeg", "png"])
            if up:
                img = Image.open(up).convert("RGB")
        else:
            samples = sorted(SAMPLE_DIR.glob("*.jpg"))
            name = st.selectbox("Contoh citra (data test)", [p.stem for p in samples])
            img = Image.open(SAMPLE_DIR / f"{name}.jpg").convert("RGB")
            st.caption(f"Label sebenarnya: **{name.split('_')[0]}**")
        if img is not None:
            st.image(img, width=220)

    with right:
        st.subheader("2. Hasil prediksi & penjelasan")
        if img is None:
            st.info("Unggah citra atau pilih contoh di sebelah kiri.")
        elif len(selected) == 1:
            show_result(selected[0], img, alpha)
        else:
            cols = st.columns(2, gap="medium")
            outs = []
            for col, key in zip(cols, selected):
                with col:
                    outs.append(show_result(key, img, alpha))
            if outs[0][0] == outs[1][0]:
                st.success(f"Kedua model sepakat: **{outs[0][0]}**")
            else:
                st.error(f"Model berbeda pendapat: CNN → **{outs[0][0]}**, "
                         f"MobileNetV2 → **{outs[1][0]}**")

# ----------------------------------------------------------------------------- tab: batch
with tab_batch:
    st.subheader("Klasifikasi banyak citra sekaligus")
    batch_key = st.selectbox("Model untuk batch", list(MODEL_LABELS),
                             format_func=MODEL_LABELS.get, index=1)
    files = st.file_uploader("Unggah beberapa citra", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="batch")
    if files:
        model = load_model(batch_key)
        imgs = [Image.open(f).convert("RGB") for f in files]
        x = np.concatenate([preprocess(i) for i in imgs])
        probs = model.predict(x, verbose=0)
        df = pd.DataFrame({
            "File": [f.name for f in files],
            "Prediksi": [CLASSES[i] for i in probs.argmax(1)],
            "Keyakinan (%)": (probs.max(1) * 100).round(2),
        })
        for i, c in enumerate(CLASSES):
            df[f"P({c}) %"] = (probs[:, i] * 100).round(2)
        c1, c2 = st.columns([2, 1])
        c1.dataframe(df, width="stretch", hide_index=True)
        dist = df["Prediksi"].value_counts().rename_axis("Varietas").reset_index(name="Jumlah")
        c2.altair_chart(alt.Chart(dist).mark_arc(innerRadius=50).encode(
            theta="Jumlah:Q", color=alt.Color("Varietas:N", scale=alt.Scale(scheme="goldgreen")),
            tooltip=["Varietas", "Jumlah"]).properties(height=260), width="stretch")
        st.download_button("⬇️ Unduh hasil (CSV)", df.to_csv(index=False).encode(),
                           "hasil_prediksi_beras.csv", "text/csv")
        st.markdown("**Galeri hasil**")
        gcols = st.columns(6)
        for i, (im, row) in enumerate(zip(imgs, df.itertuples())):
            gcols[i % 6].image(im, caption=f"{row.Prediksi} ({row[3]:.1f}%)",
                               width="stretch")

# ----------------------------------------------------------------------------- tab: performa
with tab_perf:
    st.subheader("Perbandingan CNN Custom vs MobileNetV2 (data test)")
    metric_files = {k: RESULT_DIR / k / "metrics.json" for k in MODEL_LABELS}
    if all(p.exists() for p in metric_files.values()):
        mets = {k: json.loads(p.read_text()) for k, p in metric_files.items()}
        cols = st.columns(4)
        for col, (lbl, key) in zip(cols, [("Accuracy", "accuracy"),
                                          ("F1-score", "f1_macro"),
                                          ("Ukuran model", "model_size_mb"),
                                          ("Inferensi", "inference_ms_per_image")]):
            a, b = mets["cnn"][key], mets["mobilenetv2"][key]
            if key in ("accuracy", "f1_macro"):
                col.metric(lbl + " (MobileNetV2)", f"{b:.2%}", f"{(b - a) * 100:+.2f} poin vs CNN")
            elif key == "model_size_mb":
                col.metric(lbl + " (MobileNetV2)", f"{b} MB", f"CNN: {a} MB", delta_color="off")
            else:
                col.metric(lbl + " (MobileNetV2)", f"{b} ms", f"CNN: {a} ms", delta_color="off")
        if (RESULT_DIR / "comparison.png").exists():
            st.image(str(RESULT_DIR / "comparison.png"))
        if (RESULT_DIR / "comparison.md").exists():
            st.markdown((RESULT_DIR / "comparison.md").read_text(encoding="utf-8"))
        for key, lbl in MODEL_LABELS.items():
            with st.expander(f"Detail {lbl}"):
                c1, c2 = st.columns([1.4, 1])
                c1.image(str(RESULT_DIR / key / "training_curves.png"))
                c2.image(str(RESULT_DIR / key / "confusion_matrix.png"))
                st.code((RESULT_DIR / key / "classification_report.txt").read_text(),
                        language="text")
    else:
        st.info("Hasil evaluasi belum tersedia. Jalankan `python source_code/train.py` terlebih dahulu.")

# ----------------------------------------------------------------------------- tab: info
with tab_info:
    st.subheader("Mengenal 5 varietas beras dalam dataset")
    cols = st.columns(5)
    for col, cls in zip(cols, CLASSES):
        info = RICE_INFO[cls]
        with col:
            sample = SAMPLE_DIR / f"{cls}_1.jpg"
            if sample.exists():
                st.image(str(sample), width="stretch")
            st.markdown(f"""<div class="card"><b>{info['emoji']} {cls}</b><br>
            <span class="small"><b>Asal:</b> {info['asal']}<br><b>Ciri:</b> {info['ciri']}<br>
            <b>Olahan:</b> {info['olahan']}</span></div>""", unsafe_allow_html=True)
    st.markdown("""
**Mengapa penting?** Identifikasi varietas beras secara otomatis membantu kontrol mutu,
mencegah pemalsuan/pencampuran varietas premium (mis. Basmati oplosan), dan mempercepat
proses sortir di industri penggilingan dibandingkan pemeriksaan visual manual.
""")
