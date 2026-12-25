"""
RiceVision Lab - Web AI klasifikasi varietas beras (Arborio, Basmati, Ipsala, Jasmine, Karacadag)
dengan perbandingan CNN Custom vs MobileNetV2 dan penjelasan visual Grad-CAM.
Gaya tampilan mengikuti dashboard Modul 6 (ML Candy Lab).

Jalankan:  streamlit run app.py   (atau: pdm run app)
"""
import base64
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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

st.set_page_config(page_title="RiceVision Lab", page_icon=":material/grain:", layout="wide",
                   initial_sidebar_state="expanded")

# ======================================================================
# WARNA: tema pertanian (hijau daun, hijau sawah, kuning padi, coklat jerami)
# ======================================================================
INK, CREAM, SIDE = "#1f3324", "#f6f2e4", "#2f5d3a"
LEAF, GOLD, FIELD, SAGE, OLIVE, STRAW = "#8cc152", "#e3b448", "#4f9a5f", "#a3b18a", "#6b8f47", "#c49a6c"
SOFT = {LEAF: "#e6f2d8", GOLD: "#f8ecc9", FIELD: "#dcefe0", SAGE: "#eaeee2", OLIVE: "#e3ebd6", STRAW: "#f1e6d8"}
CLASS_COLOR = {"Arborio": STRAW, "Basmati": GOLD, "Ipsala": LEAF, "Jasmine": FIELD, "Karacadag": OLIVE}
MODEL_COLOR = {"cnn": GOLD, "mobilenetv2": FIELD}

RICE_INFO = {
    "Arborio": {"asal": "Italia (Lembah Po)",
                "ciri": "Butir pendek-sedang, gemuk dan oval, kadar amilopektin tinggi.",
                "olahan": "Risotto, arancini, puding nasi. Teksturnya creamy.",
                "shape": (137.4, 71.1, 1.9)},
    "Basmati": {"asal": "India dan Pakistan (kaki Himalaya)",
                "ciri": "Butir sangat panjang dan ramping, aromatik, memanjang saat dimasak.",
                "olahan": "Biryani, nasi kebuli, pilaf. Nasinya pera dan terpisah.",
                "shape": (202.4, 48.5, 4.2)},
    "Ipsala": {"asal": "Turki (distrik Ipsala, Edirne)",
               "ciri": "Butir paling besar dan lebar, berwarna putih bersih.",
               "olahan": "Pilav (nasi pilaf khas Turki).",
               "shape": (198.1, 92.7, 2.1)},
    "Jasmine": {"asal": "Thailand (Hom Mali)",
                "ciri": "Butir panjang, ujung meruncing, beraroma pandan/melati.",
                "olahan": "Nasi putih pendamping masakan Asia Tenggara. Pulen dan wangi.",
                "shape": (145.5, 47.8, 3.1)},
    "Karacadag": {"asal": "Turki tenggara (wilayah Karacadag, Diyarbakir)",
                  "ciri": "Butir pendek dan membulat, varietas lokal tradisional.",
                  "olahan": "Pilav dan hidangan nasi tradisional Anatolia.",
                  "shape": (114.2, 72.2, 1.6)},
}


def uri_svg(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def html(s: str) -> str:
    """Rapikan HTML (hapus indentasi) agar tidak dianggap blok kode oleh Markdown."""
    return "\n".join(line.strip() for line in s.strip().splitlines())


# ---------- ilustrasi (SVG buatan sendiri, gaya flat dengan garis tebal) ----------
_S = f'stroke="{INK}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"'


def _grain(cx, cy, rx, ry, rot, fill="white"):
    return f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({rot} {cx} {cy})" fill="{fill}" {_S}/>'


ART_HOME = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<rect x="14" y="22" width="96" height="110" rx="14" fill="white" {_S}/>
{_grain(46, 60, 22, 10, -30)}{_grain(80, 92, 26, 8, 25)}{_grain(44, 106, 16, 11, 10)}
<rect x="120" y="14" width="88" height="54" rx="14" fill="{GOLD}" {_S}/>
<polygon points="138,67 134,84 156,67" fill="{GOLD}" {_S}/>
<rect x="134" y="30" width="58" height="7" rx="3.5" fill="white"/>
<rect x="134" y="45" width="38" height="7" rx="3.5" fill="white"/>
<rect x="120" y="88" width="88" height="50" rx="10" fill="white" {_S}/>
<rect x="132" y="114" width="12" height="16" fill="{LEAF}" {_S}/>
<rect x="150" y="104" width="12" height="26" fill="{FIELD}" {_S}/>
<rect x="168" y="96" width="12" height="34" fill="{OLIVE}" {_S}/>
<rect x="186" y="108" width="12" height="22" fill="{SAGE}" {_S}/>
<circle cx="208" cy="78" r="4" fill="{FIELD}"/><circle cx="8" cy="14" r="4" fill="{OLIVE}"/>
</svg>"""

ART_SCAN = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<rect x="14" y="16" width="120" height="118" rx="14" fill="{INK}" {_S}/>
{_grain(74, 76, 40, 16, -28)}
<circle cx="150" cy="70" r="40" fill="white" fill-opacity=".55" {_S}/>
<line x1="178" y1="98" x2="206" y2="128" stroke="{INK}" stroke-width="10" stroke-linecap="round"/>
<path d="M134 70 l10 10 l20 -20" fill="none" stroke="{FIELD}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="200" cy="20" r="6" fill="{LEAF}" {_S}/><circle cx="20" cy="140" r="4" fill="{STRAW}"/>
</svg>"""

ART_BATCH = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<rect x="10" y="14" width="200" height="122" rx="14" fill="white" {_S}/>
<rect x="24" y="28" width="52" height="42" rx="8" fill="{LEAF}" {_S}/>{_grain(50, 49, 16, 7, -20)}
<rect x="84" y="28" width="52" height="42" rx="8" fill="{GOLD}" {_S}/>{_grain(110, 49, 20, 5, 15)}
<rect x="144" y="28" width="52" height="42" rx="8" fill="{FIELD}" {_S}/>{_grain(170, 49, 18, 10, -10)}
<rect x="24" y="80" width="52" height="42" rx="8" fill="{SAGE}" {_S}/>{_grain(50, 101, 18, 6, 30)}
<rect x="84" y="80" width="52" height="42" rx="8" fill="{OLIVE}" {_S}/>{_grain(110, 101, 12, 9, 0)}
<rect x="144" y="80" width="52" height="42" rx="8" fill="white" stroke="{INK}" stroke-width="3" stroke-dasharray="6 5"/>
<path d="M170 92 v18 M161 101 h18" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>
</svg>"""

ART_CHART = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<rect x="14" y="14" width="150" height="112" rx="12" fill="white" {_S}/>
<line x1="32" y1="106" x2="148" y2="106" {_S}/>
<rect x="40" y="76" width="16" height="30" fill="{LEAF}" {_S}/>
<rect x="66" y="58" width="16" height="48" fill="{GOLD}" {_S}/>
<rect x="92" y="66" width="16" height="40" fill="{FIELD}" {_S}/>
<rect x="118" y="38" width="16" height="68" fill="{OLIVE}" {_S}/>
<polyline points="40,56 74,40 100,48 136,24" fill="none" stroke="{STRAW}" stroke-width="4" stroke-linecap="round"/>
<circle cx="40" cy="56" r="5" fill="{STRAW}" {_S}/><circle cx="74" cy="40" r="5" fill="{STRAW}" {_S}/>
<circle cx="100" cy="48" r="5" fill="{STRAW}" {_S}/><circle cx="136" cy="24" r="5" fill="{STRAW}" {_S}/>
<circle cx="172" cy="104" r="26" fill="white" {_S}/>
<line x1="191" y1="123" x2="208" y2="140" stroke="{INK}" stroke-width="8" stroke-linecap="round"/>
<path d="M160 104 l8 8 l16 -16" fill="none" stroke="{FIELD}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

ART_BOOK = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<path d="M20 30 Q60 18 108 34 L108 134 Q60 118 20 130 Z" fill="white" {_S}/>
<path d="M200 30 Q160 18 108 34 L108 134 Q160 118 200 130 Z" fill="{GOLD}" {_S}/>
{_grain(64, 66, 22, 9, -25)}{_grain(60, 100, 14, 10, 10)}
<rect x="128" y="56" width="54" height="7" rx="3.5" fill="white"/>
<rect x="128" y="74" width="40" height="7" rx="3.5" fill="white"/>
<rect x="128" y="92" width="48" height="7" rx="3.5" fill="white"/>
<circle cx="206" cy="16" r="5" fill="{LEAF}" {_S}/><circle cx="12" cy="16" r="4" fill="{FIELD}"/>
</svg>"""

ART_FLOW = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 150">
<rect x="10" y="20" width="58" height="44" rx="10" fill="{LEAF}" {_S}/>
{_grain(39, 42, 16, 7, -20)}
<path d="M70 42 L92 42" {_S} fill="none"/><polygon points="90,35 100,42 90,49" fill="{INK}"/>
<circle cx="130" cy="42" r="26" fill="{GOLD}" {_S}/>
<circle cx="130" cy="42" r="9" fill="white" {_S}/>
<path d="M130 10 v8 M130 66 v8 M98 42 h8 M154 42 h8" {_S}/>
<path d="M130 76 L130 92" {_S} fill="none"/><polygon points="123,90 130,100 137,90" fill="{INK}"/>
<rect x="92" y="102" width="76" height="40" rx="10" fill="{FIELD}" {_S}/>
<path d="M108 122 l8 8 l16 -16" fill="none" stroke="white" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="176" y="20" width="36" height="36" rx="8" fill="{SAGE}" {_S}/>
<rect x="18" y="96" width="44" height="44" rx="22" fill="{STRAW}" {_S}/>
</svg>"""

BG_PATTERN = uri_svg(f"""<svg xmlns="http://www.w3.org/2000/svg" width="220" height="220" viewBox="0 0 220 220">
<g fill="none" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity=".28">
<path d="M28 52 Q30 26 52 18 Q50 44 28 52 Z M28 52 L46 26" stroke="{FIELD}"/>
<ellipse cx="150" cy="34" rx="12" ry="5" transform="rotate(-30 150 34)" stroke="{GOLD}"/>
<path d="M96 120 v-34 M96 96 q-10 -4 -12 -14 M96 104 q10 -4 12 -14 M96 112 q-10 -4 -12 -14" stroke="{OLIVE}"/>
<path d="M176 128 Q178 104 198 96 Q196 120 176 128 Z" stroke="{LEAF}"/>
<ellipse cx="50" cy="180" rx="11" ry="5" transform="rotate(25 50 180)" stroke="{STRAW}"/>
<circle cx="160" cy="190" r="4" stroke="{GOLD}"/>
</g></svg>""")


@st.cache_data(show_spinner=False)
def sample_uri(cls: str, idx: int = 1, size: int = 160):
    """Contoh citra butir beras (data test) sebagai data URI."""
    p = SAMPLE_DIR / f"{cls}_{idx}.jpg"
    if not p.exists():
        return None
    im = Image.open(p).convert("RGB").resize((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def grains_strip(height=96, classes=CLASSES):
    out = []
    for i, cls in enumerate(classes):
        u = sample_uri(cls)
        if u:
            rot = [-8, 5, -3, 7, -5][i % 5]
            out.append(f'<img class="ph" src="{u}" title="{cls}" style="height:{height}px;width:{height}px;'
                       f'border-color:{CLASS_COLOR[cls]};transform:rotate({rot}deg)">')
    return f'<div class="grains">{"".join(out)}</div>'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Nunito:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, input, textarea, button, li { font-family: 'Nunito', sans-serif; }
h1, h2, h3, h4 { font-family: 'Fredoka', 'Nunito', sans-serif !important; letter-spacing: .3px; color: %INK%; }
.msr { font-family: 'Material Symbols Rounded' !important; font-weight: normal; font-style: normal; line-height: 1;
  display: inline-block; vertical-align: -0.18em; text-transform: none; letter-spacing: normal; white-space: nowrap;
  direction: ltr; font-feature-settings: 'liga'; font-variation-settings: 'FILL' 1; }

[data-testid="stAppViewContainer"] { background-color: %CREAM%; background-image: url("%BG%"); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1250px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: %SIDE%; border-right: 3px solid %INK%; }
[data-testid="stSidebar"] * { color: white; }
.side-logo { display: flex; align-items: center; gap: 12px; padding: 4px 2px 16px 2px;
  border-bottom: 2px dashed rgba(255,255,255,.4); margin-bottom: 14px; }
.side-logo .ball { width: 52px; height: 52px; border-radius: 16px; background: %GOLD%; display: flex;
  align-items: center; justify-content: center; border: 2px solid %INK%; box-shadow: 3px 3px 0 %INK%;
  transform: rotate(-6deg); }
.side-logo .ball .msr { color: %INK% !important; font-size: 2rem; }
.side-logo h2 { margin: 0; font-size: 1.45rem; color: white; line-height: 1.1; }
.side-logo small { opacity: .85; }
.side-label { font-family: 'Fredoka', sans-serif; font-weight: 700; font-size: .8rem; letter-spacing: 1.6px;
  opacity: .75; margin: 6px 0 8px 4px; }
[data-testid="stSidebar"] .st-key-page, [data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] .stRadio > div,
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { width: 100% !important; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { display: flex; flex-direction: column; gap: 9px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  display: flex; width: 100% !important; box-sizing: border-box; margin: 0; padding: 10px 16px;
  border-radius: 16px; cursor: pointer; background: transparent; border: 2px solid rgba(255,255,255,.3);
  transition: transform .15s ease, background .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { transform: translateX(4px); background: rgba(255,255,255,.1); }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div > div:first-child:not([data-testid]) { display: none !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { font-family: 'Fredoka', sans-serif; font-weight: 600;
  font-size: 1.05rem; margin: 0; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { border-color: %INK%; box-shadow: 3px 3px 0 %INK%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] * { color: %INK% !important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(1)[data-selected="true"] { background: %LEAF%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(2)[data-selected="true"] { background: %GOLD%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(3)[data-selected="true"] { background: %FIELD%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(4)[data-selected="true"] { background: %SAGE%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(5)[data-selected="true"] { background: %STRAW%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:nth-child(6)[data-selected="true"] { background: %OLIVE%; }
.side-status { border-radius: 16px; padding: 10px 14px; font-size: .93rem; border: 2px solid rgba(255,255,255,.3); }
.side-status div { display: flex; justify-content: space-between; align-items: center; padding: 4px 0; }
.dot { display: inline-block; width: 11px; height: 11px; border-radius: 4px; margin-right: 8px; border: 1.5px solid %INK%; }
.side-foot { text-align: center; font-size: .82rem; opacity: .8; margin-top: 18px; }

/* ---------- hero ---------- */
.hero { border-radius: 24px; padding: 22px 30px; position: relative; overflow: hidden; display: flex;
  align-items: center; justify-content: space-between; gap: 20px; border: 3px solid %INK%; box-shadow: 6px 6px 0 %INK%; }
.hero h1 { color: %INK%; font-size: 2.4rem; margin: 6px 0 0 0; padding: 0; }
.hero p { font-size: 1.06rem; margin: 6px 0 0 0; color: %INK%; font-weight: 600; }
.hero .tag { display: inline-block; background: white; color: %INK%; font-weight: 800; font-size: .78rem;
  padding: 4px 12px; border-radius: 999px; border: 2px solid %INK%; }
.hero .art { height: 140px; flex-shrink: 0; }
.grains { display: flex; gap: 8px; align-items: center; flex-shrink: 0; }
.ph { border-radius: 50%; object-fit: cover; border: 4px solid; background: %INK%; box-shadow: 3px 3px 0 %INK%; }
@media (max-width: 900px) { .hero { flex-direction: column; align-items: flex-start; } .hero .art { height: 100px; }
  .grains .ph { height: 58px !important; width: 58px !important; } }

/* ---------- cards ---------- */
.card { background: white; border-radius: 22px; overflow: hidden; border: 2.5px solid %INK%;
  min-height: 430px; transition: transform .2s ease; }
.card:hover { transform: translate(-2px, -3px) rotate(-.3deg); }
.card .top { height: 150px; display: flex; align-items: center; justify-content: center; border-bottom: 2.5px solid %INK%; }
.card .top img.art { height: 128px; }
.card .top img.photo { height: 150px; width: 100%; object-fit: cover; }
.card .body { padding: 16px 20px 18px 20px; }
.card h3 { margin: 0 0 4px 0; padding: 0; }
.step { width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
  font-family: 'Fredoka'; font-weight: 700; font-size: 1.5rem; color: %INK%; border: 2.5px solid %INK%; margin-bottom: 10px; }
.chip { display: inline-block; padding: 2px 12px; border-radius: 999px; font-weight: 800; font-size: .8rem;
  color: %INK%; border: 1.5px solid %INK%; margin: 2px 4px 2px 0; }
.stat { font-family: 'Fredoka', sans-serif; font-size: 2.1rem; font-weight: 700; }
.tile { background: white; border-radius: 18px; padding: 14px 16px; border: 2.5px solid %INK%; display: flex;
  gap: 14px; align-items: center; }
.tile .ic { width: 50px; height: 50px; border-radius: 14px; border: 2px solid %INK%; display: flex; align-items: center;
  justify-content: center; flex-shrink: 0; }
.tile .ic .msr { font-size: 1.7rem; color: %INK%; }
.tile .num { font-family: 'Fredoka'; font-size: 1.8rem; font-weight: 700; color: %INK%; line-height: 1; }
.tile small { color: #555; font-weight: 600; }
.result { border-radius: 22px; padding: 20px; text-align: center; background: white; border: 2.5px solid %INK%;
  animation: pop .45s ease-out; margin-bottom: 10px; }
.result .icon { width: 80px; height: 80px; border-radius: 50%; margin: 0 auto; display: flex; align-items: center;
  justify-content: center; border: 2.5px solid %INK%; }
.result .icon .msr { font-size: 2.9rem; color: %INK%; }
.result h2 { margin: 10px 0 2px 0; font-size: 1.7rem; }
.result .sub { font-weight: 700; color: #555; }
.result .mdl { display: inline-block; margin-top: 8px; font-size: .8rem; font-weight: 800; padding: 2px 12px;
  border-radius: 999px; border: 1.5px solid %INK%; color: %INK%; }
@keyframes pop { 0% { transform: scale(.8); opacity: 0; } 100% { transform: scale(1); opacity: 1; } }
.verdict { font-family: 'Fredoka'; font-size: 1.1rem; border-radius: 16px; padding: 10px 16px;
  text-align: center; border: 2.5px solid %INK%; color: %INK%; box-shadow: 3px 3px 0 %INK%; margin: 6px 0 12px 0; }
.note { background: white; border: 2px dashed %INK%; padding: 10px 14px; border-radius: 14px; font-size: .93rem;
  color: %INK%; margin: 6px 0; }
.thumb-cap { text-align: center; font-family: 'Fredoka'; font-weight: 600; color: %INK%; margin-top: -6px; }
.sec { font-family: 'Fredoka'; font-weight: 700; font-size: 1.25rem; color: %INK%; margin: 14px 0 6px 0; }

/* ---------- widgets ---------- */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 14px; border: 2.5px solid %INK%; font-family: 'Fredoka', sans-serif; font-weight: 600;
  font-size: 1.02rem; background: var(--acc); color: %INK%; padding: 8px 22px; box-shadow: 3px 3px 0 %INK%;
  transition: transform .12s ease, box-shadow .12s ease;
}
.stButton > button *, .stDownloadButton > button * { color: %INK% !important; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translate(-1px, -1px);
  box-shadow: 5px 5px 0 %INK%; color: %INK%; border-color: %INK%; background: var(--acc); }
.stButton > button:active, .stDownloadButton > button:active { transform: translate(2px, 2px); box-shadow: 1px 1px 0 %INK%; }
[data-testid="stMetric"] { background: white; border-radius: 18px; padding: 12px 16px; border: 2.5px solid %INK%; }
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] { box-shadow: 5px 5px 0 %LEAF%; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { box-shadow: 5px 5px 0 %FIELD%; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { box-shadow: 5px 5px 0 %GOLD%; }
[data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] { box-shadow: 5px 5px 0 %OLIVE%; }
[data-testid="stMetricValue"] { color: %INK%; font-family: 'Fredoka'; }
[data-testid="stFileUploaderDropzone"] { border-radius: 18px; border: 2px dashed %INK%; background: white; }
[data-testid="stImage"] img { border-radius: 14px; border: 2.5px solid %INK%; }
</style>
"""
for k, v in dict(INK=INK, CREAM=CREAM, SIDE=SIDE, LEAF=LEAF, GOLD=GOLD, FIELD=FIELD, SAGE=SAGE,
                 OLIVE=OLIVE, STRAW=STRAW, BG=BG_PATTERN).items():
    CSS = CSS.replace(f"%{k}%", v)
st.markdown(CSS, unsafe_allow_html=True)


def icon(name):
    return f'<span class="msr">{name}</span>'


def chip(text, color):
    return f'<span class="chip" style="background:{SOFT.get(color, color)}">{text}</span>'


def note(ic, body):
    st.markdown(f'<div class="note">{icon(ic)} {body}</div>', unsafe_allow_html=True)


def section(ic, title):
    st.markdown(f'<div class="sec">{icon(ic)} {title}</div>', unsafe_allow_html=True)


def result_box(title, subtitle, color, model_label=None, ic="grain"):
    mdl = f'<div class="mdl" style="background:{SOFT.get(color, "white")}">{model_label}</div>' if model_label else ""
    st.markdown(html(f"""<div class="result" style="box-shadow:5px 5px 0 {color}">
        <div class="icon" style="background:{color}">{icon(ic)}</div>
        <h2>{title}</h2><div class="sub">{subtitle}</div>{mdl}</div>"""), unsafe_allow_html=True)


def prob_bars(probs):
    order = np.argsort(probs)
    labels = [CLASSES[i] for i in order]
    fig = go.Figure(go.Bar(
        x=probs[order], y=labels, orientation="h",
        marker=dict(color=[CLASS_COLOR[c] for c in labels], line=dict(color=INK, width=2)),
        text=[f"{probs[i]:.1%}" for i in order], textposition="outside",
        textfont=dict(family="Fredoka, sans-serif", size=14, color=INK)))
    fig.update_layout(height=60 + 44 * len(labels), margin=dict(l=10, r=40, t=10, b=10),
                      xaxis=dict(range=[0, 1.18], visible=False),
                      yaxis=dict(tickfont=dict(size=14, color=INK, family="Fredoka")),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=.35)
    return fig


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


METRICS = {k: load_json(RESULT_DIR / k / "metrics.json") for k in MODEL_LABELS}
HISTORY = {k: load_json(RESULT_DIR / k / "history.json") for k in MODEL_LABELS}
EVALS = {k: load_json(RESULT_DIR / k / "evaluation.json") for k in MODEL_LABELS}


# ======================================================================
# MODEL & PREDIKSI
# ======================================================================
@st.cache_resource(show_spinner="Memuat model...")
def load_model(key: str):
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_FILES[key])


def preprocess(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
    return arr[None, ...]  # normalisasi sudah ada di dalam model (layer Rescaling)


def predict(key: str, img: Image.Image):
    t0 = time.time()
    cam, probs = compute_gradcam(load_model(key), preprocess(img), TARGET_LAYERS[key])
    return probs, cam, (time.time() - t0) * 1000


# ======================================================================
# SIDEBAR MENU
# ======================================================================
P_HOME, P_PRED = ":material/space_dashboard: Beranda", ":material/center_focus_strong: Klasifikasi Beras"
P_BATCH, P_EVAL = ":material/grid_view: Sortir Massal", ":material/monitoring: Evaluasi Model"
P_RICE, P_HOW = ":material/menu_book: Kenali Varietas", ":material/account_tree: Cara Kerja"
PAGES = {
    P_HOME: ("RiceVision Lab", "Klasifikasi 5 varietas beras dari citra butir dengan CNN Custom dan MobileNetV2, "
                               "lengkap dengan penjelasan visual Grad-CAM.", LEAF, "GRAINS"),
    P_PRED: ("Klasifikasi Beras", "Pilih atau unggah citra satu butir beras, lalu lihat tebakan model dan area "
                                  "yang menjadi dasar keputusannya.", GOLD, ART_SCAN),
    P_BATCH: ("Sortir Massal", "Klasifikasi banyak citra sekaligus, lihat ringkasan distribusinya, dan unduh "
                               "hasilnya sebagai CSV.", FIELD, ART_BATCH),
    P_EVAL: ("Evaluasi Model", "Akurasi, kurva training, confusion matrix, perbandingan, dan eksperimen tuning "
                            "kedua model.", SAGE, ART_CHART),
    P_RICE: ("Kenali Varietas", "Asal, ciri butir, dan olahan khas dari 5 varietas beras dalam dataset.",
             STRAW, ART_BOOK),
    P_HOW: ("Cara Kerja", "Alur data, preprocessing, model, Grad-CAM, sampai prediksi di balik dashboard ini.",
            OLIVE, ART_FLOW),
}


# Link langsung ke menu, contoh: ?menu=klasifikasi
PAGE_SLUGS = {"beranda": P_HOME, "klasifikasi": P_PRED, "sortir": P_BATCH, "evaluasi": P_EVAL,
              "varietas": P_RICE, "cara-kerja": P_HOW}
if "page" not in st.session_state and st.query_params.get("menu") in PAGE_SLUGS:
    st.session_state.page = PAGE_SLUGS[st.query_params.get("menu")]


def _acc(k):
    return f"{METRICS[k]['accuracy']:.2%}" if METRICS.get(k) else "belum ada"


with st.sidebar:
    st.markdown(html(f"""<div class="side-logo"><div class="ball">{icon("grain")}</div>
        <div><h2>RiceVision Lab</h2><small>Klasifikasi Varietas Beras</small></div></div>"""),
                unsafe_allow_html=True)
    st.markdown('<div class="side-label">MENU</div>', unsafe_allow_html=True)
    page = st.radio("Menu", list(PAGES), label_visibility="collapsed", key="page")
    st.markdown('<div class="side-label" style="margin-top:20px">AKURASI TEST</div>', unsafe_allow_html=True)
    st.markdown(html(f"""<div class="side-status">
        <div><span><i class="dot" style="background:{STRAW}"></i>CNN Custom</span><b>{_acc('cnn')}</b></div>
        <div><span><i class="dot" style="background:{FIELD}"></i>MobileNetV2</span><b>{_acc('mobilenetv2')}</b></div></div>
        <div class="side-foot">UAP Machine Learning 2026<br>Laboratorium Informatika UMM</div>"""),
                unsafe_allow_html=True)

# ======================================================================
# HERO (judul, warna, dan gambar berganti sesuai menu)
# ======================================================================
h_title, h_sub, h_color, h_art = PAGES[page]
st.markdown(f"<style>:root {{ --acc: {h_color}; }}</style>", unsafe_allow_html=True)
art_html = grains_strip(92) if h_art == "GRAINS" else f'<img class="art" src="{uri_svg(h_art)}">'
st.markdown(html(f"""<div class="hero" style="background:{h_color}">
  <div><span class="tag">UAP Machine Learning · Agriculture</span><h1>{h_title}</h1><p>{h_sub}</p></div>
  {art_html}</div>"""), unsafe_allow_html=True)
st.write("")


# ======================================================================
# BERANDA
# ======================================================================
def home_card(top_html, color, title, body, min_h=430):
    st.markdown(html(f"""<div class="card" style="box-shadow:6px 6px 0 {color}; min-height:{min_h}px">
        <div class="top" style="background:{SOFT[color]}">{top_html}</div>
        <div class="body"><h3>{title}</h3>{body}</div></div>"""), unsafe_allow_html=True)


if page == P_HOME:
    c1, c2, c3 = st.columns(3)
    with c1:
        home_card(f'<img class="art" src="{uri_svg(ART_SCAN)}">', GOLD, "Klasifikasi Beras",
                  f"""<p>Unggah citra satu butir beras, lalu model menebak varietasnya:
                  <b>Arborio, Basmati, Ipsala, Jasmine, atau Karacadag</b>.</p>
                  {chip('Citra', GOLD)}{chip('Grad-CAM', LEAF)}
                  <div class="stat" style="color:{STRAW}">5 kelas</div><small>varietas beras</small>""")
    with c2:
        m = METRICS.get("cnn")
        home_card(f'<img class="art" src="{uri_svg(ART_CHART)}">', STRAW, "CNN Custom",
                  f"""<p>CNN <b>dibangun dari nol</b>: 4 blok Conv-BatchNorm-ReLU, hanya
                  <b>0,42 juta parameter</b>. Ringan dan cepat.</p>
                  {chip('From scratch', STRAW)}{chip('TensorFlow', GOLD)}
                  <div class="stat" style="color:{STRAW}">{f"{m['accuracy']:.2%}" if m else "-"}</div>
                  <small>akurasi data test</small>""")
    with c3:
        m = METRICS.get("mobilenetv2")
        home_card(f'<img class="art" src="{uri_svg(ART_FLOW)}">', FIELD, "MobileNetV2",
                  f"""<p><b>Transfer learning</b> dari ImageNet lalu <b>fine-tuning</b> 60 layer teratas.
                  Model paling akurat di proyek ini.</p>
                  {chip('Transfer learning', FIELD)}{chip('Fine-tuning', SAGE)}
                  <div class="stat" style="color:{FIELD}">{f"{m['accuracy']:.2%}" if m else "-"}</div>
                  <small>akurasi data test</small>""")

    st.write("")
    section("dataset", "Isi datanya")
    tiles = [("image", "15.000", "citra dipakai (dari 75.000)", GOLD),
             ("category", "5", "varietas beras", LEAF),
             ("splitscreen", "70/15/15", "train / val / test", FIELD),
             ("model_training", "2", "model deep learning", OLIVE)]
    for col, (ic, num, lab, color) in zip(st.columns(4), tiles):
        col.markdown(html(f"""<div class="tile" style="box-shadow:4px 4px 0 {color}">
            <div class="ic" style="background:{color}">{icon(ic)}</div>
            <div><div class="num">{num}</div><small>{lab}</small></div></div>"""), unsafe_allow_html=True)
    st.write("")
    note("lightbulb", "<b>Tips:</b> pilih menu di sidebar kiri. Coba menu <b>Klasifikasi Beras</b> dengan mode "
                      "<b>Bandingkan keduanya</b> untuk melihat kedua model beradu tebakan pada citra yang sama.")
    note("info", "Dataset: <b>Rice Image Dataset</b> (Koklu dkk., 2021), Kaggle. Setiap citra berisi satu butir "
                 "beras berlatar hitam, ukuran 250x250 piksel.")

# ======================================================================
# KLASIFIKASI BERAS (PREDIKSI TUNGGAL + GRAD-CAM)
# ======================================================================
M_SINGLE, M_CNN, M_BOTH = "MobileNetV2", "CNN Custom", "Bandingkan keduanya"

if page == P_PRED:
    left, right = st.columns([1, 1.45], gap="large")
    with left:
        mode = st.segmented_control("Model", [M_SINGLE, M_CNN, M_BOTH], default=M_SINGLE, key="mode") or M_SINGLE
        source = st.radio("Ambil citra dari:", [":material/photo_library: Contoh data test",
                                                ":material/upload: Upload", ":material/photo_camera: Kamera"],
                          horizontal=True)
        img, true_label = None, None
        if "photo_library" in source:
            samples = sorted(p.stem for p in SAMPLE_DIR.glob("*.jpg"))
            if "sample" not in st.session_state:
                st.session_state.sample = "Basmati_2" if "Basmati_2" in samples else samples[0]
            if st.button("Ambil contoh acak", icon=":material/casino:", width="stretch"):
                st.session_state.sample = random.choice(samples)
            name = st.selectbox("Contoh citra", samples, key="sample")
            img = Image.open(SAMPLE_DIR / f"{name}.jpg").convert("RGB")
            true_label = name.split("_")[0]
        elif "upload" in source:
            up = st.file_uploader("Upload citra butir beras (JPG/PNG)", type=["jpg", "jpeg", "png"])
            img = Image.open(up).convert("RGB") if up else None
        else:
            cam_in = st.camera_input("Foto butir beras")
            img = Image.open(cam_in).convert("RGB") if cam_in else None
        if img is not None:
            st.image(img, width="stretch")
            if true_label:
                st.markdown(f'<div class="thumb-cap">Label asli: {true_label}</div>', unsafe_allow_html=True)
        alpha = st.slider("Transparansi heatmap Grad-CAM", 0.1, 0.9, 0.45, 0.05)

    with right:
        if img is None:
            note("arrow_back", "Pilih contoh citra, upload, atau foto dulu.")
        else:
            keys = {M_SINGLE: ["mobilenetv2"], M_CNN: ["cnn"], M_BOTH: ["cnn", "mobilenetv2"]}[mode]
            outs = {k: predict(k, img) for k in keys}

            cols = st.columns(len(keys), gap="medium")
            for col, k in zip(cols, keys):
                probs, _, ms = outs[k]
                i = int(np.argmax(probs))
                label = CLASSES[i]
                with col:
                    result_box(label, f"keyakinan model {probs[i]:.1%} · {ms:.0f} ms", CLASS_COLOR[label],
                               MODEL_LABELS[k])
                    st.plotly_chart(prob_bars(probs), width="stretch", config={"displayModeBar": False},
                                    key=f"bars_{k}")

            preds = {k: CLASSES[int(np.argmax(outs[k][0]))] for k in keys}
            if len(keys) == 2:
                if preds["cnn"] == preds["mobilenetv2"]:
                    st.markdown(f'<div class="verdict" style="background:{FIELD}">{icon("handshake")} '
                                f'Kedua model sepakat: <b>{preds["cnn"]}</b></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="verdict" style="background:{LEAF}">{icon("compare_arrows")} '
                                f'Model berbeda pendapat: CNN <b>{preds["cnn"]}</b> vs MobileNetV2 '
                                f'<b>{preds["mobilenetv2"]}</b></div>', unsafe_allow_html=True)
            if true_label:
                ok = all(p == true_label for p in preds.values())
                note("check_circle" if ok else "error",
                     f"Label asli citra ini <b>{true_label}</b>. "
                     + ("Tebakan model benar." if ok else "Ada tebakan model yang salah, lihat Grad-CAM di bawah."))
            if any(float(np.max(outs[k][0])) < LOW_CONF for k in keys):
                note("warning", "Keyakinan rendah. Pastikan citra berisi <b>satu butir beras</b> dengan latar "
                                "gelap seperti data latih.")

            section("visibility", "Grad-CAM: bagian mana yang dilihat model?")
            panels = [("Citra asli", img)]
            for k in keys:
                overlay, heat = overlay_heatmap(img, outs[k][1], alpha)
                if len(keys) == 1:
                    panels.append(("Heatmap", heat))
                panels.append((f"Overlay {MODEL_LABELS[k]}", overlay))
            for col, (cap, im) in zip(st.columns(len(panels)), panels):
                with col:
                    st.image(im, width="stretch")
                    st.markdown(f'<div class="thumb-cap">{cap}</div>', unsafe_allow_html=True)
            st.write("")
            note("info", "Merah = area yang paling memengaruhi keputusan model, biru = hampir tidak berpengaruh. "
                         "CNN Custom cenderung melihat <b>ujung dan tepi butir</b>, MobileNetV2 melihat "
                         "<b>badan butir</b> secara keseluruhan.")

# ======================================================================
# SORTIR MASSAL (BATCH)
# ======================================================================
if page == P_BATCH:
    a, b = st.columns([1, 1.6], gap="large")
    with a:
        bkey = st.radio("Model:", list(MODEL_LABELS), format_func=MODEL_LABELS.get, index=1, horizontal=True)
        files = st.file_uploader("Upload beberapa citra", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        use_samples = st.button("Pakai 10 contoh citra", icon=":material/auto_awesome:", width="stretch")
    items = []
    if files:
        items = [(f.name, Image.open(f).convert("RGB")) for f in files]
    elif use_samples or st.session_state.get("batch_samples"):
        st.session_state.batch_samples = True
        items = [(p.name, Image.open(p).convert("RGB")) for p in sorted(SAMPLE_DIR.glob("*.jpg"))]

    with b:
        if not items:
            note("upload", "Upload beberapa citra butir beras, atau klik <b>Pakai 10 contoh citra</b>.")
        else:
            x = np.concatenate([preprocess(im) for _, im in items])
            probs = load_model(bkey).predict(x, verbose=0)
            df = pd.DataFrame({"File": [n for n, _ in items],
                               "Prediksi": [CLASSES[i] for i in probs.argmax(1)],
                               "Keyakinan (%)": (probs.max(1) * 100).round(2)})
            for i, c in enumerate(CLASSES):
                df[f"P({c}) %"] = (probs[:, i] * 100).round(2)
            dist = df["Prediksi"].value_counts().reindex(CLASSES, fill_value=0)
            fig = go.Figure(go.Pie(labels=dist.index, values=dist.values, hole=.55,
                                   marker=dict(colors=[CLASS_COLOR[c] for c in dist.index],
                                               line=dict(color=INK, width=2)),
                                   textfont=dict(family="Fredoka", size=14, color=INK)))
            fig.update_layout(height=290, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                              legend=dict(font=dict(family="Nunito", color=INK)),
                              annotations=[dict(text=f"<b>{len(df)}</b><br>citra", showarrow=False,
                                                font=dict(family="Fredoka", size=18, color=INK))])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if items:
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode(), "hasil_prediksi_beras.csv",
                           "text/csv", icon=":material/download:")
        section("photo_library", "Galeri hasil")
        gcols = st.columns(5)
        for i, ((name, im), row) in enumerate(zip(items, df.itertuples(index=False))):
            with gcols[i % 5]:
                st.image(im, width="stretch")
                st.markdown(f'<div class="thumb-cap" style="color:{INK}">{row.Prediksi} '
                            f'({row[2]:.1f}%)</div>', unsafe_allow_html=True)


# ======================================================================
# EVALUASI MODEL
# ======================================================================
def curve(hist, keys, names, title, vline=None):
    fig = go.Figure()
    colors = [FIELD, GOLD, OLIVE, STRAW]
    for i, (k, n) in enumerate(zip(keys, names)):
        fig.add_trace(go.Scatter(y=hist[k], x=list(range(1, len(hist[k]) + 1)), name=n, mode="lines+markers",
                                 line=dict(color=colors[i % 4], width=3),
                                 marker=dict(size=8, line=dict(color=INK, width=1))))
    if vline:
        fig.add_vline(x=vline + .5, line_dash="dash", line_color=INK, annotation_text="mulai fine-tuning")
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Epoch",
                      paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.25), font=dict(family="Nunito", color=INK))
    return fig


def cm_fig(cm, labels, title, color):
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, text=cm, texttemplate="%{text}",
                               textfont=dict(size=16, family="Fredoka"),
                               colorscale=[[0, "white"], [.02, SOFT[color]], [1, color]], showscale=False,
                               xgap=3, ygap=3))
    fig.update_layout(title=title, height=380, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title="Prediksi", yaxis_title="Label asli", yaxis_autorange="reversed",
                      paper_bgcolor="white", plot_bgcolor=INK, font=dict(family="Nunito", color=INK))
    return fig


def report_df(rep):
    return pd.DataFrame({c: rep[c] for c in CLASSES}).T[["precision", "recall", "f1-score", "support"]].round(4)


R_CNN, R_MNV2 = ":material/build: CNN Custom", ":material/rocket_launch: MobileNetV2"
R_CMP, R_TUNE = ":material/compare_arrows: Perbandingan", ":material/tune: Eksperimen Tuning"
TUNING = pd.DataFrame([
    ("A", "MobileNetV2", "FT 30 layer, lr 1e-5, augmentasi reflect", 96.71, 95.96, ""),
    ("B", "MobileNetV2", "FT 60 layer, lr 1e-4, augmentasi reflect", 98.76, 98.62, ""),
    ("C", "MobileNetV2", "FT 60 layer, lr 1e-4, augmentasi constant", 98.89, 99.11, "final"),
    ("D", "CNN Custom", "lr 1e-3, augmentasi reflect", 98.98, 98.89, "final"),
    ("E", "CNN Custom", "lr 5e-4, augmentasi constant", 98.18, 97.91, ""),
], columns=["Run", "Model", "Konfigurasi", "Val acc terbaik (%)", "Test acc (%)", "Status"])

if page == P_EVAL:
    which = st.segmented_control("Lihat evaluasi:", [R_CNN, R_MNV2, R_CMP, R_TUNE], default=R_MNV2) or R_MNV2

    if which in (R_CNN, R_MNV2):
        k = "cnn" if which == R_CNN else "mobilenetv2"
        m, h, ev = METRICS[k], HISTORY[k], EVALS[k]
        a, b, c, d = st.columns(4)
        a.metric("Akurasi test", f"{m['accuracy']:.2%}")
        b.metric("F1-score (macro)", f"{m['f1_macro']:.2%}")
        c.metric("Parameter", f"{m['params'] / 1e6:.2f} juta")
        d.metric("Ukuran model", f"{m['model_size_mb']:.1f} MB")
        g1, g2 = st.columns(2)
        g1.plotly_chart(curve(h, ["accuracy", "val_accuracy"], ["train", "validasi"], "Akurasi",
                              m.get("fine_tune_start")), width="stretch")
        g2.plotly_chart(curve(h, ["loss", "val_loss"], ["train", "validasi"], "Loss",
                              m.get("fine_tune_start")), width="stretch")
        g3, g4 = st.columns([1.1, 1])
        if ev:
            g3.plotly_chart(cm_fig(ev["confusion_matrix"], CLASSES, "Confusion Matrix (test)", MODEL_COLOR[k]),
                            width="stretch")
            g4.markdown(f"**Classification report: {MODEL_LABELS[k]}**")
            g4.dataframe(report_df(ev["report"]), width="stretch")
        with g4:
            if k == "cnn":
                note("insights", "Kurva validasi CNN naik-turun karena <b>Batch Normalization</b> pada model yang "
                                 "dilatih dari nol. Bobot yang dipakai adalah epoch terbaik (ModelCheckpoint + "
                                 "EarlyStopping).")
            else:
                note("insights", "Garis putus-putus menandai mulai <b>fine-tuning</b>. Setelah 60 layer teratas "
                                 "dibuka, akurasi validasi naik dari sekitar 94% ke 98,9% dan kurvanya stabil.")

    elif which == R_CMP:
        rows = [("Accuracy", "accuracy"), ("Precision", "precision_macro"), ("Recall", "recall_macro"),
                ("F1-score", "f1_macro")]
        fig = go.Figure()
        for k in MODEL_LABELS:
            vals = [METRICS[k][key] * 100 for _, key in rows]
            fig.add_trace(go.Bar(name=MODEL_LABELS[k], x=[r[0] for r in rows], y=vals,
                                 marker=dict(color=MODEL_COLOR[k], line=dict(color=INK, width=2)),
                                 text=[f"{v:.2f}" for v in vals], textposition="outside",
                                 textfont=dict(family="Fredoka", color=INK)))
        fig.update_layout(barmode="group", height=380, yaxis=dict(range=[97, 99.8], title="Skor (%)"),
                          title="Metrik klasifikasi pada data test", paper_bgcolor="white", plot_bgcolor="white",
                          margin=dict(l=10, r=10, t=50, b=10), font=dict(family="Nunito", color=INK),
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        comp = pd.DataFrame({
            MODEL_LABELS[k]: {
                "Accuracy": f"{METRICS[k]['accuracy']:.2%}",
                "F1-score (macro)": f"{METRICS[k]['f1_macro']:.2%}",
                "Jumlah salah (dari 2.250)": str(int(round((1 - METRICS[k]["accuracy"]) * METRICS[k]["test_samples"]))),
                "Total parameter": f"{METRICS[k]['params']:,}".replace(",", "."),
                "Ukuran file model": f"{METRICS[k]['model_size_mb']:.1f} MB",
                "Waktu training (CPU)": f"{METRICS[k]['train_time_min']} menit",
                "Inferensi (CPU)": f"{METRICS[k]['inference_ms_per_image']} ms/citra",
            } for k in MODEL_LABELS})
        st.dataframe(comp, width="stretch")
        note("insights", "<b>MobileNetV2</b> unggul tipis (+0,22 poin) dan kurvanya lebih stabil. <b>CNN Custom</b> "
                         "5x lebih kecil dan lebih cepat dengan selisih akurasi yang sangat kecil, cocok untuk "
                         "perangkat sortir beras berbiaya rendah.")

    else:
        st.dataframe(TUNING, width="stretch", hide_index=True)
        fig = go.Figure(go.Bar(
            x=[f"Run {r}" for r in TUNING.Run], y=TUNING["Test acc (%)"],
            marker=dict(color=[FIELD if s == "final" else SOFT[SAGE] for s in TUNING.Status],
                        line=dict(color=INK, width=2)),
            text=[f"{v:.2f}%" for v in TUNING["Test acc (%)"]], textposition="outside",
            textfont=dict(family="Fredoka", color=INK)))
        fig.update_layout(height=340, yaxis=dict(range=[94, 100], title="Test accuracy (%)"),
                          title="Akurasi test tiap run (hijau = model final)", paper_bgcolor="white",
                          plot_bgcolor="white", margin=dict(l=10, r=10, t=50, b=10),
                          font=dict(family="Nunito", color=INK))
        st.plotly_chart(fig, width="stretch")
        note("tune", "Fine-tuning lebih dalam dan learning rate lebih besar (Run A ke B) menaikkan akurasi "
                     "MobileNetV2 <b>+2,66 poin</b>. Model final dipilih berdasarkan <b>val accuracy</b> "
                     "terbaik, bukan akurasi test, agar tidak terjadi data leakage.")

# ======================================================================
# KENALI VARIETAS
# ======================================================================
if page == P_RICE:
    cols = st.columns(5)
    for col, cls in zip(cols, CLASSES):
        info, color = RICE_INFO[cls], CLASS_COLOR[cls]
        length, width, ratio = info["shape"]
        u = sample_uri(cls, 1, 240)
        top = f'<img class="photo" src="{u}">' if u else ""
        with col:
            home_card(top, color, cls,
                      f"""<p><b>Asal:</b> {info['asal']}</p><p><b>Ciri:</b> {info['ciri']}</p>
                      <p><b>Olahan:</b> {info['olahan']}</p>
                      {chip(f'rasio {ratio}', color)}""", min_h=650)
    st.write("")
    section("straighten", "Bentuk butir rata-rata (200 citra per kelas)")
    shape_df = pd.DataFrame({c: RICE_INFO[c]["shape"] for c in CLASSES},
                            index=["Panjang (px)", "Lebar (px)", "Rasio panjang/lebar"]).T
    g1, g2 = st.columns([1.3, 1])
    fig = go.Figure(go.Bar(x=CLASSES, y=shape_df["Rasio panjang/lebar"],
                           marker=dict(color=[CLASS_COLOR[c] for c in CLASSES], line=dict(color=INK, width=2)),
                           text=shape_df["Rasio panjang/lebar"], textposition="outside",
                           textfont=dict(family="Fredoka", color=INK)))
    fig.update_layout(height=320, title="Rasio panjang / lebar butir", paper_bgcolor="white", plot_bgcolor="white",
                      yaxis=dict(range=[0, 5]), margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(family="Nunito", color=INK))
    g1.plotly_chart(fig, width="stretch")
    g2.dataframe(shape_df, width="stretch")
    with g2:
        note("lightbulb", "Basmati paling ramping, Ipsala paling besar, Karacadag paling bulat. Arborio dan "
                          "Jasmine berada di tengah, sehingga paling sering tertukar oleh model.")
    note("verified", "Mengapa penting? Identifikasi varietas otomatis membantu <b>kontrol mutu</b>, mencegah "
                     "<b>pengoplosan</b> beras premium (misalnya Basmati oplosan), dan mempercepat sortir di "
                     "penggilingan dibanding pemeriksaan visual manual.")

# ======================================================================
# CARA KERJA
# ======================================================================
if page == P_HOW:
    steps = [("1", "Data", LEAF, "<p><b>Rice Image Dataset</b> (Kaggle): 15.000 citra dari 75.000, 3.000 per "
                                 "kelas, dibagi 70/15/15.</p>"),
             ("2", "Training", GOLD, "<p><code>source_code/train.py</code> melatih <b>CNN Custom</b> dan "
                                       "<b>MobileNetV2</b> dengan augmentasi flip, rotasi, zoom, lalu menyimpan "
                                       "model ke <code>model/</code>.</p>"),
             ("3", "Load", FIELD, "<p>Dashboard memuat model dengan <code>@st.cache_resource</code>, sekali saja "
                                 "saat pertama dipakai, tanpa training ulang.</p>"),
             ("4", "Prediksi + XAI", SAGE, "<p>Citra di-resize ke 160x160, model memberi probabilitas 5 kelas, "
                                           "lalu <b>Grad-CAM</b> menunjukkan area yang menjadi dasar keputusan.</p>")]
    for col, (n, title, color, body) in zip(st.columns(4), steps):
        col.markdown(html(f"""<div class="card" style="min-height:250px; box-shadow:6px 6px 0 {color}">
            <div class="body"><div class="step" style="background:{color}">{n}</div><h3>{title}</h3>{body}</div>
            </div>"""), unsafe_allow_html=True)
    st.write("")
    st.markdown("""
| Model | File tersimpan | Preprocessing saat prediksi | Layer Grad-CAM |
|---|---|---|---|
| **CNN Custom** | `model/cnn.keras` | RGB, resize 160x160; normalisasi 1/255 ada **di dalam** model | aktivasi konvolusi terakhir (20x20) |
| **MobileNetV2** | `model/mobilenetv2.keras` | RGB, resize 160x160; normalisasi ke [-1, 1] ada **di dalam** model | output backbone MobileNetV2 (5x5) |
""")
    section("functions", "Cara kerja Grad-CAM")
    st.markdown("""
1. Ambil *feature map* dari layer konvolusi terakhir.
2. Hitung **gradien** skor kelas prediksi terhadap *feature map* tersebut.
3. Rata-ratakan gradien per channel sebagai **bobot** pentingnya channel.
4. Jumlahkan *feature map* berbobot, lalu ReLU dan normalisasi 0-1, menghasilkan **heatmap**.
""")
    note("key", "<b>Kunci deployment</b>: data baru harus diproses <b>sama persis</b> seperti data training. Karena "
                "itu langkah normalisasi disimpan di dalam model (layer <code>Rescaling</code>), sehingga web cukup "
                "me-resize citra ke 160x160.")
