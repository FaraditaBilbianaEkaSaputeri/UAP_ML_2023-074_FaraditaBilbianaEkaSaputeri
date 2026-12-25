<div align="center">

# RiceVision
### Deep Learning-Based Rice Variety Classification

**Klasifikasi Varietas Beras (Arborio, Basmati, Ipsala, Jasmine, Karacadag)
Menggunakan CNN dan MobileNetV2 dengan Visualisasi Grad-CAM**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](_LINK_STREAMLIT_)
![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.59-FF4B4B?logo=streamlit&logoColor=white)

![Accuracy](https://img.shields.io/badge/Accuracy-99.11%25-brightgreen)
![Models](https://img.shields.io/badge/Models-2-blue)
![Classes](https://img.shields.io/badge/Classes-5-purple)
![Dataset](https://img.shields.io/badge/Dataset-15.000%20citra-yellow)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM-red)

</div>

---

> **UAP Machine Learning 2026 — Laboratorium Informatika Universitas Muhammadiyah Malang**
> Tema: **Agriculture** · Jenis data: **Image Data**

**Live Demo:** _LINK_STREAMLIT_ (isi setelah deploy)

---

## 1. Deskripsi Proyek

### Latar Belakang
Beras adalah makanan pokok utama di Indonesia dan dunia. Setiap varietas beras memiliki harga,
rasa, dan kegunaan yang berbeda — misalnya **Basmati** dan **Jasmine** termasuk beras premium
dengan harga jauh di atas beras biasa. Perbedaan harga ini membuka peluang **pengoplosan**
(pencampuran varietas murah ke dalam varietas premium). Pemeriksaan visual secara manual
lambat, subjektif, dan bergantung pada keahlian petugas.

Karena bentuk, ukuran, dan tekstur butir beras berbeda antar varietas, *computer vision*
berbasis *deep learning* dapat dipakai untuk mengidentifikasi varietas secara otomatis, cepat,
dan konsisten.

### Tujuan
1. Membangun model klasifikasi citra untuk **5 varietas beras**: Arborio, Basmati, Ipsala, Jasmine, Karacadag.
2. Membandingkan **CNN yang dibangun dari nol** dengan **MobileNetV2 (transfer learning)**.
3. Menambahkan **Explainable AI (Grad-CAM)** agar keputusan model dapat dipahami.
4. Men-*deploy* model sebagai aplikasi web interaktif.

---

## 2. Dataset

| Item | Keterangan |
|---|---|
| Nama | Rice Image Dataset |
| Sumber | Kaggle — https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset |
| Referensi | Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). *Classification of rice varieties with deep learning methods.* Computers and Electronics in Agriculture, 187, 106285. |
| Ukuran asli | 75.000 citra (15.000 per kelas), 250×250 px, satu butir beras dengan latar hitam |
| Kelas | Arborio, Basmati, Ipsala, Jasmine, Karacadag |
| **Dipakai** | **15.000 citra** (3.000 per kelas, diambil acak berimbang, `seed=42`) |
| Split | Train 70% (10.500) · Validation 15% (2.250) · Test 15% (2.250) |

> Subset 15.000 citra dipilih karena training dilakukan di CPU. Jumlah ini tetap memenuhi
> syarat minimal UAP (≥ 5.000 citra dan ≥ 3 kelas). Tidak ada augmentasi yang menambah jumlah
> data; augmentasi (flip, rotasi, zoom) hanya diterapkan *on-the-fly* saat training untuk
> mengurangi overfitting.

---

## 3. Deskripsi Model

**Augmentasi on-the-fly (hanya data latih):** random flip horizontal/vertikal, rotasi hingga ±54°
(faktor 0,15 × 360°), zoom ±10%. Butir beras bisa muncul dalam orientasi apa pun, jadi augmentasi ini tetap realistis.

### Model 1 — CNN Custom (dari nol)
```
Input 160×160×3 → Rescaling(1/255)
→ [Conv 32  → BN → ReLU → MaxPool]
→ [Conv 64  → BN → ReLU → MaxPool]
→ [Conv 128 → BN → ReLU → MaxPool]
→ [Conv 256 → BN → ReLU]            ← layer target Grad-CAM (20×20)
→ GlobalAveragePooling → Dropout 0.4 → Dense 128 ReLU → Dropout 0.3 → Dense 5 Softmax
```
- Optimizer Adam (lr 1e-3), loss *categorical cross-entropy*, maks 15 epoch, augmentasi `fill_mode=reflect`.
- *EarlyStopping* (patience 4), *ReduceLROnPlateau*, *ModelCheckpoint* (val_accuracy terbaik).

### Model 2 — MobileNetV2 (Transfer Learning)
```
Input 160×160×3 → Rescaling ke [-1, 1]
→ MobileNetV2 pretrained ImageNet (tanpa top)   ← layer target Grad-CAM (5×5)
→ GlobalAveragePooling → Dropout 0.3 → Dense 5 Softmax
```
- **Tahap 1 (feature extraction):** seluruh MobileNetV2 dibekukan, hanya head yang dilatih (Adam lr 1e-3, maks 8 epoch).
- **Tahap 2 (fine-tuning):** 60 layer teratas MobileNetV2 dibuka (BatchNorm tetap beku), Adam lr 1e-4, maks 10 epoch.
- Augmentasi `fill_mode=constant` (area kosong diisi hitam).

### Explainable AI — Grad-CAM
Grad-CAM menghitung gradien skor kelas prediksi terhadap *feature map* konvolusi terakhir,
merata-ratakannya per channel sebagai bobot, lalu menjumlahkan *feature map* berbobot tersebut
menjadi heatmap. Area merah menunjukkan bagian citra yang paling memengaruhi keputusan model.
Implementasi: [`src/streamlit_citra_uap/gradcam.py`](src/streamlit_citra_uap/gradcam.py).

---

## 4. Hasil dan Analisis

Semua angka di bawah dihitung pada **data test (2.250 citra)** yang tidak pernah dilihat model
selama training maupun pemilihan model.

### 4.1 Perbandingan Model Final

| Metrik | CNN Custom | MobileNetV2 (Transfer Learning) |
|---|---|---|
| **Accuracy** | 98,89% | **99,11%** |
| Precision (macro) | 98,90% | **99,12%** |
| Recall (macro) | 98,89% | **99,11%** |
| **F1-score (macro)** | 98,89% | **99,11%** |
| Total parameter | **423.397** | 2.264.389 |
| Ukuran file model | **5,2 MB** | 25,2 MB |
| Waktu training (CPU) | 22,6 menit | 15,8 menit |
| Inferensi (CPU)* | **10,7 ms/citra** | 16,9 ms/citra |
| Epoch dijalankan | 10 (early stopping) | 8 + 9 (fine-tuning, early stopping) |

<sub>*Waktu inferensi diukur dengan batch 32 di CPU laptop dan bisa berbeda antarmesin.</sub>

![Perbandingan](assets/comparison.png)

#### F1-score per kelas

| Kelas | CNN Custom | MobileNetV2 |
|---|---|---|
| Arborio | 0,9796 | 0,9846 |
| Basmati | 0,9934 | 0,9933 |
| Ipsala | 0,9989 | **1,0000** |
| Jasmine | 0,9801 | 0,9833 |
| Karacadag | 0,9923 | 0,9945 |

### 4.2 Kurva Training & Confusion Matrix

| CNN Custom | MobileNetV2 |
|---|---|
| ![](assets/cnn/training_curves.png) | ![](assets/mobilenetv2/training_curves.png) |
| ![](assets/cnn/confusion_matrix.png) | ![](assets/mobilenetv2/confusion_matrix.png) |

### 4.3 Analisis

1. **Kedua model sangat akurat (> 98,8%).** Bentuk dan ukuran butir (panjang, lebar, rasio
   panjang/lebar, kebulatan) pada dataset ini sudah sangat diskriminatif, dan citranya seragam:
   satu butir di atas latar hitam. Hasil ini sejalan dengan paper asli dataset (Koklu dkk., 2021).
2. **MobileNetV2 sedikit lebih unggul (+0,22 poin akurasi: 20 kesalahan vs 25 kesalahan dari 2.250 citra).**
   Fitur pretrained ImageNet (tepi, tekstur, bentuk) sudah matang sehingga hanya perlu sedikit
   penyesuaian lewat fine-tuning. Kurva validasinya juga jauh lebih **stabil**.
3. **CNN Custom jauh lebih efisien.** Parameternya 5,3× lebih sedikit, file-nya 5× lebih kecil,
   dan inferensinya lebih cepat, dengan selisih akurasi yang sangat kecil. Untuk perangkat murah
   (misalnya mesin sortir beras berbasis Raspberry Pi), CNN Custom adalah pilihan yang masuk akal.
4. **Kurva validasi CNN tidak stabil** (sempat turun drastis di beberapa epoch) walaupun akurasi
   training naik mulus. Penyebab utamanya *Batch Normalization* pada CNN yang dilatih dari nol:
   statistik *moving mean/variance* belum stabil, sehingga mode inferensi (validasi) berbeda
   dengan mode training. Karena itu dipakai **ModelCheckpoint + EarlyStopping
   (restore_best_weights)** agar bobot yang disimpan adalah bobot dengan *val_accuracy* terbaik.
5. **Pola kesalahan.** Kesalahan terbanyak ada di pasangan **Arborio ↔ Jasmine**,
   **Arborio ↔ Karacadag**, dan **Basmati ↔ Jasmine** (CNN: 11 Arborio → Jasmine,
   6 Arborio → Karacadag, 6 Jasmine → Basmati; MobileNetV2: 9 Jasmine → Arborio,
   6 Basmati → Jasmine). Arborio berbentuk sedang dan gemuk, sehingga butir Arborio yang
   ramping mirip Jasmine dan yang membulat mirip Karacadag. Basmati dan Jasmine sama-sama
   berbutir panjang dan hanya berbeda pada tingkat kerampingannya. **Ipsala** (butir paling besar dan
   lebar) dan **Basmati** (paling panjang dan ramping) hampir tidak pernah salah.
6. **Grad-CAM.** CNN Custom memusatkan perhatian pada **ujung dan tepi butir** (kontur),
   sedangkan MobileNetV2 melihat **badan butir secara keseluruhan**. Heatmap MobileNetV2 lebih
   kasar (resolusi 5×5) dibanding CNN (20×20). Yang terpenting, kedua model fokus pada butir
   beras, bukan pada latar belakang, jadi model tidak "curang" memakai fitur yang tidak relevan.

![Grad-CAM](assets/gradcam_examples.png)

> Pada contoh di atas, CNN salah memprediksi satu butir **Arborio** sebagai **Karacadag**
> (93,8%) karena butirnya pendek dan membulat. MobileNetV2 memprediksinya dengan benar. Kasus
> ini bisa dicoba langsung di web lewat mode **"Bandingkan keduanya"**.

### 4.4 Eksperimen Peningkatan Akurasi (Hyperparameter Tuning)

Model final dipilih berdasarkan **akurasi validasi terbaik**, bukan akurasi test, agar data
test tetap menjadi penilaian yang jujur.

| Run | Model | Konfigurasi | Val acc terbaik | Test acc |
|---|---|---|---|---|
| A | MobileNetV2 | FT 30 layer teratas, lr 1e-5, 5 epoch, augmentasi `reflect` | 96,71% | 95,96% |
| B | MobileNetV2 | FT **60 layer**, lr **1e-4**, 10 epoch, augmentasi `reflect` | 98,76% | 98,62% |
| **C (final)** | MobileNetV2 | seperti B + augmentasi `fill_mode=constant` (latar hitam) | **98,89%** | **99,11%** |
| **D (final)** | CNN Custom | lr 1e-3, augmentasi `reflect` | **98,98%** | **98,89%** |
| E | CNN Custom | lr 5e-4, augmentasi `fill_mode=constant` | 98,18% | 97,91% |

**Temuan:**
- **Fine-tuning lebih dalam dan learning rate lebih besar (A → B)** menaikkan akurasi MobileNetV2
  sebesar **+2,66 poin**. Dengan lr 1e-5, bobot pretrained hampir tidak berubah dalam 5 epoch,
  sehingga model belum beradaptasi dengan domain citra beras.
- **Mengisi area kosong augmentasi dengan hitam (B → C)** sedikit membantu MobileNetV2, karena
  citra hasil augmentasi jadi lebih mirip citra asli (latar hitam polos).
- Pada CNN Custom, perubahan yang sama (D → E) justru **tidak membantu**. CNN yang dilatih dari
  nol lebih sensitif terhadap inisialisasi dan *learning rate*, dan validasinya tetap fluktuatif.
  Karena itu konfigurasi D dipertahankan.

Kurva dan metrik setiap run disimpan di [`assets/tuning/`](assets/tuning): `mobilenetv2_baseline_*` = Run A, `mobilenetv2_v1_*` = Run B, `mobilenetv2_v2_*` = Run C, `cnn_v1_*` = Run D, `cnn_v2_*` = Run E.

---

## 5. Fitur Web App (RiceVision Lab)

Dashboard memakai gaya visual yang sama dengan dashboard Modul 6: latar krem berpola, sidebar menu
berwarna, kartu dengan garis tebal, font Fredoka/Nunito, dan grafik interaktif Plotly.

| Menu | Isi |
|---|---|
| Beranda | Ringkasan proyek, kartu kedua model beserta akurasinya, statistik dataset |
| Klasifikasi Beras | Pilih contoh (atau acak), upload, atau foto kamera; pilih **MobileNetV2 / CNN Custom / Bandingkan keduanya**; grafik probabilitas; **Grad-CAM** (citra asli, heatmap, overlay) dengan transparansi yang dapat diatur; indikator kesepakatan model dan peringatan keyakinan < 60% |
| Sortir Massal | Upload banyak citra atau pakai 10 contoh; tabel probabilitas, diagram donat distribusi, galeri hasil, unduh CSV |
| Evaluasi Model | Metrik, kurva akurasi/loss interaktif, confusion matrix, classification report, grafik perbandingan, dan tabel eksperimen tuning Run A-E |
| Kenali Varietas | Kartu 5 varietas (asal, ciri, olahan) dan grafik rasio panjang/lebar butir |
| Cara Kerja | Alur data sampai prediksi, preprocessing, dan langkah Grad-CAM |

---

## 6. Langkah Instalasi

### Prasyarat
- Python 3.12
- [PDM](https://pdm-project.org) (opsional, bisa juga memakai `pip`)

### a. Clone repository
```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

### b. Install dependensi
Dengan PDM:
```bash
pip install pdm
pdm install
```
Atau dengan pip:
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt scikit-learn kagglehub
```

### c. Menjalankan web app (model sudah tersedia di folder `model/`)
```bash
pdm run app          # atau: streamlit run app.py
```
Buka http://localhost:8501

### d. Notebook & test
```bash
pdm run notebook     # buka notebook dokumentasi (source_code/)
pdm run test         # jalankan 8 test otomatis
```

### e. (Opsional) Melatih ulang model dari awal
```bash
# 1. Unduh dataset dari Kaggle dan ekstrak ke data/raw/
python -c "import kagglehub; kagglehub.dataset_download('muratkokludataset/rice-image-dataset', output_dir='data/raw')"
# 2. Siapkan subset & split
pdm run prepare
# 3. Latih kedua model
pdm run train-cnn
pdm run train-mobilenet
# 4. Bandingkan hasil & buat contoh Grad-CAM
pdm run compare
pdm run gradcam
```

---

## 7. Struktur Repository
```
├── .devcontainer/                  # Konfigurasi GitHub Codespaces / Dev Container
├── .streamlit/config.toml          # Tema web app
├── assets/                         # Hasil & gambar untuk README
│   ├── cnn/, mobilenetv2/          #   metrik, kurva training, confusion matrix, report
│   ├── tuning/                     #   hasil eksperimen hyperparameter tuning (Run A–E)
│   ├── samples/                    #   contoh citra (data test) untuk demo web
│   ├── comparison.png / .md        #   perbandingan kedua model
│   └── gradcam_examples.png        #   contoh Grad-CAM
├── model/                          # Model final: cnn.keras, mobilenetv2.keras
├── source_code/                    # Kode eksperimen & training
│   ├── UAP_Rice_Classification.ipynb  # Notebook: EDA, arsitektur, evaluasi, Grad-CAM, analisis kesalahan
│   ├── prepare_data.py             #   subset berimbang + split train/val/test
│   ├── train.py                    #   arsitektur, training, evaluasi kedua model
│   ├── evaluate.py                 #   evaluasi ulang model final
│   ├── compare.py                  #   tabel & grafik perbandingan
│   └── gradcam_examples.py         #   grid contoh Grad-CAM
├── src/streamlit_citra_uap/        # Modul yang dipakai web app
│   └── gradcam.py                  #   implementasi Grad-CAM
├── tests/                          # Test otomatis (pytest): model, Grad-CAM, web app
├── app.py                          # Web app Streamlit
├── requirements.txt                # Dependensi deploy (Streamlit Cloud)
├── pyproject.toml                  # Konfigurasi PDM + script
└── pdm.lock                        # Versi dependensi terkunci (PDM)
```

---

## 8. Link Live Demo
_LINK_STREAMLIT_
