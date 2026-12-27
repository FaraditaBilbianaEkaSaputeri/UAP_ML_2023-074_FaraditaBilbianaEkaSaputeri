# RiceVision: Rice Variety Classification System
### Deep Learning-Based Rice Grain Image Classification with Grad-CAM

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](_LINK_STREAMLIT_)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21-orange.svg)](https://www.tensorflow.org/)
[![Streamlit 1.59](https://img.shields.io/badge/Streamlit-1.59-FF4B4B.svg)](https://streamlit.io/)

<div align="center">
  <img src="https://img.shields.io/badge/Accuracy-99.11%25-brightgreen" alt="Best Accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Models">
  <img src="https://img.shields.io/badge/Classes-5-purple" alt="Classes">
  <img src="https://img.shields.io/badge/Dataset-15.000%20citra-yellow" alt="Dataset">
  <img src="https://img.shields.io/badge/XAI-Grad--CAM-red" alt="XAI">
</div>

---

## Daftar Isi
- [Overview](#overview)
- [Dataset](#dataset)
- [Arsitektur Model](#arsitektur-model)
- [Perbandingan Performa](#perbandingan-performa)
- [Performa per Kelas](#performa-per-kelas)
- [Analisis Kesalahan](#analisis-kesalahan)
- [Explainable AI: Grad-CAM](#explainable-ai-grad-cam)
- [Eksperimen Peningkatan Akurasi](#eksperimen-peningkatan-akurasi)
- [Perbandingan Menyeluruh](#perbandingan-menyeluruh)
- [Fitur Utama](#fitur-utama)
- [Instalasi](#instalasi)
- [Penggunaan](#penggunaan)
- [Live Demo](#live-demo)
- [Struktur Proyek](#struktur-proyek)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)
- [Kontributor](#kontributor)

---

## Overview

Proyek ini membangun **sistem klasifikasi varietas beras** berbasis *deep learning* untuk
mengenali lima varietas dari citra satu butir beras: **Arborio**, **Basmati**, **Ipsala**,
**Jasmine**, dan **Karacadag**. Dua arsitektur dibandingkan, yaitu **CNN yang dibangun dari nol**
dan **MobileNetV2 (transfer learning)**, lalu keputusan model dijelaskan dengan **Grad-CAM**.

### Latar Belakang
Beras adalah makanan pokok utama di Indonesia. Setiap varietas memiliki harga, rasa, dan
kegunaan yang berbeda. Basmati dan Jasmine, misalnya, termasuk beras premium yang harganya jauh
di atas beras biasa, sehingga membuka peluang **pengoplosan** (mencampur varietas murah ke
varietas premium). Pemeriksaan visual secara manual lambat, subjektif, dan bergantung pada
keahlian petugas. Karena bentuk, ukuran, dan tekstur butir berbeda antarvarietas, *computer
vision* dapat membantu identifikasi secara otomatis, cepat, dan konsisten.

### Konteks Akademik
- **Mata Kuliah**: Praktikum Machine Learning (Kelas D)
- **Institusi**: Laboratorium Informatika, Universitas Muhammadiyah Malang
- **Jenis Proyek**: Ujian Akhir Praktikum (UAP)
- **Tema**: Agriculture, Image Data

### Sorotan Proyek
- Dua model deep learning: CNN Custom dan MobileNetV2 (transfer learning + fine-tuning)
- Akurasi test **99,11%** (MobileNetV2) dan **98,89%** (CNN Custom)
- Explainable AI dengan **Grad-CAM**, termasuk mode bandingkan dua model berdampingan
- Analisis kesalahan dan analisis keyakinan (*confidence*) prediksi
- Eksperimen *hyperparameter tuning* yang terdokumentasi (Run A sampai E)
- Web app interaktif: prediksi tunggal, sortir massal, unduh CSV, dan evaluasi model

---

## Dataset

### Informasi Dataset
- **Sumber**: [Kaggle - Rice Image Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)
- **Ukuran asli**: 75.000 citra (15.000 per kelas)
- **Kelas**: 5 varietas (Arborio, Basmati, Ipsala, Jasmine, Karacadag)
- **Format citra**: RGB 250x250 px, satu butir beras di atas latar hitam
- **Ukuran input model**: 160x160 px
- **Dipakai**: **15.000 citra** (3.000 per kelas, diambil acak berimbang dengan `seed=42`)

### Distribusi Kelas

| Varietas | Train | Validation | Test | Total |
|----------|-------|------------|------|-------|
| **Arborio** | 2.100 | 450 | 450 | 3.000 |
| **Basmati** | 2.100 | 450 | 450 | 3.000 |
| **Ipsala** | 2.100 | 450 | 450 | 3.000 |
| **Jasmine** | 2.100 | 450 | 450 | 3.000 |
| **Karacadag** | 2.100 | 450 | 450 | 3.000 |
| **Total** | 10.500 | 2.250 | 2.250 | **15.000** |

### Visualisasi Distribusi Data
```
Arborio   (20%)  ████████████████████
Basmati   (20%)  ████████████████████
Ipsala    (20%)  ████████████████████
Jasmine   (20%)  ████████████████████
Karacadag (20%)  ████████████████████
```

### Ciri Bentuk Butir (rata-rata hasil EDA)

| Varietas | Panjang (px) | Lebar (px) | Rasio P/L | Ciri |
|----------|--------------|------------|-----------|------|
| Arborio | 137,4 | 71,1 | 1,9 | Sedang, gemuk |
| Basmati | 202,4 | 48,5 | 4,2 | Paling panjang dan ramping |
| Ipsala | 198,1 | 92,7 | 2,1 | Paling besar dan lebar |
| Jasmine | 145,5 | 47,8 | 3,1 | Panjang, ramping |
| Karacadag | 114,2 | 72,2 | 1,6 | Pendek, membulat |

### Penanganan Data
- **Kelas sudah seimbang**, jadi tidak diperlukan *class weight*.
- Subset 15.000 citra dipilih karena training dilakukan di CPU. Jumlah ini tetap memenuhi syarat
  UAP (minimal 5.000 citra dan 3 kelas).
- **Augmentasi on-the-fly** (hanya data latih, tidak menambah jumlah data): *random flip*
  horizontal/vertikal, rotasi hingga ±54° (faktor 0,15), zoom ±10%. Butir beras bisa muncul dalam
  orientasi apa pun, jadi augmentasi ini realistis.

---

## Arsitektur Model

### 1. CNN Custom (dibangun dari nol)

**Gambaran Arsitektur:**
```
Input (160x160x3)
    ↓
Rescaling (1/255)
    ↓
Conv2D(32)  → BatchNorm → ReLU → MaxPool
    ↓
Conv2D(64)  → BatchNorm → ReLU → MaxPool
    ↓
Conv2D(128) → BatchNorm → ReLU → MaxPool
    ↓
Conv2D(256) → BatchNorm → ReLU          ← layer target Grad-CAM (20x20)
    ↓
GlobalAveragePooling → Dropout(0.4)
    ↓
Dense(128, relu) → Dropout(0.3)
    ↓
Dense(5, softmax)
```

**Karakteristik:**
- 4 blok konvolusi dengan filter bertambah (32 → 64 → 128 → 256)
- Batch Normalization setelah setiap konvolusi
- Global Average Pooling untuk mengurangi overfitting
- Total parameter: **423.397** (trainable 422.437)

**Konfigurasi Training:**
- Optimizer: Adam (lr = 1e-3)
- Loss: Categorical Crossentropy
- Epoch: maks 15 (berhenti di epoch 10 oleh EarlyStopping, bobot terbaik epoch 6)
- Batch size: 32
- Augmentasi `fill_mode=reflect`
- Callback: EarlyStopping (patience 4, restore_best_weights), ReduceLROnPlateau, ModelCheckpoint (val_accuracy)

---

### 2. MobileNetV2 (Transfer Learning)

**Gambaran Arsitektur:**
```
Input (160x160x3)
    ↓
Rescaling ke [-1, 1]
    ↓
MobileNetV2 (pretrained ImageNet, tanpa top)   ← layer target Grad-CAM (5x5)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(5, softmax)
```

**Strategi Transfer Learning:**
- **Tahap 1 (feature extraction)**: seluruh backbone dibekukan, hanya head yang dilatih (maks 8 epoch, lr 1e-3)
- **Tahap 2 (fine-tuning)**: 60 layer teratas dibuka, BatchNorm tetap beku (maks 10 epoch, lr 1e-4)
- Total epoch berjalan: 8 + 9 (EarlyStopping)
- Total parameter: **2.264.389**
- Augmentasi `fill_mode=constant` (area kosong diisi hitam, sama seperti latar asli)

**Keunggulan:**
- Ringan dan efisien untuk ukuran model transfer learning
- Cocok untuk perangkat mobile/edge
- Fitur pretrained ImageNet sudah matang, cukup disesuaikan lewat fine-tuning

**Preprocessing:**
- Skala input ke rentang [-1, 1] sesuai MobileNetV2 (sudah ada di dalam model)

---

## Perbandingan Performa

Semua angka dihitung pada **data test (2.250 citra)** yang tidak pernah dilihat model selama
training maupun pemilihan model.

### Perbandingan Akurasi Keseluruhan

| Model | Accuracy | Precision | Recall | F1-Score | Parameter | Ukuran | Waktu Training | Inferensi |
|-------|----------|-----------|--------|----------|-----------|--------|----------------|-----------|
| **MobileNetV2** | **99,11%** | **99,12%** | **99,11%** | **99,11%** | 2,26 jt | 25,2 MB | 15,8 menit (17 epoch) | 16,9 ms |
| **CNN Custom** | 98,89% | 98,90% | 98,89% | 98,89% | **0,42 jt** | **5,2 MB** | 22,6 menit (10 epoch) | **10,7 ms** |

<sub>Precision, recall, dan F1 memakai rata-rata macro. Training dan inferensi (batch 32, per citra) diukur di CPU laptop; angkanya bisa berbeda antarmesin.</sub>

### Visualisasi Performa
```
Akurasi Test
MobileNetV2  ██████████████████████████████████████████████████  99,11%  (20 salah)
CNN Custom   █████████████████████████████████████████████████▌  98,89%  (25 salah)
```

![Perbandingan Model](assets/comparison.png)

### Visualisasi Akurasi dan Loss

#### CNN Custom
![CNN Accuracy and Loss](assets/cnn/training_curves.png)

#### MobileNetV2
![MobileNetV2 Accuracy and Loss](assets/mobilenetv2/training_curves.png)

Garis putus-putus pada kurva MobileNetV2 menandai awal tahap fine-tuning. Validasi CNN Custom sempat turun tajam di epoch 7, tetapi bobot yang disimpan adalah bobot terbaik (epoch 6, val acc 98,98%) berkat ModelCheckpoint dan EarlyStopping.

---

## Performa per Kelas

### 1. Arborio

| Model | Precision | Recall | F1-Score | Akurasi Kelas |
|-------|-----------|--------|----------|---------------|
| **MobileNetV2** | 0,976 | **0,993** | **0,985** | **99,3%** |
| **CNN Custom** | **1,000** | 0,960 | 0,980 | 96,0% |

**Unggul: MobileNetV2**
- Recall CNN paling rendah di kelas ini: 18 butir Arborio salah dikenali (11 sebagai Jasmine, 6 sebagai Karacadag)
- Precision CNN sempurna: setiap prediksi "Arborio" dari CNN selalu benar

---

### 2. Basmati

| Model | Precision | Recall | F1-Score | Akurasi Kelas |
|-------|-----------|--------|----------|---------------|
| **MobileNetV2** | **1,000** | 0,987 | 0,993 | 98,7% |
| **CNN Custom** | 0,987 | **1,000** | **0,993** | **100%** |

**Seimbang**
- Butir paling panjang dan ramping (rasio 4,2), jadi mudah dibedakan
- CNN mengenali semua Basmati; MobileNetV2 salah 6 butir (dikira Jasmine)

---

### 3. Ipsala

| Model | Precision | Recall | F1-Score | Akurasi Kelas |
|-------|-----------|--------|----------|---------------|
| **MobileNetV2** | **1,000** | **1,000** | **1,000** | **100%** |
| **CNN Custom** | 0,998 | **1,000** | 0,999 | **100%** |

**Unggul: MobileNetV2 (sempurna)**
- Butir paling besar dan lebar, sehingga paling mudah dikenali kedua model

---

### 4. Jasmine

| Model | Precision | Recall | F1-Score | Akurasi Kelas |
|-------|-----------|--------|----------|---------------|
| **MobileNetV2** | **0,987** | 0,980 | **0,983** | 98,0% |
| **CNN Custom** | 0,974 | **0,987** | 0,980 | **98,7%** |

**Unggul tipis: MobileNetV2**
- Kelas tersulit untuk MobileNetV2: 9 butir Jasmine dikira Arborio

---

### 5. Karacadag

| Model | Precision | Recall | F1-Score | Akurasi Kelas |
|-------|-----------|--------|----------|---------------|
| **MobileNetV2** | **0,993** | 0,996 | **0,995** | 99,6% |
| **CNN Custom** | 0,987 | **0,998** | 0,992 | **99,8%** |

**Seimbang**
- Butir paling pendek dan membulat (rasio 1,6); kesalahan utama tertukar dengan Arborio

---

## Analisis Kesalahan

Analisis dihasilkan oleh [`source_code/error_analysis.py`](source_code/error_analysis.py);
ringkasannya tersimpan di `assets/<model>/error_analysis.json`.

### MobileNetV2 (Model Terbaik): Analisis Detail

#### Pola Kesalahan

| Label Asli | Prediksi | Jumlah | Persentase dari 20 kesalahan | Rata-rata Keyakinan |
|------------|----------|--------|------------------------------|---------------------|
| Jasmine | Arborio | 9 | 45% | 0,767 |
| Basmati | Jasmine | 6 | 30% | 0,841 |
| Arborio | Karacadag | 3 | 15% | 0,820 |
| Karacadag | Arborio | 2 | 10% | 0,870 |

#### Confusion Matrix
![MobileNetV2 Confusion Matrix](assets/mobilenetv2/confusion_matrix.png)

#### Temuan Utama
1. **Jasmine → Arborio** adalah kesalahan paling sering (9 kesalahan). Butir Jasmine yang lebih pendek dari biasanya mirip Arborio.
2. **Basmati → Jasmine** di urutan kedua (6 kesalahan). Keduanya sama-sama berbutir panjang dan hanya berbeda tingkat kerampingannya.
3. Analisis keyakinan:
   - Prediksi benar: rata-rata keyakinan **0,993**
   - Prediksi salah: rata-rata keyakinan **0,808**
   - **Selisih keyakinan: 0,185**

#### Sebaran Kesalahan per Tingkat Keyakinan

| Tingkat Keyakinan | Jumlah Kesalahan | Persentase |
|-------------------|------------------|------------|
| Rendah (< 0,6) | 3 | 15% |
| Sedang (0,6 - 0,8) | 7 | 35% |
| Tinggi (≥ 0,8) | 10 | 50% |

#### Contoh Citra Salah Klasifikasi
![MobileNetV2 Misclassified Sample](assets/mobilenetv2/misclassified.png)

**Temuan penting**: separuh kesalahan MobileNetV2 terjadi dengan keyakinan tinggi (≥ 0,8). Model
ini jarang salah, tetapi ketika salah ia cenderung **terlalu yakin** (*overconfident*). Penyebabnya
sebagian besar butir yang bentuknya memang berada di perbatasan dua varietas.

---

### CNN Custom: Analisis Kesalahan

#### Confusion Matrix
![CNN Confusion Matrix](assets/cnn/confusion_matrix.png)

#### Sorotan Confusion Matrix
- **Arborio → Jasmine**: 11 kesalahan (44% dari 25 kesalahan), rata-rata keyakinan 0,645
- **Arborio → Karacadag**: 6 kesalahan (24%), rata-rata keyakinan 0,676
- **Jasmine → Basmati**: 6 kesalahan (24%), rata-rata keyakinan 0,719
- Sisanya: Arborio → Ipsala (1) dan Karacadag → Jasmine (1)

#### Analisis Keyakinan
- Prediksi benar: **0,976**
- Prediksi salah: **0,668**
- Selisih keyakinan: **0,308**

| Tingkat Keyakinan | Jumlah Kesalahan | Persentase |
|-------------------|------------------|------------|
| Rendah (< 0,6) | 9 | 36% |
| Sedang (0,6 - 0,8) | 11 | 44% |
| Tinggi (≥ 0,8) | 5 | 20% |

#### Contoh Citra Salah Klasifikasi
![CNN Misclassified Sample](assets/cnn/misclassified.png)

**Observasi**: CNN Custom sedikit lebih sering salah, tetapi selisih keyakinannya jauh lebih
besar (0,308 vs 0,185). Saat CNN salah, keyakinannya biasanya rendah, sehingga kesalahannya lebih
mudah dideteksi. Karena itu web app menampilkan **peringatan bila keyakinan di bawah 60%**.

---

## Explainable AI: Grad-CAM

Grad-CAM (Selvaraju dkk., 2017) menghitung gradien skor kelas prediksi terhadap *feature map*
konvolusi terakhir, merata-ratakannya per channel sebagai bobot, lalu menjumlahkan *feature map*
berbobot menjadi heatmap. Area merah adalah bagian citra yang paling memengaruhi keputusan model.
Implementasi: [`src/streamlit_citra_uap/gradcam.py`](src/streamlit_citra_uap/gradcam.py).

![Grad-CAM](assets/gradcam_examples.png)

**Temuan:**
- **CNN Custom** memusatkan perhatian pada **ujung dan tepi butir** (kontur). Heatmap lebih detail (20x20).
- **MobileNetV2** melihat **badan butir secara keseluruhan**. Heatmap lebih kasar (5x5).
- Kedua model fokus pada butir beras, bukan latar belakang, jadi model tidak memakai fitur yang tidak relevan.
- Pada contoh di atas, CNN salah memprediksi satu butir **Arborio** sebagai **Karacadag** (93,8%)
  karena butirnya pendek dan membulat, sedangkan MobileNetV2 benar. Kasus ini bisa dicoba langsung
  di web lewat mode **"Bandingkan keduanya"**.

---

## Eksperimen Peningkatan Akurasi

Model final dipilih berdasarkan **akurasi validasi terbaik**, bukan akurasi test, agar data test
tetap menjadi penilaian yang jujur.

| Run | Model | Konfigurasi | Val Acc Terbaik | Test Acc |
|-----|-------|-------------|-----------------|----------|
| A | MobileNetV2 | FT 30 layer teratas, lr 1e-5, 5 epoch, augmentasi `reflect` | 96,71% | 95,96% |
| B | MobileNetV2 | FT **60 layer**, lr **1e-4**, 10 epoch, augmentasi `reflect` | 98,76% | 98,62% |
| **C (final)** | MobileNetV2 | seperti B + augmentasi `fill_mode=constant` (latar hitam) | **98,89%** | **99,11%** |
| **D (final)** | CNN Custom | lr 1e-3, augmentasi `reflect` | **98,98%** | **98,89%** |
| E | CNN Custom | lr 5e-4, augmentasi `fill_mode=constant` | 98,18% | 97,91% |

```
Test Accuracy
Run A  MobileNetV2  ████████████████████████████████████████████████    95,96%
Run B  MobileNetV2  █████████████████████████████████████████████████▎  98,62%
Run C  MobileNetV2  ██████████████████████████████████████████████████  99,11%  (final)
Run D  CNN Custom   █████████████████████████████████████████████████▌  98,89%  (final)
Run E  CNN Custom   █████████████████████████████████████████████████   97,91%
```

**Temuan:**
- **Fine-tuning lebih dalam dan learning rate lebih besar (A → B)** menaikkan akurasi MobileNetV2
  sebesar **+2,66 poin**. Dengan lr 1e-5, bobot pretrained hampir tidak berubah dalam 5 epoch.
- **Mengisi area kosong augmentasi dengan hitam (B → C)** sedikit membantu MobileNetV2 karena citra
  hasil augmentasi jadi lebih mirip citra asli (latar hitam polos).
- Pada CNN Custom, perubahan serupa (D → E) **tidak membantu**. CNN yang dilatih dari nol lebih
  sensitif terhadap inisialisasi dan learning rate, dan validasinya tetap fluktuatif, sehingga
  konfigurasi D dipertahankan.

Kurva dan metrik setiap run ada di [`assets/tuning/`](assets/tuning): `mobilenetv2_baseline_*` = Run A,
`mobilenetv2_v1_*` = Run B, `mobilenetv2_v2_*` = Run C, `cnn_v1_*` = Run D, `cnn_v2_*` = Run E.

---

## Perbandingan Menyeluruh

### Kelebihan dan Kekurangan

| Model | Kelebihan | Kekurangan | Penggunaan Terbaik |
|-------|-----------|------------|--------------------|
| **MobileNetV2** | • Akurasi tertinggi (99,11%)<br>• Ipsala sempurna (100%)<br>• Kurva validasi jauh lebih stabil (0,88 - 0,99)<br>• Training lebih cepat berkat fitur pretrained | • Ukuran 5x lebih besar (25,2 MB)<br>• Inferensi lebih lambat<br>• Cenderung terlalu yakin saat salah<br>• Heatmap Grad-CAM kasar (5x5) | Aplikasi yang mengutamakan akurasi, misalnya pemeriksaan mutu beras di gudang |
| **CNN Custom** | • Paling ringan (423 ribu parameter, 5,2 MB)<br>• Inferensi tercepat (10,7 ms)<br>• Tidak bergantung pada bobot pretrained<br>• Keyakinan rendah saat salah, mudah dideteksi<br>• Heatmap Grad-CAM lebih detail | • Akurasi sedikit lebih rendah (98,89%)<br>• Recall Arborio paling rendah (96%)<br>• Kurva validasi fluktuatif, sempat turun ke 0,42 (efek BatchNorm saat dilatih dari nol) | Perangkat murah atau edge, misalnya mesin sortir beras berbasis Raspberry Pi |

### Kesimpulan
1. **Kedua model sangat akurat (> 98,8%).** Bentuk dan ukuran butir pada dataset ini sangat
   diskriminatif dan citranya seragam (satu butir di atas latar hitam). Hasil ini sejalan dengan
   paper asli dataset (Koklu dkk., 2021).
2. **MobileNetV2 unggul tipis (+0,22 poin; 20 vs 25 kesalahan dari 2.250 citra)** karena fitur
   pretrained ImageNet sudah matang.
3. **CNN Custom jauh lebih efisien** dengan selisih akurasi yang sangat kecil.
4. **Kurva validasi CNN tidak stabil** karena statistik *moving mean/variance* BatchNorm belum
   stabil pada model yang dilatih dari nol. ModelCheckpoint dan EarlyStopping
   (`restore_best_weights`) memastikan bobot yang disimpan adalah bobot validasi terbaik.

---

## Fitur Utama

Web app **RiceVision Lab** memakai gaya visual dashboard Modul 6 dengan tema hijau pertanian:
latar krem berpola daun dan bulir padi, sidebar hijau, kartu bergaris tebal, font Fredoka/Nunito,
dan grafik interaktif Plotly.

### Beranda
- Ringkasan proyek dan statistik dataset
- Kartu kedua model beserta akurasinya

### Klasifikasi Beras (prediksi tunggal)
- Sumber citra: contoh data test (atau acak), upload, atau foto kamera
- Pilih model: **MobileNetV2**, **CNN Custom**, atau **Bandingkan keduanya**
- Grafik probabilitas kelima varietas
- **Grad-CAM**: citra asli, heatmap, dan overlay dengan transparansi yang dapat diatur
- Indikator kesepakatan model dan peringatan bila keyakinan < 60%

### Sortir Massal (prediksi batch)
- Upload banyak citra sekaligus, atau pakai 10 contoh citra
- Tabel probabilitas dan diagram donat distribusi varietas
- Galeri hasil prediksi
- Unduh hasil sebagai CSV

### Evaluasi Model
- Metrik, kurva akurasi/loss interaktif, confusion matrix, classification report
- Grafik dan tabel perbandingan kedua model
- Tabel eksperimen tuning Run A sampai E

### Kenali Varietas
- Kartu 5 varietas (asal, ciri butir, olahan khas) dengan contoh foto
- Grafik rasio panjang/lebar butir

### Cara Kerja
- Alur dari data sampai prediksi, preprocessing, dan langkah Grad-CAM

---

## Instalasi

### Prasyarat
- Python 3.12
- pip atau PDM
- RAM 4 GB atau lebih
- GPU tidak wajib (seluruh training proyek ini dilakukan di CPU)

### Langkah 1: Clone Repository
```bash
git clone https://github.com/FaraditaBilbianaEkaSaputeri/UAP_ML_2023-074_FaraditaBilbianaEkaSaputeri.git
cd UAP_ML_2023-074_FaraditaBilbianaEkaSaputeri
```

### Langkah 2: Install Dependensi

**Dengan PDM (disarankan):**
```bash
# Install PDM bila belum ada
pip install pdm

# Install dependensi proyek
pdm install
```

**Dengan pip:**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

### Langkah 3: Model
Model final sudah tersedia di folder `model/`, jadi tidak perlu training ulang:
- `model/cnn.keras` - CNN Custom (5,2 MB)
- `model/mobilenetv2.keras` - MobileNetV2 (25,2 MB)

---

## Penggunaan

### Menjalankan Secara Lokal

#### Dengan PDM:
```bash
pdm run app
```

#### Dengan Python langsung:
```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501`.

### Menggunakan Dashboard

#### 1. Klasifikasi satu citra
```python
# Buka menu "Klasifikasi Beras"
# Pilih model: MobileNetV2 / CNN Custom / Bandingkan keduanya
# Pilih contoh citra, upload foto, atau ambil dari kamera
# Lihat prediksi, probabilitas, dan heatmap Grad-CAM
```

#### 2. Sortir massal
```python
# Buka menu "Sortir Massal"
# Upload beberapa citra (atau klik "Pakai 10 contoh citra")
# Lihat tabel dan distribusi hasil
# Unduh hasil sebagai CSV
```

### Contoh Penggunaan Kode
```python
import numpy as np
import tensorflow as tf
from PIL import Image
from src.streamlit_citra_uap.gradcam import TARGET_LAYERS, compute_gradcam, overlay_heatmap

CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

# Muat model (preprocessing sudah ada di dalam model)
model = tf.keras.models.load_model("model/mobilenetv2.keras", compile=False)

# Muat citra dan ubah ke 160x160
image = Image.open("assets/samples/Basmati_1.jpg").convert("RGB").resize((160, 160))
batch = np.asarray(image, dtype=np.float32)[None]

# Prediksi + Grad-CAM
cam, prob = compute_gradcam(model, batch, TARGET_LAYERS["mobilenetv2"])
print(f"Varietas  : {CLASSES[prob.argmax()]}")
print(f"Keyakinan : {prob.max():.2%}")

overlay, heatmap = overlay_heatmap(image, cam)
overlay.save("gradcam_overlay.png")
```

### Notebook, Test, dan Training Ulang
```bash
pdm run notebook        # notebook dokumentasi: EDA, arsitektur, evaluasi, Grad-CAM
pdm run test            # 8 test otomatis (model, Grad-CAM, web app)

# (Opsional) training ulang dari awal
python -c "import kagglehub; kagglehub.dataset_download('muratkokludataset/rice-image-dataset', output_dir='data/raw')"
pdm run prepare         # subset berimbang + split train/val/test
pdm run train-cnn
pdm run train-mobilenet
pdm run compare         # tabel & grafik perbandingan
pdm run gradcam         # grid contoh Grad-CAM
pdm run error-analysis  # analisis kesalahan & keyakinan
```

---

## Live Demo

### Coba Sekarang
Akses live demo di: **[RiceVision Lab](_LINK_STREAMLIT_)**

### Fitur Demo:
- Kedua model tersedia, termasuk mode bandingkan berdampingan
- Prediksi tunggal dan sortir massal
- Visualisasi Grad-CAM secara langsung
- Grafik evaluasi interaktif
- Tanpa instalasi

### Contoh Citra:
Web app menyediakan 10 contoh citra dari data test (folder `assets/samples/`). Untuk upload atau
kamera, gunakan foto **satu butir beras** di atas **latar hitam polos**, difoto dari atas dan
cukup dekat, agar mirip dengan data latih.

---

## Struktur Proyek
```
UAP_ML_2023-074_FaraditaBilbianaEkaSaputeri/
│
├── .devcontainer/                    # Konfigurasi GitHub Codespaces / Dev Container
├── .streamlit/config.toml            # Tema web app (hijau pertanian)
│
├── assets/                           # Hasil evaluasi & gambar README
│   ├── cnn/                          # CNN Custom
│   │   ├── metrics.json
│   │   ├── history.json
│   │   ├── evaluation.json
│   │   ├── error_analysis.json
│   │   ├── classification_report.txt
│   │   ├── training_curves.png
│   │   ├── confusion_matrix.png
│   │   └── misclassified.png
│   ├── mobilenetv2/                  # MobileNetV2 (isi sama seperti cnn/)
│   ├── tuning/                       # Eksperimen hyperparameter tuning (Run A-E)
│   ├── samples/                      # 10 contoh citra data test untuk demo
│   ├── comparison.png / .md          # Perbandingan kedua model
│   └── gradcam_examples.png          # Contoh Grad-CAM
│
├── model/                            # Model final
│   ├── cnn.keras
│   └── mobilenetv2.keras
│
├── source_code/                      # Kode eksperimen & training
│   ├── UAP_Rice_Classification.ipynb # Notebook dokumentasi
│   ├── prepare_data.py               # Subset berimbang + split
│   ├── train.py                      # Arsitektur, training, evaluasi
│   ├── evaluate.py                   # Evaluasi ulang model final
│   ├── compare.py                    # Tabel & grafik perbandingan
│   ├── gradcam_examples.py           # Grid contoh Grad-CAM
│   └── error_analysis.py             # Analisis kesalahan & keyakinan
│
├── src/streamlit_citra_uap/          # Modul untuk web app
│   ├── __init__.py
│   └── gradcam.py                    # Implementasi Grad-CAM
│
├── tests/test_models.py              # Test otomatis (pytest)
├── app.py                            # Web app Streamlit (RiceVision Lab)
├── pyproject.toml                    # Konfigurasi PDM + script
├── pdm.lock                          # Versi dependensi terkunci
├── requirements.txt                  # Dependensi deploy (Streamlit Cloud)
├── README.md                         # File ini
└── .gitignore
```

---

## Teknologi yang Digunakan

### Framework Deep Learning
- ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange?logo=tensorflow)
- ![Keras](https://img.shields.io/badge/Keras-3.15-red?logo=keras)

### Framework Web
- ![Streamlit](https://img.shields.io/badge/Streamlit-1.59-red?logo=streamlit)

### Pemrosesan Data
- ![NumPy](https://img.shields.io/badge/NumPy-2.5-blue?logo=numpy)
- ![Pandas](https://img.shields.io/badge/Pandas-3.0-darkblue?logo=pandas)
- ![Pillow](https://img.shields.io/badge/Pillow-12.3-green)

### Visualisasi
- ![Plotly](https://img.shields.io/badge/Plotly-6.8-purple?logo=plotly)
- ![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-blue)

### Manajemen Paket & Testing
- ![PDM](https://img.shields.io/badge/PDM-Package_Manager-blueviolet)
- ![pytest](https://img.shields.io/badge/pytest-8_tests-0A9EDC?logo=pytest)

---

## Pengembangan Selanjutnya

### Rencana Fitur
1. **Lebih banyak varietas**: menambah varietas lokal Indonesia (IR64, Pandan Wangi, Rojolele)
2. **Deteksi multi-butir**: mendeteksi dan mengklasifikasi banyak butir dalam satu foto (object detection)
3. **Estimasi kadar oplosan**: menghitung persentase tiap varietas dalam satu sampel beras
4. **Model ensemble**: menggabungkan prediksi CNN dan MobileNetV2
5. **Deploy edge**: konversi ke TensorFlow Lite untuk Raspberry Pi atau aplikasi mobile

### Arah Riset
- Kalibrasi keyakinan (misalnya *temperature scaling*) untuk mengurangi prediksi salah yang terlalu yakin
- Generalisasi ke foto dengan latar dan pencahayaan yang beragam
- Perbandingan dengan arsitektur lain (EfficientNet, Vision Transformer)

---

## Referensi

### Dataset
- Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). *Classification of rice varieties with deep learning methods*. Computers and Electronics in Agriculture, 187, 106285. [Link](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)

### Arsitektur Model & XAI
- Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training*. ICML.

### Tools & Framework
- Abadi, M., et al. (2016). *TensorFlow: Large-Scale Machine Learning*. OSDI.
- Streamlit Inc. *Streamlit Documentation*. [Link](https://docs.streamlit.io/)

---

## Kontributor

### Pengembang
- **Faradita Bilbiana Eka Saputeri** - Developer & ML Engineer
  - Persiapan data dan EDA
  - Training dan optimasi model
  - Pengembangan web app
  - Dokumentasi

### Pembimbing
- **Asisten Laboratorium Informatika UMM** - Praktikum Machine Learning Kelas D

---

## Ucapan Terima Kasih

- **Murat Koklu dkk.** dan **Kaggle** atas Rice Image Dataset
- Tim **TensorFlow** dan **Keras** atas framework deep learning
- **Streamlit** atas framework web yang mudah digunakan
- **Asisten Laboratorium Informatika UMM** atas bimbingan selama praktikum

---

## Kontak

### Link Proyek
- **Live Demo**: [Streamlit Cloud](_LINK_STREAMLIT_)
- **Repository**: [GitHub](https://github.com/FaraditaBilbianaEkaSaputeri/UAP_ML_2023-074_FaraditaBilbianaEkaSaputeri)
- **Dataset**: [Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)

### GitHub
- [@FaraditaBilbianaEkaSaputeri](https://github.com/FaraditaBilbianaEkaSaputeri)

---

<div align="center">

### Beri bintang pada repository ini jika bermanfaat

**Dibuat untuk UAP Praktikum Machine Learning - Universitas Muhammadiyah Malang**

</div>

---

## Ringkasan Angka

<div align="center">

| Metrik | Nilai |
|--------|-------|
| Akurasi Terbaik | 99,11% (MobileNetV2) |
| Model Dilatih | 2 |
| Varietas Dikenali | 5 |
| Citra Test | 2.250 |
| Waktu Inferensi | 10,7 - 16,9 ms/citra (CPU) |
| F1-Score Terbaik | 0,9911 (MobileNetV2) |
| Model Teringan | CNN Custom (5,2 MB) |

</div>

---

**Terakhir diperbarui**: Desember 2026 | **Versi**: 1.0.0
