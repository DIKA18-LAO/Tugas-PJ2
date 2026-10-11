# Robot Trash Sorting Patroli Otonom - Lab BRAIL
## Transfer Learning & Fine-Tuning Model Visi (RET503 - Pertemuan 3)

[![Course](https://img.shields.io/badge/Course-RET503%20Computer%20Vision%20%26%20Deep%20Learning-blue.svg)](https://polibatam.ac.id)
[![Institution](https://img.shields.io/badge/Politeknik%20Negeri%20Batam-Teknologi%20Rekayasa%20Robotika-orange.svg)](https://polibatam.ac.id)
[![CDIO Stage](https://img.shields.io/badge/CDIO%20Stage-Stage%20%232%20Design-green.svg)](#)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Torchvision-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python)](https://python.org)

---

## 📌 Ringkasan Eksekutif & Misi Projek
Repositori ini berisi seluruh artefak dan kode sumber untuk pemenuhan **Keluaran Praktikum P2 dan Tugas After-Class Pertemuan 3** pada mata kuliah **RET503 Computer Vision and Deep Learning**, Program Studi Sarjana Terapan **Teknologi Rekayasa Robotika**, Politeknik Negeri Batam.

### 🎯 Misi Persepsi Visual Robot
> *Robot mobile patroli otonom beroperasi secara kontinu di lantai laboratorium **BRAIL (Batamtel Robotics and Artificial Intelligence Laboratory)** untuk mendeteksi keberadaan sampah anorganik. Subsistem visi bertugas mengklasifikasikan objek sampah ke dalam tiga kelas target (**kertas**, **kaleng**, dan **botol plastik**) secara real-time dengan latensi rendah ($\le 35\text{ ms}$) dan akurasi tinggi ($\ge 90\%$), guna memicu aktuator pemungut dan pemilah sampah ke kompartemen penyimpanan yang sesuai.*

---

## 🗂️ Struktur Direktori Repositori

```text
├── checkpoints/                        # Model weights terbaik (.pth)
│   ├── best_resnet18_feature.pth
│   ├── best_resnet18_partial.pth       # [TERBAIK] Val Acc 95.56%
│   └── best_resnet18_scratch.pth
├── dataset_raw/                        # Dataset mentah lingkungan Lab BRAIL (>= 50 citra/kelas)
│   ├── metadata.csv                    # Log lengkap kondisi pengambilan (180 entri)
│   ├── botol_plastik/                  # 60 citra botol plastik PET transparan/berlabel
│   ├── kaleng/                         # 60 citra kaleng aluminium minuman
│   └── kertas/                         # 60 citra lembaran/remasan kertas HVS & karton
├── dataset_split/                      # Dataset train & val anti-data leakage
│   ├── split_summary.csv               # Ringkasan pembagian data
│   ├── train/                          # 135 citra (sesi 1, 2, 3)
│   └── val/                            # 45 citra (sesi 4 eksklusif)
├── docs/
│   └── desain_pipeline_persepsi.md     # Dokumen Desain Awal CDIO Stage #2 (Maks. 2 Halaman)
├── results/                            # Hasil eksperimen & visualisasi
│   ├── history_feature.csv             # Riwayat epoch mode Feature Extraction
│   ├── history_partial.csv             # Riwayat epoch mode Partial Fine-Tuning
│   ├── history_scratch.csv             # Riwayat epoch mode Scratch Training
│   ├── results_table.csv               # Tabel perbandingan metrik 3 mode
│   ├── latency_comparison.csv          # Tabel benchmark latensi ResNet-18 vs MobileNetV3
│   ├── training_comparison.png         # Grafik komparasi akurasi & loss vs epoch
│   └── latency_breakdown.png           # Grafik breakdown anggaran latensi 15 FPS
├── capture.py                          # Script pengambilan data kamera robot + metadata logger
├── split.py                            # Script pemisahan train/val berbasis sesi (anti-leakage)
├── train.py                            # Script pelatihan 3 mode transfer learning ResNet-18
├── latency.py                          # Script benchmark latensi inferensi onboard robot
├── generate_dataset.py                 # Generator dataset sampel representatif Lab BRAIL
├── requirements.txt                    # Dependensi pustaka Python
├── .gitignore                          # Filter file repository Git
└── README.md                           # Laporan analisis komprehensif & panduan proyek
```

---

## 📑 1. Dokumen Desain Awal Pipeline Persepsi (CDIO Stage #2)
Dokumen desain lengkap berformat formal telah disusun pada [docs/desain_pipeline_persepsi.md](docs/desain_pipeline_persepsi.md). Berikut adalah intisari dari 9 pilar desain:

1. **Misi Projek:** Deteksi & klasifikasi sampah otonom pada patroli rutin di lantai Lab BRAIL.
2. **Kelas Objek:** `botol_plastik`, `kaleng`, `kertas` (objek limbah paling umum di lab).
3. **Kamera & Dudukan:** Monocular RGB Camera (640x480 @ 30 FPS, input crop 224x224), tinggi 40 cm, sudut kemiringan $35^\circ$ miring ke bawah, jarak kerja efektif $0.3\text{ m} - 1.5\text{ m}$.
4. **Unit Komputasi:** Edge AI SBC NVIDIA Jetson Orin Nano (8GB) / Raspberry Pi 5, profil daya 15W.
5. **Target Kinerja & Anggaran Latensi:** Throughput $\ge 15\text{ FPS}$ (total budget per frame $\le 66.7\text{ ms}$, inferensi CNN $\le 35\text{ ms}$), Top-1 Accuracy $\ge 90\%$.
6. **Kandidat Model:** ResNet-18 (akurasi & stabilitas fitur tinggi) dan MobileNetV3-Small (kecepatan & efisiensi daya).
7. **Strategi Transfer Learning:** *Partial Fine-Tuning* pada `layer4` dan `fc` dengan *discriminative learning rate*.
8. **Rencana Data:** $\ge 50$ citra/kelas dengan variasi jarak, orientasi, pencahayaan lab (terang, redup, bayangan, jendela), latar lantai, dan gangguan (occlusion/blur).
9. **Analisis Risiko & Mitigasi:** Refleksi silau kaleng/botol (augmentasi `ColorJitter`), motion blur (shutter speed tinggi), dan kebocoran data (*session-based split*).

---

## 📸 2. Dataset Lingkungan Operasi (`dataset_raw/` & `metadata.csv`)
Dataset diambil dengan mereplikasi kondisi nyata lantai laboratorium robotika BRAIL Polibatam:
- **Total Citra:** 180 citra mentah (masing-masing **60 citra per kelas**, melampaui ambang batas minimal $\ge 50$ citra/kelas).
- **Format Penamaan File:** `<kelas>_<tanggal>_lab_<kondisi_cahaya>_<nomor_urut>.png`  
  *Contoh:* `botol_plastik_20261011_lab_terang_001.png`, `kaleng_20261011_lab_redup_003.png`.
- **Metadata Lengkap (`dataset_raw/metadata.csv`):** Setiap baris citra mencatat 9 atribut:
  `nama_file`, `kelas`, `tanggal`, `kondisi_cahaya`, `jarak`, `orientasi`, `latar`, `kondisi_khusus`, `sesi`.

### 🛡️ Pencegahan Data Leakage (Slide 24)
Sesuai peringatan pada Slide 24, pengambilan frame beruntun dari sudut/posisi identik dapat menyebabkan **data leakage** jika dibagi secara acak murni (*random shuffle*).
- **Solusi Penerapan:** Melalui script `split.py`, pembagian dilakukan berbasis grup sesi (`--strategy session`).
- Sesi 1 (*pagi*), Sesi 2 (*siang*), dan Sesi 3 (*sore*) dialokasikan untuk **Set Pelatihan (135 citra - 75%)**.
- Sesi 4 (*malam*) dialokasikan secara utuh dan eksklusif untuk **Set Validasi (45 citra - 25%)**.
- Hal ini memastikan model dievaluasi pada kondisi independen yang belum pernah dilihat saat pelatihan.

---

## 🔬 3. Eksperimen Tiga Mode Transfer Learning pada ResNet-18
Eksperimen dilakukan selama 10 epoch dengan optimizer Adam, scheduler `CosineAnnealingLR`, serta pipeline augmentasi data (`RandomResizedCrop(224)`, `RandomHorizontalFlip()`, `ColorJitter(0.2, 0.2, 0.2)`).

### 📊 Tabel Hasil Komparatif (Slide 23 & 25)
| Mode | Bobot Awal | Lapisan yang Dilatih | Learning Rate | Akurasi Val Terbaik | Waktu Pelatihan | Epoch saat $\ge 90\%$ |
|---|---|---|---|---|---|---|
| **Feature Extraction** | Pretrained ImageNet | `fc` saja (backbone beku) | `1e-3` | **86.67%** | **57.3 detik** | Tidak tercapai (plateau) |
| **Partial Fine-Tuning** | Pretrained ImageNet | `layer4` + `fc` | `1e-4` / `1e-3` | **95.56%** | **67.1 detik** | **Epoch ke-4** |
| **Scratch (Dari Nol)** | Acak (*random init*) | Seluruh lapisan (11.2M params) | `1e-3` | **80.00%** | **116.1 detik** | Tidak tercapai |

### 📈 Grafik Perbandingan Akurasi & Loss per Epoch
![Grafik Perbandingan Training ResNet-18](./results/training_comparison.png)

### 💡 Analisis Temuan Eksperimen:
1. **Keunggulan Partial Fine-Tuning (95.56%):**  
   Dengan membuka blok konvolusi terakhir (`layer4`) menggunakan *learning rate* konservatif ($10^{-4}$) dan kepala linear baru ($10^{-3}$), model mampu mengadaptasikan fitur representasi tingkat tinggi (seperti tekstur khas remasan kertas HVS, pantulan specular kaleng soda, dan transparansi plastik PET di lantai lab) tanpa merusak representasi primitif pada `layer1-3`. Target akurasi $\ge 90\%$ tercapai sangat cepat pada **Epoch ke-4**.
2. **Keterbatasan Feature Extraction (86.67%):**  
   Meskipun waktu pelatihannya paling singkat (57.3 detik) dan parameter latihnya hanya $0.01\%$ (1.539 parameter), membekukan seluruh convolutional base membatasi model untuk membedakan fitur domain spesifik lantai lab yang tidak ada secara persis di ImageNet, sehingga akurasinya mengalami saturasi pada $86.67\%$.
3. **Kegagalan Pelatihan dari Nol / Scratch (80.00%):**  
   Melatih 11.18 juta parameter dari nol dengan hanya 135 citra pelatihan menghasilkan osilasi loss yang ekstrem pada epoch awal (val loss mencapai $>70$ sebelum turun). Model membutuhkan waktu 2x lebih lama (116.1 detik) dan mengalami *underfitting/overfitting* karena volume data tidak mencukupi untuk mempelajari filter konvolusi dasar dari nol.

---

## ⚡ 4. Pengukuran Latensi Model Onboard Robot (Slide 16 & 25)
Pengujian inferensi dilakukan dengan ukuran masukan $1 \times 3 \times 224 \times 224$ (simulasi 1 frame real-time robot) sebanyak 100 iterasi benchmark setelah fase warm-up.

### ⏱️ Tabel Benchmark Latensi Inferensi
| Kandidat Model | Parameter | Ukuran Model | Latensi Rerata (ms) | P95 Latency (ms) | Throughput (FPS) | Status Anggaran ($\le 35\text{ ms}$) |
|---|---|---|---|---|---|---|
| **ResNet-18** *(Model Terpilih)* | 11.18 Juta | 42.64 MB | **20.92 ms** | 23.65 ms | **47.8 FPS** | **LOLOS (Memenuhi Budget)** |
| **MobileNetV3-Small** | 1.52 Juta | 5.80 MB | **7.28 ms** | 11.66 ms | **137.3 FPS** | **LOLOS (Memenuhi Budget)** |

### 📊 Distribusi Anggaran Latensi (Budget 66.7 ms @ 15 FPS)
![Visualisasi Latensi Onboard Robot](./results/latency_breakdown.png)

### 🤖 Analisis Kesesuaian Deployment Robot Lab BRAIL:
- Sesuai dengan anggaran pada Slide 16, total anggaran per frame pada target 15 FPS adalah **66.7 ms**, dengan jatah inferensi model CNN sebesar **$\le 35\text{ ms}$**.
- **ResNet-18** mencatat latensi rata-rata **20.92 ms** (margin penghematan waktu $14.08\text{ ms}$ dari batas maksimum inferensi). Waktu ini memberikan headroom yang sangat aman untuk proses akusisi kamera (5 ms), pra-pemrosesan (5 ms), pasca-pemrosesan (7 ms), dan komunikasi node ROS 2 (5 ms).
- **MobileNetV3-Small** mencatat latensi sangat kilat **7.28 ms** (137.3 FPS). Model ini menjadi kandidat alternatif (*fallback*) apabila robot patroli berpindah ke platform komputasi ultra-rendah daya tanpa akselerator GPU (misal Raspberry Pi 4/5 single-thread).

---

## 🚀 5. Panduan Penggunaan & Reproduksi Kode

### A. Prasyarat & Instalasi Lingkungan
Clone repositori dan pasang pustaka yang diperlukan:
```bash
git clone <URL_REPOSITORY_ANDA>
cd "Transfer Learning and Fine-Tuning of Vision Models"

# Menggunakan uv (direkomendasikan):
uv venv .venv --python 3.11
uv pip install -r requirements.txt

# Atau menggunakan pip standar:
python -m venv .venv
source .venv/bin/activate       # Linux/Mac
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```

### B. Langkah 1: Pengambilan Citra Baru dari Kamera Robot
Jika ingin mengambil foto langsung dari webcam/kamera robot di Lab BRAIL:
```bash
# Format: python capture.py <kelas> <kondisi_cahaya>
python capture.py botol_plastik terang
python capture.py kaleng redup
python capture.py kertas bayangan
```
*Gunakan tombol `[SPACE]` untuk mengambil foto, `[a]` untuk auto-capture setiap 1 detik, dan `[q]` untuk keluar.*

### C. Langkah 2: Pemisahan Dataset Anti-Leakage
```bash
python split.py --strategy session --val_ratio 0.25
```

### D. Langkah 3: Menjalankan Pelatihan & Fine-Tuning
Untuk melatih seluruh 3 mode sekaligus dan menghasilkan grafik komparasi:
```bash
python train.py --mode all --epochs 10 --batch_size 16
```
Atau melatih mode tertentu:
```bash
python train.py --mode partial --epochs 10
```

### E. Langkah 4: Menjalankan Pengukuran Latensi Onboard
```bash
python latency.py --runs 100
```

---

## 🏆 6. Kesimpulan & Roadmap Tahap Selanjutnya
1. **Kesimpulan P2:**  
   Metode **Partial Fine-Tuning ResNet-18** terbukti menjadi konfigurasi paling optimal untuk robot patroli trash sorting Lab BRAIL, memberikan akurasi validasi tertinggi (**95.56%**) dengan waktu konvergensi tercepat (mencapai target $\ge 90\%$ di epoch 4) dan latensi inferensi yang sangat aman (**20.92 ms**, lolos batas anggaran 35 ms).
2. **Kesiapan Tahap CDIO Berikutnya (Pertemuan 4):**  
   Model klasifikasi ini menjadi fondasi *backbone feature extractor* sebelum sistem diintegrasikan ke algoritma deteksi objek berbasis bounding box (**YOLOv8 / COCO format**) pada pertemuan mendatang guna mendeteksi koordinat spatial sampah secara simultan di lantai laboratorium.

---
*Dikembangkan untuk Tugas Pertemuan 3 - RET503 Computer Vision and Deep Learning, Politeknik Negeri Batam.*
