# DOKUMEN DESAIN AWAL PIPELINE PERSEPSI (CDIO STAGE #2 DESIGN)
**Mata Kuliah:** RET503 Computer Vision and Deep Learning (Pertemuan 3)  
**Program Studi:** Sarjana Terapan Teknologi Rekayasa Robotika - Politeknik Negeri Batam  
**Nama Projek PBL:** Robot Patroli Trash Sorting Otonom Lab BRAIL  
**Fokus Sistem:** Sub-sistem Klasifikasi & Persepsi Visual Berbasis Deep Learning  

---

## 1. Misi Projek (Project Mission)
Sistem persepsi visual ini dirancang sebagai mata cerdas bagi robot mobile patroli di laboratorium **BRAIL (Batamtel Robotics and Artificial Intelligence Laboratory)** untuk mendeteksi dan mengidentifikasi sampah anorganik yang tercecer di lantai. Subsistem visi bertugas mengklasifikasikan jenis sampah ke dalam tiga kategori utama (*botol plastik*, *kaleng*, dan *kertas*) secara *real-time*, sehingga robot patroli dapat menentukan tindakan penanganan, pemilahan, dan pengangkutan yang sesuai ke kompartemen tempat sampah masing-masing.

---

## 2. Kelas Objek (Object Classes)
Objek target klasifikasi sampah disesuaikan dengan limbah harian yang paling sering dijumpai di lingkungan laboratorium robotika:

| No | Kelas Target | Karakteristik Visual Utama | Variasi Objek di Lab BRAIL |
|---|---|---|---|
| 1 | `botol_plastik` | Silinder transparan/semi-transparan, memiliki ulir tutup, label warna-warni, potensi refleksi cahaya lantai | Botol air mineral 600ml/330ml, botol teh, kondisi utuh maupun pipih/penyok |
| 2 | `kaleng` | Tabung logam opak, refleksi specular tinggi, logo/tipografi mencolok, cincin pembuka (*pull tab*) | Kaleng minuman soda, kopi, kaleng biskuit/pelumas kecil, kondisi mulus/penyok |
| 3 | `kertas` | Lembaran pipih/kusut non-reflektif, kontras putih/cokelat terhadap lantai, tepi bersudut tajam | Kertas HVS bekas print code/tugas, kardus komponen robot, struk belanja, remasan kertas |

---

## 3. Kamera dan Dudukan (Camera & Mount Setup)
- **Tipe Sensor Kamera:** RGB Monocular Wide-Angle Camera (Logitech C920 Pro HD / Intel RealSense D435 RGB Module).
- **Resolusi Masukan:** $640 \times 480$ piksel @ 30 FPS (di-resize dan center crop ke $224 \times 224$ piksel untuk input backbone CNN).
- **Tinggi Dudukan (Height):** 35 – 45 cm dari permukaan lantai laboratorium.
- **Sudut Kemiringan (Pitch Angle):** $30^\circ - 40^\circ$ miring ke bawah (*downward-tilted*), mengarah ke area lantai kerja di depan lintasan robot.
- **Jarak Kerja Efektif (Working Distance):** $0.3\text{ m} - 1.5\text{ m}$ di depan robot. Objek pada jarak $< 0.3\text{ m}$ berada di *blind spot* tepat di bawah roda, sedangkan $> 1.5\text{ m}$ resolusi objek terlalu kecil untuk fitur tekstur detail.

---

## 4. Unit Komputasi Onboard (Onboard Compute Unit)
- **Perangkat Keras:** Single Board Computer Edge AI **NVIDIA Jetson Orin Nano Developer Kit (8GB)** atau **Raspberry Pi 5 (8GB RAM)** sebagai fallback.
- **Mode Daya Operasional:** 15W Power Mode (NVIDIA Jetson 6-core ARM Cortex-A78AE, Ampere GPU 1024 CUDA cores).
- **Alokasi Memori:** Unified LPDDR5 Memory dibagi antara sistem navigasi ROS 2 (3 GB) dan inferensi Deep Learning (1.5 GB).
- **Akselerator:** TensorRT / ONNX Runtime dengan presisi FP16 untuk *deployment* akhir (Minggu 10–11).

---

## 5. Target Kinerja (Performance Targets & Budget)
Sesuai dengan anggaran latensi robot patroli pada kecepatan jelajah $0.2 - 0.4\text{ m/s}$:
- **Throughput Pipeline:** $\ge 15\text{ FPS}$ (anggaran total per frame $\le 66.7\text{ ms}$).
- **Distribusi Anggaran Latensi (*Latency Budget*):**
  - Akuisisi citra & Undistort kamera: $\le 5\text{ ms}$
  - Preprocessing (Resize $224 \times 224$, toTensor, Normalisasi): $\le 5\text{ ms}$
  - **Inferensi Model CNN Backbone:** $\le 35\text{ ms}$
  - Postprocessing & Thresholding Logit: $\le 7\text{ ms}$
  - Komunikasi ROS 2 Node (Pub/Sub Message): $\le 5\text{ ms}$
  - Margin Pengaman Sistem (*Safety Margin*): $\le 10\text{ ms}$
- **Target Akurasi Klasifikasi:** Top-1 Validation Accuracy $\ge 90\%$.
- **Target False Positive Rate:** $< 5\%$ untuk menghindari aksi penghentian robot palsu (*false stop*).

---

## 6. Kandidat Model dan Alasan Pemilihan
1. **ResNet-18 (Kandidat Utama Pertemuan 3):**
   - *Parameter:* $\approx 11.7$ Juta parameter | FLOPs: $\approx 1.8$ GFLOPs.
   - *Alasan:* Arsitektur residual network memiliki representasi hierarkis yang sangat stabil dan bebas *vanishing gradient*. Komputasinya sangat terjangkau untuk edge GPU, serta memiliki pretrained weights ImageNet-1K yang sangat kaya akan representasi tekstur material (logam kaleng, kertas, plastik bening).
2. **MobileNetV3-Small (Kandidat Komparasi Edge Ringan):**
   - *Parameter:* $\approx 2.5$ Juta parameter | FLOPs: $\approx 0.06$ GFLOPs.
   - *Alasan:* Sangat optimal apabila robot harus berjalan pada mode hemat daya ekstrem atau CPU-only (Raspberry Pi).

---

## 7. Strategi Transfer Learning
Dipilih **Partial Fine-Tuning (Layer 4 + Fully Connected Head)** sebagai strategi utama:
- **Rasionalisasi Teknis:**
  - Lapisan awal (`conv1` s.d. `layer2`) mempelajari fitur primitif umum (*edges, corners, color blobs*) yang identik antara ImageNet dan citra lab.
  - Lapisan `layer3` dan `layer4` merepresentasikan fitur semantik tingkat tinggi (*texture of crushed can, transparency of plastic, crumpled paper boundary*).
  - Dengan dataset skala puluhan/ratusan citra per kelas, membekukan lapisan awal (`requires_grad = False`) mencegah degradasi bobot umum (*catastrophic forgetting*), sementara membuka `layer4` dengan *discriminative learning rate* ($10^{-4}$) dan melatih kepala klasifikasi baru `fc` ($10^{-3}$) memberikan adaptasi optimal ke domain spesifik lantai Lab BRAIL.

---

## 8. Rencana Pengumpulan Data (Data Collection Plan)
Target minimal minggu ini adalah **$\ge 50$ citra per kelas** (Total $\ge 150$ citra mentah di `dataset_raw/`). Pengambilan data dilakukan di lingkungan operasi nyata lantai Lab BRAIL dengan variasi skenario komprehensif:

1. **Jarak Pengambilan:** Dekat ($0.3 - 0.5\text{ m}$), Sedang ($0.5 - 1.0\text{ m}$), Jauh ($1.0 - 1.5\text{ m}$).
2. **Posisi dalam Citra:** Center (tengah frame), Off-center (tepi kiri/kanan bidang pandang kamera).
3. **Orientasi & Bentuk:** Tegak sempurna, tertidur/miring, pipih, gepeng/penyok, robek/kusut.
4. **Kondisi Pencahayaan Lab BRAIL:** 
   - `terang`: Lampu LED laboratorium menyala penuh ($\approx 500\text{ lux}$).
   - `redup`: Area lorong/sudut rak laboratorium atau saat lampu utama dimatikan sebagian ($\approx 150\text{ lux}$).
   - `bayangan`: Bayangan langsung dari bodi robot patroli atau meja kerja.
   - `jendela`: Sinar matahari alami dari kaca jendela samping Lab BRAIL.
5. **Latar Belakang (*Background*):** Lantai ubin putih lab, karpet uji coba robot, kabel menjalar, kaki meja kerja aluminium.
6. **Kondisi Ekstrem / Sulit:** Oklusi parsial (tertutup 30% oleh kaki meja/sampah lain), tumpukan 2 jenis sampah, *motion blur* ringan akibat pergerakan robot.
7. **Pencatatan Metadata:** Seluruh citra diindeks secara otomatis pada file `metadata.csv` (atribut: `nama_file`, `kelas`, `tanggal`, `kondisi_cahaya`, `jarak`, `orientasi`, `sesi`).

---

## 9. Analisis Risiko dan Mitigasi
| No | Potensi Risiko Kegagalan | Dampak pada Robot | Strategi Mitigasi Terencana |
|---|---|---|---|
| 1 | **Refleksi Silau & Variasi Cahaya** (Pantulan specular pada kaleng aluminium dan botol plastik di bawah lampu LED lab) | Salah klasifikasi kaleng menjadi botol plastik transparan | Penerapan augmentasi data intensif: `ColorJitter` (brightness, contrast), penambahan variasi sudut pengambilan data, serta penggunaan polarizing filter pada lensa fisik jika diperlukan. |
| 2 | **Data Leakage (Kebocoran Data)** (Citra berurutan dari video/posisi identik masuk ke set train dan val sekaligus) | Akurasi evaluasi tampak tinggi ($\sim 99\%$), tetapi performa anjlok drastis saat robot patroli nyata (*overfitting* semu) | Pemisahan dataset train/val menggunakan pendekatan **Session-Based Split** (`split.py`), di mana satu sesi pengambilan posisi/waktu hanya dialokasikan secara utuh ke salah satu subset. |
| 3 | **Motion Blur saat Robot Bergerak** (Kamera goyang akibat getaran roda dan motor saat patroli) | Citra kabur, tepi objek hilang, inferensi salah | Pengaturan exposure time kamera minimum, penambahan augmentasi blur saat pelatihan, dan pengaturan algoritma navigasi untuk inferensi saat robot melambat di titik observasi. |
| 4 | **Bottleneck Latensi Onboard Edge** (Inferensi melampaui 35 ms menyebabkan frame drop dan respons lambat) | Robot menabrak sampah sebelum sempat menyortir | Evaluasi arsitektur alternatif *MobileNetV3-Small*, kuantisasi INT8 / FP16 menggunakan TensorRT di tahap deployment akhir. |
