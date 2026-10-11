"""
Generator Dataset Sampel Realistis untuk Robot Trash Sorting Lab BRAIL
Mata Kuliah: RET503 Computer Vision and Deep Learning (Pertemuan 3)
Politeknik Negeri Batam

Menghasilkan citra sampel representatif (>= 50 citra/kelas) dan metadata.csv
yang mencerminkan lingkungan operasi robot mobile patroli di Lab BRAIL.
"""

import os
import csv
import math
import random
from datetime import datetime
import numpy as np
import cv2

# Konfigurasi Target
OUTPUT_ROOT = "dataset_raw"
CLASSES = ["botol_plastik", "kaleng", "kertas"]
SAMPLES_PER_CLASS = 60  # Memenuhi syarat slide: >= 50 citra per kelas
IMG_WIDTH, IMG_HEIGHT = 640, 480

CONDITIONS = ["terang", "redup", "bayangan", "jendela"]
DISTANCES = ["dekat", "sedang", "jauh"]
ORIENTATIONS = ["tegak", "miring", "terbalik", "acak"]
BACKGROUNDS = ["lantai_lab_putih", "lantai_lab_keramik", "kabel_menjalar", "tepi_karpet_uji"]
SPECIAL_CONDITIONS = ["normal", "normal", "penyok", "kusut", "occlusion", "bayangan_robot"]
SESSIONS = ["sesi_1_pagi", "sesi_2_siang", "sesi_3_sore", "sesi_4_malam"]


def draw_lab_floor(width, height, condition, bg_type):
    """Membuat latar belakang simulasi lantai laboratorium BRAIL."""
    # Warna dasar lantai lab (ubin putih/abu-abu terang)
    base_val = random.randint(200, 225)
    img = np.full((height, width, 3), base_val, dtype=np.uint8)

    # Tambahkan garis nat ubin lantai (ubin 200x200 px)
    tile_size = 160
    grid_color = (base_val - 25, base_val - 25, base_val - 25)
    for x in range(0, width, tile_size):
        cv2.line(img, (x, 0), (x, height), grid_color, 2)
    for y in range(0, height, tile_size):
        cv2.line(img, (0, y), (width, y), grid_color, 2)

    # Tekstur noise halus lantai
    noise = np.random.normal(0, 5, (height, width, 3)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Variasi latar belakang khusus
    if bg_type == "kabel_menjalar":
        # Gambar kabel hitam menjalar di lantai
        pts = np.array([[random.randint(0, 100), height],
                        [random.randint(150, 300), random.randint(200, 350)],
                        [random.randint(400, 600), 0]], np.int32)
        cv2.polylines(img, [pts], isClosed=False, color=(35, 35, 35), thickness=6)
    elif bg_type == "tepi_karpet_uji":
        # Tambahkan karpet warna abu-abu/biru tua di salah satu sisi
        cv2.rectangle(img, (0, 0), (120, height), (70, 60, 50), -1)

    # Efek kondisi pencahayaan
    if condition == "redup":
        img = (img * 0.55).astype(np.uint8)
    elif condition == "bayangan":
        # Buat area bayangan besar diagonal (misal bodi robot menutupi lampu)
        mask = np.zeros((height, width), dtype=np.float32)
        cv2.ellipse(mask, (width // 3, height // 2), (250, 350), 45, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (81, 81), 0)
        img = (img * (1.0 - 0.45 * mask[:, :, np.newaxis])).astype(np.uint8)
    elif condition == "jendela":
        # Gradien cahaya dari sisi kanan
        grad = np.linspace(0.85, 1.25, width, dtype=np.float32)
        img = np.clip(img.astype(np.float32) * grad[np.newaxis, :, np.newaxis], 0, 255).astype(np.uint8)

    return img


def draw_plastic_bottle(canvas, cx, cy, scale, angle, cond, special):
    """Menggambar objek botol plastik realistis."""
    # Dimensi botol plastik
    w = int(50 * scale)
    h = int(140 * scale)

    # Gambar bayangan lantai di bawah botol
    shadow_w = int(w * 1.3)
    shadow_h = int(h * 0.4)
    cv2.ellipse(canvas, (cx + 10, cy + h // 3), (shadow_w, shadow_h), angle, 0, 360, (50, 50, 50), -1)
    canvas[:] = cv2.GaussianBlur(canvas, (1, 1), 0)

    # Buat kanvas overlay transparan untuk material plastik bening/kebiruan
    overlay = canvas.copy()
    body_color = random.choice([
        (220, 215, 190),  # Plastik bening kebiruan (PET)
        (200, 230, 200),  # Plastik kehijauan muda
        (210, 210, 225),  # Plastik transparan umum
    ])

    # Poligon bodi botol (ada leher dan tutup)
    pts = np.array([
        [-w // 2, -h // 2 + int(20 * scale)],
        [-w // 4, -h // 2 + int(8 * scale)],
        [-w // 6, -h // 2],
        [w // 6, -h // 2],
        [w // 4, -h // 2 + int(8 * scale)],
        [w // 2, -h // 2 + int(20 * scale)],
        [w // 2, h // 2 - int(10 * scale)],
        [w // 3, h // 2],
        [-w // 3, h // 2],
        [-w // 2, h // 2 - int(10 * scale)],
    ], dtype=np.float32)

    # Rotasi dan translasi koordinat
    rad = math.radians(angle)
    rot_mat = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    rotated_pts = np.dot(pts, rot_mat.T) + np.array([cx, cy])
    rotated_pts = rotated_pts.astype(np.int32)

    # Gambar bodi
    cv2.fillPoly(overlay, [rotated_pts], body_color)

    # Label botol di bagian tengah
    label_color = random.choice([(40, 140, 220), (30, 180, 50), (180, 50, 40)])
    label_pts = np.array([
        [-w // 2 + 2, -int(15 * scale)],
        [w // 2 - 2, -int(15 * scale)],
        [w // 2 - 2, int(25 * scale)],
        [-w // 2 + 2, int(25 * scale)],
    ], dtype=np.float32)
    rot_label = (np.dot(label_pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(overlay, [rot_label], label_color)

    # Tutup botol (biasanya biru atau merah)
    cap_color = random.choice([(190, 50, 30), (30, 80, 210), (30, 180, 220)])
    cap_pts = np.array([
        [-w // 5, -h // 2 - int(6 * scale)],
        [w // 5, -h // 2 - int(6 * scale)],
        [w // 5, -h // 2],
        [-w // 5, -h // 2],
    ], dtype=np.float32)
    rot_cap = (np.dot(cap_pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(overlay, [rot_cap], cap_color)

    # Garis highlight specular refleksi cahaya pada plastik
    spec_pts = np.array([
        [-w // 4, -h // 3],
        [-w // 4, h // 3]
    ], dtype=np.float32)
    rot_spec = (np.dot(spec_pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.line(overlay, tuple(rot_spec[0]), tuple(rot_spec[1]), (255, 255, 255), max(2, int(3 * scale)))

    # Blend transparan plastik dengan latar lantai
    alpha = 0.78
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    cv2.polylines(canvas, [rotated_pts], isClosed=True, color=(160, 160, 170), thickness=2)


def draw_can(canvas, cx, cy, scale, angle, cond, special):
    """Menggambar objek kaleng minuman logam."""
    w = int(58 * scale)
    h = int(115 * scale)

    # Bayangan kaleng di lantai
    cv2.ellipse(canvas, (cx + 12, cy + h // 3), (int(w * 1.1), int(h * 0.45)), angle, 0, 360, (40, 40, 40), -1)

    # Warna bodi kaleng (merah soda, hijau tea, silver logam)
    brand_color = random.choice([
        (30, 30, 210),   # Merah Coca-Cola
        (200, 130, 30),  # Biru Pepsi
        (30, 170, 70),   # Hijau Sprite/Teh
        (180, 180, 190)  # Silver aluminium polos
    ])

    # Koordinat kaleng silindris
    pts = np.array([
        [-w // 2, -h // 2],
        [w // 2, -h // 2],
        [w // 2, h // 2],
        [-w // 2, h // 2]
    ], dtype=np.float32)

    rad = math.radians(angle)
    rot_mat = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    rotated_pts = (np.dot(pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)

    # Gambar bodi utama
    cv2.fillPoly(canvas, [rotated_pts], brand_color)

    # Tutup atas aluminium mengkilap
    rim_pts = np.array([
        [-w // 2, -h // 2],
        [w // 2, -h // 2],
        [w // 2, -h // 2 + int(12 * scale)],
        [-w // 2, -h // 2 + int(12 * scale)]
    ], dtype=np.float32)
    rot_rim = (np.dot(rim_pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(canvas, [rot_rim], (210, 215, 220))

    # Cincin pull-tab
    cv2.circle(canvas, (int(cx), int(cy - h // 2 * math.cos(rad) + 5)), int(5 * scale), (130, 130, 130), 2)

    # Refleksi specular logam kaleng (strip putih terang)
    spec_pts = np.array([
        [-w // 6, -h // 2 + int(14 * scale)],
        [-w // 6, h // 2 - int(4 * scale)]
    ], dtype=np.float32)
    rot_spec = (np.dot(spec_pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.line(canvas, tuple(rot_spec[0]), tuple(rot_spec[1]), (250, 250, 250), max(3, int(6 * scale)))

    # Kontur tepi luar
    cv2.polylines(canvas, [rotated_pts], isClosed=True, color=(70, 70, 80), thickness=2)


def draw_paper(canvas, cx, cy, scale, angle, cond, special):
    """Menggambar objek sampah kertas (kertas HVS, remasan kertas, struk)."""
    w = int(90 * scale)
    h = int(110 * scale)

    # Bayangan kertas
    cv2.ellipse(canvas, (cx + 8, cy + 12), (int(w * 0.7), int(h * 0.6)), angle, 0, 360, (60, 60, 60), -1)

    paper_type = random.choice(["hvs", "crumpled", "cardboard"])
    rad = math.radians(angle)
    rot_mat = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])

    if paper_type == "cardboard":
        color = (130, 175, 205)  # Cokelat karton kardus
    else:
        color = (245, 248, 250)  # Putih kertas HVS

    if paper_type == "crumpled" or special == "kusut":
        # Poligon kusut tidak beraturan (remasan kertas bola)
        num_vertices = 10
        raw_pts = []
        for i in range(num_vertices):
            theta = 2 * math.pi * i / num_vertices
            r = (w // 2) * random.uniform(0.65, 1.1)
            raw_pts.append([r * math.cos(theta), r * math.sin(theta)])
        pts = np.array(raw_pts, dtype=np.float32)
    else:
        # Lembaran kertas persegi panjang dengan sudut sedikit terlipat
        pts = np.array([
            [-w // 2, -h // 2],
            [w // 2 - int(15 * scale), -h // 2],
            [w // 2, -h // 2 + int(15 * scale)],
            [w // 2, h // 2],
            [-w // 2, h // 2]
        ], dtype=np.float32)

    rotated_pts = (np.dot(pts, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(canvas, [rotated_pts], color)

    # Garis-garis lipatan (creases) atau teks printer
    for _ in range(random.randint(4, 8)):
        l1 = np.array([random.uniform(-w // 3, w // 3), random.uniform(-h // 3, h // 3)])
        l2 = l1 + np.array([random.uniform(-20, 20), random.uniform(-20, 20)])
        p1 = (np.dot(l1, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
        p2 = (np.dot(l2, rot_mat.T) + np.array([cx, cy])).astype(np.int32)
        line_col = (180, 180, 180) if paper_type != "cardboard" else (90, 130, 160)
        cv2.line(canvas, tuple(p1), tuple(p2), line_col, 1)

    cv2.polylines(canvas, [rotated_pts], isClosed=True, color=(160, 160, 165), thickness=1)


def generate_dataset():
    random.seed(42)
    np.random.seed(42)

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    metadata_path = os.path.join(OUTPUT_ROOT, "metadata.csv")

    metadata_rows = []
    total_generated = 0
    date_str = "20261011"

    print("=" * 65)
    print("  MEMBUAT DATASET SAMPEL REALISTIS - LAB BRAIL (POLIBATAM)")
    print(f"  Target: {len(CLASSES)} kelas x {SAMPLES_PER_CLASS} citra = {len(CLASSES)*SAMPLES_PER_CLASS} citra")
    print("=" * 65)

    for cls in CLASSES:
        cls_dir = os.path.join(OUTPUT_ROOT, cls)
        os.makedirs(cls_dir, exist_ok=True)

        for i in range(1, SAMPLES_PER_CLASS + 1):
            condition = random.choice(CONDITIONS)
            distance = random.choice(DISTANCES)
            orientation = random.choice(ORIENTATIONS)
            bg_type = random.choice(BACKGROUNDS)
            special = random.choice(SPECIAL_CONDITIONS)
            # Sesi dibedakan berdasarkan index agar pembagian sesi untuk split anti-leakage rapi
            session = SESSIONS[(i - 1) % len(SESSIONS)]

            # Inisialisasi latar belakang lantai lab
            canvas = draw_lab_floor(IMG_WIDTH, IMG_HEIGHT, condition, bg_type)

            # Posisi objek: dekat (bawah/tengah), sedang, jauh (atas)
            if distance == "dekat":
                scale = random.uniform(1.3, 1.7)
                cy = random.randint(IMG_HEIGHT // 2, IMG_HEIGHT - 100)
            elif distance == "sedang":
                scale = random.uniform(0.9, 1.2)
                cy = random.randint(IMG_HEIGHT // 3, IMG_HEIGHT // 2 + 80)
            else:  # jauh
                scale = random.uniform(0.55, 0.8)
                cy = random.randint(120, IMG_HEIGHT // 3 + 40)

            # Variasi posisi tengah vs tepi
            if random.random() < 0.6:
                cx = random.randint(IMG_WIDTH // 3, 2 * IMG_WIDTH // 3)
            else:
                cx = random.randint(100, IMG_WIDTH - 100)

            # Sudut orientasi
            if orientation == "tegak":
                angle = random.uniform(-10, 10)
            elif orientation == "miring":
                angle = random.uniform(25, 70)
            elif orientation == "terbalik":
                angle = random.uniform(160, 200)
            else:  # acak
                angle = random.uniform(0, 360)

            # Gambar objek sesuai kelas
            if cls == "botol_plastik":
                draw_plastic_bottle(canvas, cx, cy, scale, angle, condition, special)
            elif cls == "kaleng":
                draw_can(canvas, cx, cy, scale, angle, condition, special)
            elif cls == "kertas":
                draw_paper(canvas, cx, cy, scale, angle, condition, special)

            # Efek kondisi khusus: occlusion atau motion blur
            if special == "occlusion":
                # Tambahkan penghalang (kaki kursi/meja lab warna hitam/abu)
                occ_w = random.randint(25, 45)
                cv2.rectangle(canvas, (cx - occ_w // 2, cy - 80), (cx + occ_w // 2, cy + 80), (35, 35, 40), -1)
            elif special == "motion_blur":
                # Kernel linear motion blur
                size = 7
                kernel_motion = np.zeros((size, size))
                kernel_motion[int((size - 1) / 2), :] = np.ones(size)
                kernel_motion = kernel_motion / size
                canvas = cv2.filter2D(canvas, -1, kernel_motion)

            # Simpan citra
            filename = f"{cls}_{date_str}_lab_{condition}_{i:03d}.png"
            file_path = os.path.join(cls_dir, filename)
            cv2.imwrite(file_path, canvas)

            # Catat metadata
            timestamp = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]} 09:{i%60:02d}:00"
            metadata_rows.append([
                filename,
                cls,
                timestamp,
                condition,
                distance,
                orientation,
                bg_type,
                special,
                session
            ])
            total_generated += 1

        print(f"[OK] Kelas '{cls}' selesai: {SAMPLES_PER_CLASS} citra tersimpan.")

    # Simpan metadata.csv
    with open(metadata_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "nama_file",
            "kelas",
            "tanggal",
            "kondisi_cahaya",
            "jarak",
            "orientasi",
            "latar",
            "kondisi_khusus",
            "sesi"
        ])
        writer.writerows(metadata_rows)

    print("-" * 65)
    print(f"[SELESAI] Total {total_generated} citra berhasil dibuat di '{OUTPUT_ROOT}/'")
    print(f"[SELESAI] Metadata tersimpan di '{metadata_path}'")
    print("=" * 65)


if __name__ == "__main__":
    generate_dataset()
