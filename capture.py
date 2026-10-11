"""
Script Pengambilan Data (Capture) untuk Robot Trash Sorting Lab BRAIL
Mata Kuliah: RET503 Computer Vision and Deep Learning (Pertemuan 3)
Politeknik Negeri Batam

Penggunaan:
    python capture.py <kelas> <kondisi_cahaya> [--camera_id 0] [--session sesi_1]

Contoh:
    python capture.py botol_plastik terang
    python capture.py kaleng redup
    python capture.py kertas bayangan

Kontrol Keyboard:
    [SPACE] : Ambil & simpan citra saat ini + rekam ke metadata.csv
    [a]     : Toggle mode auto-capture setiap 1 detik (misal saat robot berpatroli perlahan)
    [q/ESC] : Selesai dan keluar
"""

import os
import sys
import time
import argparse
from datetime import datetime
import csv
import cv2


VALID_CLASSES = ["botol_plastik", "kaleng", "kertas"]
VALID_CONDITIONS = ["terang", "redup", "bayangan", "jendela"]


def init_metadata_csv(metadata_path):
    """Inisialisasi file metadata.csv jika belum tersedia."""
    if not os.path.exists(metadata_path):
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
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
        print(f"[INFO] File metadata baru diinisialisasi di {metadata_path}")


def get_next_index(target_dir, kelas, tanggal_str, kondisi):
    """Menghitung nomor urut file berikutnya agar tidak terjadi tumpang tindih."""
    if not os.path.exists(target_dir):
        return 1
    existing = [f for f in os.listdir(target_dir) if f.endswith(".png") or f.endswith(".jpg")]
    prefix = f"{kelas}_{tanggal_str}_lab_{kondisi}_"
    indices = []
    for f in existing:
        if f.startswith(prefix):
            try:
                num_part = os.path.splitext(f)[0].split("_")[-1]
                indices.append(int(num_part))
            except ValueError:
                pass
    if indices:
        return max(indices) + 1
    return len(existing) + 1


def main():
    parser = argparse.ArgumentParser(description="Capture dataset citra sampah Lab BRAIL.")
    parser.add_argument("kelas", choices=VALID_CLASSES, help=f"Kelas objek: {VALID_CLASSES}")
    parser.add_argument("kondisi_cahaya", choices=VALID_CONDITIONS, help=f"Kondisi pencahayaan: {VALID_CONDITIONS}")
    parser.add_argument("--camera_id", type=int, default=0, help="ID perangkat kamera (default: 0)")
    parser.add_argument("--session", type=str, default="sesi_1", help="ID sesi pengambilan data (cegah data leakage)")
    parser.add_argument("--jarak", type=str, default="sedang", choices=["dekat", "sedang", "jauh"])
    parser.add_argument("--orientasi", type=str, default="acak", choices=["tegak", "miring", "terbalik", "acak"])
    parser.add_argument("--latar", type=str, default="lantai_lab", help="Deskripsi latar (lantai_lab, meja, kabel)")
    parser.add_argument("--kondisi_khusus", type=str, default="normal", help="Contoh: occlusion, penyok, tumpuk, normal")
    parser.add_argument("--output_root", type=str, default="dataset_raw", help="Folder root penyimpanan dataset")

    args = parser.parse_args()

    class_dir = os.path.join(args.output_root, args.kelas)
    os.makedirs(class_dir, exist_ok=True)
    metadata_csv = os.path.join(args.output_root, "metadata.csv")
    init_metadata_csv(metadata_csv)

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Tidak dapat membuka kamera dengan ID {args.camera_id}!")
        print("[TIPS] Pastikan kabel kamera USB terhubung atau periksa izin akses kamera di sistem.")
        sys.exit(1)

    # Set resolusi 640x480
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 60)
    print(f"  PENGAMBILAN DATA CITRA SAMPAH - LAB BRAIL")
    print(f"  Kelas           : {args.kelas}")
    print(f"  Kondisi Cahaya  : {args.kondisi_cahaya}")
    print(f"  Sesi            : {args.session}")
    print(f"  Direktori Target: {class_dir}")
    print("  Tombol: [SPACE] Simpan | [a] Auto-Capture | [q] Keluar")
    print("=" * 60)

    saved_count = 0
    auto_mode = False
    last_auto_time = 0.0

    today_str = datetime.now().strftime("%Y%m%d")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Gagal membaca frame dari kamera.")
            break

        current_idx = get_next_index(class_dir, args.kelas, today_str, args.kondisi_cahaya)

        # Overlay status di layar
        display_frame = frame.copy()
        status_text = f"Kelas: {args.kelas} | Cahaya: {args.kondisi_cahaya} | Sesi: {args.session}"
        count_text = f"Tersimpan sesi ini: {saved_count} | Next: #{current_idx:03d}"
        mode_text = "[AUTO CAPTURE AKTIF]" if auto_mode else "[MANUAL - TEKAN SPACE]"

        cv2.putText(display_frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_frame, count_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(display_frame, mode_text, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255) if auto_mode else (200, 200, 200), 2)

        # Gambar crosshair tengah untuk panduan framing robot
        h, w, _ = display_frame.shape
        cv2.line(display_frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 255), 1)
        cv2.line(display_frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 255), 1)

        cv2.imshow("Robot Patroli Data Capture - Lab BRAIL", display_frame)
        key = cv2.waitKey(1) & 0xFF

        trigger_save = False
        if key == ord(' '):
            trigger_save = True
        elif key == ord('a'):
            auto_mode = not auto_mode
            print(f"[INFO] Auto-capture mode: {'ON' if auto_mode else 'OFF'}")
        elif key == ord('q') or key == 27:
            print("[INFO] Sesi capture diakhiri oleh pengguna.")
            break

        # Logika auto-capture setiap 1 detik
        if auto_mode and (time.time() - last_auto_time >= 1.0):
            trigger_save = True
            last_auto_time = time.time()

        if trigger_save:
            filename = f"{args.kelas}_{today_str}_lab_{args.kondisi_cahaya}_{current_idx:03d}.png"
            file_path = os.path.join(class_dir, filename)

            # Simpan citra asli tanpa overlay teks
            cv2.imwrite(file_path, frame)

            # Rekam ke metadata.csv
            with open(metadata_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    filename,
                    args.kelas,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    args.kondisi_cahaya,
                    args.jarak,
                    args.orientasi,
                    args.latar,
                    args.kondisi_khusus,
                    args.session
                ])

            saved_count += 1
            print(f"[OK] Berhasil menyimpan ({saved_count}): {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[SELESAI] Total {saved_count} citra tersimpan untuk kelas '{args.kelas}'.")


if __name__ == "__main__":
    main()
