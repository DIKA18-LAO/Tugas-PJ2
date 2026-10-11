"""
Script Pemisahan Dataset (Train / Val Split) Anti-Data Leakage
Mata Kuliah: RET503 Computer Vision and Deep Learning (Pertemuan 3)
Politeknik Negeri Batam

Fitur Utama:
- Mendukung pemisahan berbasis sesi (--strategy session) sesuai panduan Slide 24
  untuk mencegah citra berurutan dari sesi/kondisi identik bocor ke set validasi.
- Menyusun folder berstandar torchvision ImageFolder:
  dataset_split/train/<kelas>/
  dataset_split/val/<kelas>/
"""

import os
import shutil
import argparse
import pandas as pd


def split_dataset(raw_dir="dataset_raw",
                  output_dir="dataset_split",
                  strategy="session",
                  val_ratio=0.2,
                  seed=42):
    metadata_path = os.path.join(raw_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"File metadata tidak ditemukan di {metadata_path}!")

    df = pd.read_csv(metadata_path)
    print("=" * 65)
    print("  PEMBAGIAN DATASET TRAIN / VALIDATION (SPLIT.PY)")
    print(f"  Total Data Mentah : {len(df)} sampel")
    print(f"  Strategi Split    : {strategy.upper()} (Anti Data Leakage: {'AKTIF' if strategy == 'session' else 'NON-AKTIF'})")
    print("=" * 65)

    # Bersihkan output directory jika sudah ada
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    train_rows = []
    val_rows = []

    if strategy == "session":
        # Strategi Sesi: Alokasikan sesi tertentu eksklusif ke Val (misal sesi_4_malam)
        unique_sessions = sorted(df["sesi"].unique())
        num_val_sessions = max(1, int(round(len(unique_sessions) * val_ratio)))
        val_sessions = unique_sessions[-num_val_sessions:]
        train_sessions = [s for s in unique_sessions if s not in val_sessions]

        print(f"[INFO] Sesi untuk Training  : {train_sessions}")
        print(f"[INFO] Sesi untuk Validation: {val_sessions}")

        train_df = df[df["sesi"].isin(train_sessions)].copy()
        val_df = df[df["sesi"].isin(val_sessions)].copy()

    else:
        # Stratified random split per kelas
        train_list = []
        val_list = []
        for cls_name, group in df.groupby("kelas"):
            shuffled = group.sample(frac=1, random_state=seed)
            n_val = int(len(shuffled) * val_ratio)
            val_part = shuffled.iloc[:n_val]
            train_part = shuffled.iloc[n_val:]
            train_list.append(train_part)
            val_list.append(val_part)
        train_df = pd.concat(train_list)
        val_df = pd.concat(val_list)

    # Buat direktori dan copy file
    for split_name, subset_df in [("train", train_df), ("val", val_df)]:
        for _, row in subset_df.iterrows():
            cls_name = row["kelas"]
            fname = row["nama_file"]
            src_file = os.path.join(raw_dir, cls_name, fname)

            dest_folder = os.path.join(output_dir, split_name, cls_name)
            os.makedirs(dest_folder, exist_ok=True)
            dest_file = os.path.join(dest_folder, fname)

            if os.path.exists(src_file):
                shutil.copy2(src_file, dest_file)
            else:
                print(f"[WARN] File tidak ditemukan: {src_file}")

    # Rekap dan cetak ringkasan
    print("\n[HASIL PEMBAGIAN DATA]")
    summary_data = []
    all_classes = sorted(df["kelas"].unique())

    for cls in all_classes:
        n_train = len(train_df[train_df["kelas"] == cls])
        n_val = len(val_df[val_df["kelas"] == cls])
        total = n_train + n_val
        val_pct = (n_val / total * 100) if total > 0 else 0
        summary_data.append({
            "kelas": cls,
            "train": n_train,
            "val": n_val,
            "total": total,
            "val_percent": f"{val_pct:.1f}%"
        })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    total_train = len(train_df)
    total_val = len(val_df)
    print("-" * 65)
    print(f"Total Keseluruhan -> Train: {total_train} citra | Val: {total_val} citra | Rasio: {total_train}:{total_val}")

    # Simpan ringkasan ke CSV
    summary_df.to_csv(os.path.join(output_dir, "split_summary.csv"), index=False)
    print(f"[INFO] Ringkasan tersimpan di '{os.path.join(output_dir, 'split_summary.csv')}'")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset train dan val anti-data leakage.")
    parser.add_argument("--raw_dir", type=str, default="dataset_raw", help="Folder dataset_raw")
    parser.add_argument("--output_dir", type=str, default="dataset_split", help="Folder tujuan dataset_split")
    parser.add_argument("--strategy", type=str, default="session", choices=["session", "stratified"],
                        help="Strategi pemisahan: 'session' (rekomendasi Slide 24) atau 'stratified'")
    parser.add_argument("--val_ratio", type=float, default=0.25, help="Rasio data validasi (default: 0.25)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    split_dataset(raw_dir=args.raw_dir,
                  output_dir=args.output_dir,
                  strategy=args.strategy,
                  val_ratio=args.val_ratio,
                  seed=args.seed)
