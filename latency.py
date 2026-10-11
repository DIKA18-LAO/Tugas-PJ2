"""
Script Pengukuran Latensi Model Onboard Robot (ResNet-18 vs MobileNetV3-Small)
Mata Kuliah: RET503 Computer Vision and Deep Learning (Pertemuan 3)
Politeknik Negeri Batam

Analisis Anggaran Latensi (Slide 16):
- Target Throughput : >= 15 FPS (Total <= 66.7 ms per frame)
- Alokasi Inferensi : <= 35.0 ms
- Breakdown Sistem  :
  5 ms Akuisisi + Undistort | 5 ms Preprocess | 35 ms Inferensi |
  7 ms Postprocess | 5 ms ROS2 Node | 10 ms Safety Margin
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torchvision.models as models


def measure_model_latency(model_name, model, device, input_size=(1, 3, 224, 224),
                          num_warmup=15, num_runs=100):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(input_size, device=device)

    # 1. Warm-up GPU/CPU
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # 2. Pengukuran Latensi Inferensi
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # Konversi ke milidetik (ms)

    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    std_lat = np.std(latencies)
    min_lat = np.min(latencies)
    max_lat = np.max(latencies)
    p50_lat = np.median(latencies)
    p95_lat = np.percentile(latencies, 95)
    fps = 1000.0 / mean_lat if mean_lat > 0 else 0

    num_params = sum(p.numel() for p in model.parameters()) / 1e6  # Juta parameter
    model_size_mb = (sum(p.numel() * p.element_size() for p in model.parameters())) / (1024 * 1024)

    # Verifikasi terhadap batas anggaran 35 ms (Slide 16)
    meets_budget = "LOLOS (<= 35 ms)" if mean_lat <= 35.0 else "MELEBIHI (> 35 ms)"

    return {
        "model": model_name,
        "device": device.type.upper(),
        "params_million": round(num_params, 2),
        "size_mb": round(model_size_mb, 2),
        "mean_latency_ms": round(mean_lat, 2),
        "std_ms": round(std_lat, 2),
        "p50_ms": round(p50_lat, 2),
        "p95_ms": round(p95_lat, 2),
        "fps": round(fps, 1),
        "status_anggaran_35ms": meets_budget
    }


def plot_latency_breakdown(res_resnet, res_mobilenet, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Subplot 1: Bar Chart Latensi Inferensi ResNet-18 vs MobileNetV3-Small
    model_names = [res_resnet["model"], res_mobilenet["model"]]
    mean_lats = [res_resnet["mean_latency_ms"], res_mobilenet["mean_latency_ms"]]
    colors = ["#1f77b4", "#2ca02c"]

    bars = ax1.bar(model_names, mean_lats, color=colors, width=0.5, edgecolor="black", linewidth=1.2)
    ax1.axhline(y=35.0, color="crimson", linestyle="--", linewidth=2.0, label="Batas Anggaran Inferensi (35 ms)")

    for bar, val in zip(bars, mean_lats):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f} ms\n({1000/val:.1f} FPS)",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax1.set_title("Perbandingan Latensi Inferensi (Batch=1, 224x224)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Latensi Rata-Rata (ms)", fontsize=11)
    ax1.set_ylim([0, max(max(mean_lats) * 1.35, 45.0)])
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=10)

    # Subplot 2: Stacked Breakdown Anggaran Pipeline Persepsi (Total 67 ms / 15 FPS)
    # Breakdown Slide 16: 5ms akuisisi, 5ms preprocess, inf ms, 7ms postprocess, 5ms ROS2, sisa margin
    stages = ["Akuisisi & Undistort", "Preprocessing", "Inferensi Model", "Postprocessing", "ROS 2 Message", "Safety Margin"]
    stage_colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc949"]

    # Contoh breakdown untuk ResNet-18 terpilih
    inf_lat = res_resnet["mean_latency_ms"]
    fixed_overhead = 5.0 + 5.0 + 7.0 + 5.0  # 22 ms
    margin_lat = max(0.0, 66.7 - fixed_overhead - inf_lat)
    values = [5.0, 5.0, inf_lat, 7.0, 5.0, margin_lat]

    y_pos = [0]
    left = 0
    for stage, val, c in zip(stages, values, stage_colors):
        ax2.barh(y_pos, [val], left=[left], color=c, edgecolor="black", linewidth=0.8, label=f"{stage} ({val:.1f} ms)")
        if val > 3.0:
            ax2.text(left + val / 2, 0, f"{val:.1f}ms", ha="center", va="center", color="white" if c in ["#4e79a7", "#e15759"] else "black", fontweight="bold", fontsize=9)
        left += val

    ax2.axvline(x=66.7, color="black", linestyle="--", linewidth=1.5, label="Batas 1 Frame @ 15 FPS (66.7 ms)")
    ax2.set_yticks([])
    ax2.set_xlabel("Waktu (Milidetik / ms)", fontsize=11)
    ax2.set_xlim([0, 75])
    ax2.set_title(f"Distribusi Anggaran Latensi Real-Time Robot ({res_resnet['model']})", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)

    plt.suptitle("Analisis Kinerja & Latensi Onboard Robot Trash Sorting Lab BRAIL", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_file = os.path.join(save_dir, "latency_breakdown.png")
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Visualisasi breakdown latensi disimpan di: {out_file}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark latensi inferensi ResNet-18 vs MobileNetV3-Small.")
    parser.add_argument("--save_dir", type=str, default="results", help="Folder output")
    parser.add_argument("--runs", type=int, default=100, help="Jumlah iterasi benchmark")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("  BENCHMARK LATENSI INFERENSI ONBOARD ROBOT (SLIDE 16 & 22)")
    print(f"  Perangkat Pengujian: {device.type.upper()}")
    print("  Kandidat Model      : ResNet-18 vs MobileNetV3-Small")
    print("=" * 65)

    # 1. Load ResNet-18
    print("[1/2] Mengukur latensi ResNet-18...")
    model_resnet = models.resnet18(weights=None)
    model_resnet.fc = torch.nn.Linear(model_resnet.fc.in_features, 3)
    res_resnet = measure_model_latency("ResNet-18", model_resnet, device, num_runs=args.runs)

    # 2. Load MobileNetV3-Small
    print("[2/2] Mengukur latensi MobileNetV3-Small...")
    model_mobilenet = models.mobilenet_v3_small(weights=None)
    model_mobilenet.classifier[3] = torch.nn.Linear(model_mobilenet.classifier[3].in_features, 3)
    res_mobilenet = measure_model_latency("MobileNetV3-Small", model_mobilenet, device, num_runs=args.runs)

    # Tabel Rekapitulasi
    df_lat = pd.DataFrame([res_resnet, res_mobilenet])
    csv_out = os.path.join(args.save_dir, "latency_comparison.csv")
    df_lat.to_csv(csv_out, index=False)

    print("\n" + "=" * 65)
    print("  TABEL HASIL BENCHMARK LATENSI INFERENSI")
    print("=" * 65)
    print(df_lat[["model", "params_million", "size_mb", "mean_latency_ms", "p95_ms", "fps", "status_anggaran_35ms"]].to_string(index=False))
    print("=" * 65)
    print(f"[INFO] Data tersimpan di: {csv_out}")

    plot_latency_breakdown(res_resnet, res_mobilenet, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
