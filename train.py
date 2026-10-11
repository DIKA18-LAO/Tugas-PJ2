"""
Script Pelatihan & Fine-Tuning Tiga Mode pada ResNet-18
Mata Kuliah: RET503 Computer Vision and Deep Learning (Pertemuan 3)
Politeknik Negeri Batam

Eksperimen 3 Mode:
1. feature : Pretrained ImageNet, seluruh backbone beku, hanya FC dilatih (LR=1e-3)
2. partial : Pretrained ImageNet, layer1-3 beku, layer4 dilatih (LR=1e-4) & FC dilatih (LR=1e-3)
3. scratch : Bobot acak, seluruh jaringan dilatih dari nol (LR=1e-3)

Fitur Teknis:
- Augmentasi: RandomResizedCrop, HorizontalFlip, ColorJitter
- Normalisasi ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Frozen BatchNorm diatur tetap dalam eval() mode (Slide 11)
- Scheduler: CosineAnnealingLR
- Tracking: Best Val Acc, Total Training Time, Epoch saat Val Acc >= 90%
- Output: Checkpoints, history CSV, tabel perbandingan, grafik komparasi
"""

import os
import time
import argparse
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# 1. Definisi Transformasi & Preprocessing (Slide 11, 13, 23)
def get_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


# 2. Inisialisasi Model & Konfigurasi Freezing (Slide 11 & 23)
def build_model(mode, num_classes=3):
    if mode == "scratch":
        # Pelatihan dari nol (bobot acak)
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        # Seluruh parameter dilatih
        for p in model.parameters():
            p.requires_grad = True

    elif mode == "feature":
        # Feature Extraction: backbone beku total, hanya head dilatih
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for p in model.parameters():
            p.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        # Head baru otomatis requires_grad = True

    elif mode == "partial":
        # Fine-Tuning Parsial: layer1-3 beku, layer4 + head dilatih
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for p in model.parameters():
            p.requires_grad = False

        # Buka layer4
        for p in model.layer4.parameters():
            p.requires_grad = True

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        # Head baru otomatis requires_grad = True

    else:
        raise ValueError(f"Mode tidak dikenal: {mode}")

    return model


# 3. Konfigurasi Optimizer dengan Discriminative LR (Slide 12 & 23)
def build_optimizer(model, mode):
    if mode == "scratch":
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        return Adam(trainable_params, lr=1e-3)

    elif mode == "feature":
        # Hanya classifier head
        trainable_params = [p for p in model.fc.parameters() if p.requires_grad]
        return Adam(trainable_params, lr=1e-3)

    elif mode == "partial":
        # Discriminative Learning Rate: layer4 (1e-4) & fc (1e-3)
        return Adam([
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 1e-3}
        ])


def set_bn_eval(module):
    """Pastikan batch norm lapisan beku tetap dalam mode eval() (Slide 11)."""
    if isinstance(module, nn.BatchNorm2d):
        module.eval()


# 4. Fungsi Pelatihan untuk Satu Mode
def train_single_mode(mode, data_dir="dataset_split", epochs=10, batch_size=16, device="cpu", save_dir="results"):
    print("\n" + "=" * 65)
    print(f"  MEMULAI PELATIHAN RESNET-18 | MODE: {mode.upper()}")
    print("=" * 65)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    train_trans, val_trans = get_transforms()
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_trans)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_trans)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    num_classes = len(train_dataset.classes)
    class_names = train_dataset.classes
    print(f"[INFO] Kelas Target ({num_classes}): {class_names}")
    print(f"[INFO] Data Train: {len(train_dataset)} | Data Val: {len(val_dataset)}")

    model = build_model(mode, num_classes=num_classes).to(device)
    optimizer = build_optimizer(model, mode)
    criterion = nn.CrossEntropyLoss()
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Parameter Trainable: {trainable_count:,} / {total_count:,} ({trainable_count/total_count*100:.2f}%)")

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": []
    }

    best_val_acc = 0.0
    first_epoch_ge_90 = None
    start_total_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Phase Training
        model.train()
        if mode in ["feature", "partial"]:
            # Bekukan statistik BatchNorm pada backbone (Slide 11)
            model.apply(set_bn_eval)

        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data).item()
            total_train += labels.size(0)

        scheduler.step()
        train_epoch_loss = running_loss / total_train
        train_epoch_acc = (correct_train / total_train) * 100.0

        # Phase Validation
        model.eval()
        val_running_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data).item()
                total_val += labels.size(0)

        val_epoch_loss = val_running_loss / total_val
        val_epoch_acc = (correct_val / total_val) * 100.0
        epoch_dur = time.time() - epoch_start

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_epoch_loss, 4))
        history["train_acc"].append(round(train_epoch_acc, 2))
        history["val_loss"].append(round(val_epoch_loss, 4))
        history["val_acc"].append(round(val_epoch_acc, 2))
        history["epoch_time"].append(round(epoch_dur, 2))

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {train_epoch_loss:.4f} | Train Acc: {train_epoch_acc:6.2f}% | "
              f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:6.2f}% | "
              f"Time: {epoch_dur:.1f}s")

        if val_epoch_acc >= 90.0 and first_epoch_ge_90 is None:
            first_epoch_ge_90 = epoch
            print(f"  >>> TARGET TERCAPAI: Val Acc >= 90% pada Epoch ke-{epoch}!")

        # Simpan checkpoint bobot terbaik
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            torch.save(model.state_dict(), f"checkpoints/best_resnet18_{mode}.pth")

    total_training_time = time.time() - start_total_time
    print("-" * 65)
    print(f"[HASIL AKHIR - MODE {mode.upper()}]")
    print(f"  Akurasi Val Terbaik : {best_val_acc:.2f}%")
    print(f"  Waktu Pelatihan     : {total_training_time:.2f} detik")
    print(f"  Epoch saat >= 90%   : {first_epoch_ge_90 if first_epoch_ge_90 is not None else 'Tidak tercapai'}")
    print("=" * 65)

    # Simpan riwayat ke CSV
    df_history = pd.DataFrame(history)
    df_history.to_csv(os.path.join(save_dir, f"history_{mode}.csv"), index=False)

    return {
        "mode": mode,
        "bobot_awal": "ImageNet" if mode != "scratch" else "Acak",
        "yang_dilatih": "fc saja" if mode == "feature" else ("layer4 + fc" if mode == "partial" else "semua"),
        "learning_rate": "1e-3" if mode == "feature" else ("1e-4 / 1e-3" if mode == "partial" else "1e-3"),
        "akurasi_val_terbaik": f"{best_val_acc:.2f}%",
        "waktu_pelatihan": f"{total_training_time:.1f}s",
        "epoch_ge_90": str(first_epoch_ge_90) if first_epoch_ge_90 is not None else "-"
    }


# 5. Plot Grafik Perbandingan 3 Mode (Slide 23 & 25)
def plot_comparisons(save_dir="results"):
    modes = ["feature", "partial", "scratch"]
    histories = {}

    for m in modes:
        csv_file = os.path.join(save_dir, f"history_{m}.csv")
        if os.path.exists(csv_file):
            histories[m] = pd.read_csv(csv_file)

    if not histories:
        print("[WARN] Tidak ada file riwayat pelatihan untuk diplot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {"feature": "#1f77b4", "partial": "#2ca02c", "scratch": "#d62728"}
    labels = {
        "feature": "Feature Extraction (fc)",
        "partial": "Partial Fine-Tuning (layer4+fc)",
        "scratch": "Scratch (dari nol)"
    }

    # Subplot 1: Akurasi Validasi
    ax1 = axes[0]
    for m, df in histories.items():
        ax1.plot(df["epoch"], df["val_acc"], marker="o", linewidth=2.2,
                 label=labels[m], color=colors[m])

    # Garis target 90%
    ax1.axhline(y=90.0, color="gray", linestyle="--", linewidth=1.5, label="Target Kinerja (90%)")
    ax1.set_title("Perbandingan Akurasi Validasi vs Epoch (ResNet-18)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Validation Accuracy (%)", fontsize=11)
    ax1.set_ylim([20, 102])
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=10)

    # Subplot 2: Validation Loss
    ax2 = axes[1]
    for m, df in histories.items():
        ax2.plot(df["epoch"], df["val_loss"], marker="s", linewidth=2.0,
                 label=labels[m], color=colors[m])

    ax2.set_title("Perbandingan Validation Loss vs Epoch (ResNet-18)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Cross Entropy Loss", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=10)

    plt.suptitle("Eksperimen Transfer Learning Robot Trash Sorting Lab BRAIL", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_img = os.path.join(save_dir, "training_comparison.png")
    plt.savefig(out_img, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Grafik perbandingan berhasil disimpan di: {out_img}")


def main():
    parser = argparse.ArgumentParser(description="Latih model ResNet-18 dalam 3 mode.")
    parser.add_argument("--mode", type=str, default="all", choices=["feature", "partial", "scratch", "all"],
                        help="Mode pelatihan: 'feature', 'partial', 'scratch', atau 'all'")
    parser.add_argument("--epochs", type=int, default=10, help="Jumlah epoch (default: 10)")
    parser.add_argument("--batch_size", type=int, default=16, help="Ukuran batch (default: 16)")
    parser.add_argument("--data_dir", type=str, default="dataset_split", help="Folder dataset_split")
    parser.add_argument("--save_dir", type=str, default="results", help="Folder penyimpanan output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Menggunakan perangkat akselerator: {device}")

    # Set random seed untuk reproduksibilitas
    torch.manual_seed(42)

    results_table = []
    if args.mode == "all":
        modes_to_run = ["feature", "partial", "scratch"]
    else:
        modes_to_run = [args.mode]

    for m in modes_to_run:
        res = train_single_mode(
            mode=m,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            save_dir=args.save_dir
        )
        results_table.append(res)

    if len(results_table) > 1 or args.mode == "all":
        # Simpan tabel hasil 3 mode ke CSV dan Markdown
        df_res = pd.DataFrame(results_table)
        df_res.to_csv(os.path.join(args.save_dir, "results_table.csv"), index=False)
        print("\n" + "=" * 65)
        print("  TABEL REKAPITULASI HASIL 3 MODE EKSPERIMEN (SLIDE 23 & 25)")
        print("=" * 65)
        print(df_res.to_string(index=False))
        print("=" * 65)

        # Plot grafik perbandingan
        plot_comparisons(save_dir=args.save_dir)


if __name__ == "__main__":
    main()
