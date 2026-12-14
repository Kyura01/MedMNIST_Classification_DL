"""
Replikasi skrip pelatihan baseline MedMNIST2D (PyTorch) dari repo resmi
MedMNIST/experiments: MedMNIST2D/train_and_eval_pytorch.py

Pengaturan paper (Yang et al., 2023, MedMNIST v2):
  ResNet-18 / ResNet-50, input 28 atau 224 (resize dari 28, NEAREST)
  CrossEntropyLoss (BCEWithLogitsLoss untuk multi-label)
  batch size 128, Adam lr 0.001, 100 epoch
  MultiStepLR gamma 0.1 pada epoch 50 dan 75
  model terbaik = AUC validation tertinggi (early stopping sederhana)
  metrik AUC dan ACC memakai medmnist.Evaluator

Semua argumen default = pengaturan paper. Flag eksperimen di bagian
"EKSPERIMEN" default mati, sehingga tanpa flag tambahan hasilnya = baseline.

Contoh baseline paper (ResNet-18, 28):
  python train.py --data_flag dermamnist --download --as_rgb --seed 0
Contoh ResNet-18 (224):
  python train.py --data_flag dermamnist --download --as_rgb --resize
"""

import argparse
import csv
import json
import os
import random
import time
from copy import deepcopy

import medmnist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet50
from tqdm import trange

from dataset import AUGMENTATION_CHOICES, build_dataloaders, build_transforms
from models import ResNet18, ResNet50, load_imagenet_weights

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard opsional
    SummaryWriter = None

MULTI_LABEL = "multi-label, binary-class"


# ----------------------------------------------------------------------------
# Utilitas
# ----------------------------------------------------------------------------
def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(args, n_channels, n_classes):
    if args.resize:
        # jalur paper untuk input 224: ResNet torchvision standar
        fn = resnet18 if args.model_flag == "resnet18" else resnet50
        weights = "IMAGENET1K_V1" if args.pretrained else None
        model = fn(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(in_f, n_classes)) \
            if args.dropout > 0 else nn.Linear(in_f, n_classes)
        if args.se or args.cbam:
            print("[peringatan] --se / --cbam hanya didukung untuk input 28 (tanpa --resize), diabaikan.")
        return model

    fn = ResNet18 if args.model_flag == "resnet18" else ResNet50
    model = fn(in_channels=n_channels, num_classes=n_classes, use_se=args.se, dropout=args.dropout,
               use_cbam=args.cbam)
    if args.pretrained:
        if n_channels != 3:
            raise ValueError("--pretrained butuh input 3 kanal, tambahkan --as_rgb")
        n = load_imagenet_weights(model, args.model_flag)
        print(f"==> Bobot ImageNet dimuat ke {n} tensor (layer1..layer4)")
    return model


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Lin et al., 2017) yang stabil secara numerik."""

    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"--focal_gamma harus >= 0, diperoleh {gamma}")
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits, targets):
        if targets.ndim > 1:
            targets = targets.view(-1)
        targets = targets.long()

        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = torch.exp(log_pt).clamp(0.0, 1.0)

        focal_factor = (1.0 - pt) ** self.gamma
        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_weights(train_dataset, n_classes, device):
    """Hitung inverse class frequency weights: N / (C * N_c)."""
    labels = train_dataset.labels.reshape(-1)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device), w


def build_criterion(args, task, train_dataset, n_classes, device):
    if task == MULTI_LABEL:
        if args.loss != "ce" or args.class_weighted:
            print("[peringatan] loss khusus / class weight tidak dipakai untuk tugas multi-label.")
        return nn.BCEWithLogitsLoss()

    use_balanced_weight = args.class_weighted or (args.loss == "focal" and args.focal_alpha == "balanced")
    weight = None
    if use_balanced_weight:
        weight, w_np = compute_class_weights(train_dataset, n_classes, device)
        print("==> Class weight:", np.round(w_np, 3).tolist())

    if args.loss == "ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0)
    if args.loss == "label_smoothing":
        if not (0.0 <= args.label_smoothing < 1.0):
            raise ValueError(f"--label_smoothing harus di [0, 1), diperoleh {args.label_smoothing}")
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    if args.loss == "focal":
        return FocalLoss(gamma=args.focal_gamma, alpha=weight)
    raise ValueError(args.loss)


def build_optimizer(args, model):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                               weight_decay=args.weight_decay, nesterov=True)
    raise ValueError(args.optimizer)


def build_scheduler(args, optimizer):
    if args.scheduler == "multistep":
        milestones = [int(0.5 * args.num_epochs), int(0.75 * args.num_epochs)]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    if args.scheduler == "none":
        return None
    raise ValueError(args.scheduler)


# ----------------------------------------------------------------------------
# Train dan test (logika sama dengan kode resmi)
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, task, criterion, optimizer, device):
    model.train()
    losses = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        if task == MULTI_LABEL:
            targets = targets.to(torch.float32).to(device)
        else:
            targets = torch.squeeze(targets, 1).long().to(device)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, evaluator, loader, task, criterion, device, save_folder=None, run=None):
    model.eval()
    losses, scores = [], []
    for inputs, targets in loader:
        outputs = model(inputs.to(device, non_blocking=True))
        if task == MULTI_LABEL:
            targets = targets.to(torch.float32).to(device)
            loss = criterion(outputs, targets)
            outputs = torch.sigmoid(outputs)
        else:
            targets = torch.squeeze(targets, 1).long().to(device)
            loss = criterion(outputs, targets)
            outputs = torch.softmax(outputs, dim=1)
        losses.append(loss.item())
        scores.append(outputs.cpu())
    y_score = torch.cat(scores, 0).numpy()
    auc, acc = evaluator.evaluate(y_score, save_folder, run)
    return float(np.mean(losses)), float(auc), float(acc)


def append_result(path, fields, row):
    """Tambah satu baris ke results.csv bersama.

    Bila file lama memakai header berbeda (misalnya dibuat sebelum kolom baru
    ditambahkan), file ditulis ulang dengan gabungan kolom agar tetap terbaca
    pandas. Kolom yang tidak ada di baris lama dibiarkan kosong.
    """
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            old_rows = list(reader)
        if old_fields != fields:
            merged = list(fields) + [k for k in old_fields if k not in fields]
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=merged)
                w.writeheader()
                w.writerows(old_rows)
            fields = merged
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
    else:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerow(row)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(args):
    set_seed(args.seed, args.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    run_name = args.run or f"{args.data_flag}_{args.model_flag}_{224 if args.resize else args.size}_seed{args.seed}"
    out_dir = os.path.join(args.output_root, args.data_flag, f"{run_name}_{time.strftime('%y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("==> Preparing data...")
    data_bundle = build_dataloaders(args, device)
    task = data_bundle["task"]
    n_channels = data_bundle["n_channels"]
    n_classes = data_bundle["n_classes"]
    train_ds = data_bundle["train_ds"]
    train_loader = data_bundle["train_loader"]
    train_loader_eval = data_bundle["train_loader_eval"]
    val_loader = data_bundle["val_loader"]
    test_loader = data_bundle["test_loader"]

    print(f"==> Device: {device} | task: {task} | kelas: {n_classes} | output: {out_dir}")
    print(f"    train {len(train_ds)} | val {len(data_bundle['val_ds'])} | test {len(data_bundle['test_ds'])}")

    print("==> Building model...")
    model = build_model(args, n_channels, n_classes).to(device)
    print(f"    parameter: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    ev_kw = dict(size=args.size)
    if args.data_root:
        ev_kw["root"] = args.data_root
    train_ev = medmnist.Evaluator(args.data_flag, "train", **ev_kw)
    val_ev = medmnist.Evaluator(args.data_flag, "val", **ev_kw)
    test_ev = medmnist.Evaluator(args.data_flag, "test", **ev_kw)

    criterion = build_criterion(args, task, train_ds, n_classes, device)
    eff_ls = args.label_smoothing if args.loss == "label_smoothing" else 0.0
    eff_gamma = args.focal_gamma if args.loss == "focal" else 0.0
    eff_alpha = args.focal_alpha if args.loss == "focal" else "none"
    print(f"==> Loss: {args.loss} (ls={eff_ls}, gamma={eff_gamma}, alpha={eff_alpha}) | weight_decay: {args.weight_decay}")

    # Mode evaluasi saja (sama dengan --model_path di kode resmi)
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device)["net"], strict=True)
        if args.num_epochs == 0:
            for name, ev, ld in [("train", train_ev, train_loader_eval), ("val", val_ev, val_loader),
                                 ("test", test_ev, test_loader)]:
                _, auc, acc = evaluate(model, ev, ld, task, criterion, device, out_dir, run_name)
                print(f"{name}  auc: {auc:.5f}  acc: {acc:.5f}")
            return

    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)
    writer = SummaryWriter(os.path.join(out_dir, "tensorboard")) if SummaryWriter else None

    best_auc, best_epoch = -1.0, -1
    best_state = deepcopy(model.state_dict())
    history = []

    print("==> Training...")
    for epoch in trange(args.num_epochs):
        tr_loss = train_one_epoch(model, train_loader, task, criterion, optimizer, device)
        va_loss, va_auc, va_acc = evaluate(model, val_ev, val_loader, task, criterion, device)
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train_loss=tr_loss,
                   val_loss=va_loss, val_auc=va_auc, val_acc=va_acc)

        # Kode resmi juga menghitung metrik train & test tiap epoch (hanya untuk log).
        # Pemilihan model tetap dari val, jadi hasil akhir tidak berubah.
        if args.log_all:
            _, row["train_auc"], row["train_acc"] = evaluate(model, train_ev, train_loader_eval, task, criterion, device)
            _, row["test_auc"], row["test_acc"] = evaluate(model, test_ev, test_loader, task, criterion, device)

        if scheduler is not None:
            scheduler.step()

        history.append(row)
        if writer:
            for k, v in row.items():
                if k != "epoch":
                    writer.add_scalar(k, v, epoch)

        if va_auc > best_auc:
            best_auc, best_epoch = va_auc, epoch
            best_state = deepcopy(model.state_dict())
        if epoch % args.print_every == 0 or epoch == args.num_epochs - 1:
            print(f"  ep {epoch:3d} | loss {tr_loss:.4f} | val auc {va_auc:.4f} acc {va_acc:.4f} | best {best_auc:.4f} @ {best_epoch}")

    torch.save({"net": best_state}, os.path.join(out_dir, "best_model.pth"))
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # Evaluasi akhir model terbaik (test set dipakai di sini)
    model.load_state_dict(best_state)
    res = {}
    for name, ev, ld in [("train", train_ev, train_loader_eval), ("val", val_ev, val_loader),
                         ("test", test_ev, test_loader)]:
        _, auc, acc = evaluate(model, ev, ld, task, criterion, device, out_dir, run_name)
        res[f"{name}_auc"], res[f"{name}_acc"] = auc, acc

    log = (f"{args.data_flag}\n"
           f"loss: {args.loss} (ls={eff_ls}, gamma={eff_gamma}, alpha={eff_alpha}) | weight_decay: {args.weight_decay}\n"
           f"train  auc: {res['train_auc']:.5f}  acc: {res['train_acc']:.5f}\n"
           f"val  auc: {res['val_auc']:.5f}  acc: {res['val_acc']:.5f}\n"
           f"test  auc: {res['test_auc']:.5f}  acc: {res['test_acc']:.5f}\n"
           f"best epoch: {best_epoch}\n")
    print(log)
    with open(os.path.join(out_dir, f"{args.data_flag}_log.txt"), "a") as f:
        f.write(log)
    if writer:
        writer.close()

    # Rekap semua run ke satu CSV bersama (untuk tabel laporan)
    summary_path = os.path.join(args.output_root, "results.csv")
    fields = ["run", "exp", "data_flag", "model_flag", "img_size", "seed", "augment", "optimizer",
              "scheduler", "loss", "weight_decay", "label_smoothing", "focal_gamma", "focal_alpha",
              "class_weighted", "pretrained", "dropout", "se", "cbam",
              "best_epoch", "val_auc", "val_acc", "test_auc", "test_acc", "out_dir"]
    row = dict(run=run_name, exp=args.exp, data_flag=args.data_flag, model_flag=args.model_flag,
               img_size=224 if args.resize else args.size, seed=args.seed, augment=args.augment,
               optimizer=args.optimizer, scheduler=args.scheduler, loss=args.loss,
               weight_decay=args.weight_decay, label_smoothing=eff_ls,
               focal_gamma=eff_gamma, focal_alpha=eff_alpha, class_weighted=args.class_weighted,
               pretrained=args.pretrained, dropout=args.dropout, se=args.se, cbam=args.cbam,
               best_epoch=best_epoch, val_auc=res["val_auc"], val_acc=res["val_acc"],
               test_auc=res["test_auc"], test_acc=res["test_acc"], out_dir=out_dir)
    append_result(summary_path, fields, row)
    return res


def get_parser():
    p = argparse.ArgumentParser(description="Replikasi baseline MedMNIST2D + flag eksperimen")
    # --- argumen kode resmi ---
    p.add_argument("--data_flag", default="dermamnist", type=str)
    p.add_argument("--output_root", default="./output", type=str)
    p.add_argument("--num_epochs", default=100, type=int,
                   help="0 = hanya evaluasi model dari --model_path")
    p.add_argument("--size", default=28, type=int, help="ukuran dataset MedMNIST: 28/64/128/224 (paper: 28)")
    p.add_argument("--batch_size", default=128, type=int)
    p.add_argument("--download", action="store_true")
    p.add_argument("--resize", action="store_true", help="resize 28 -> 224 (NEAREST), seperti paper")
    p.add_argument("--as_rgb", action="store_true", help="ubah grayscale ke 3 kanal (paper: selalu 3 kanal)")
    p.add_argument("--model_path", default=None, type=str)
    p.add_argument("--model_flag", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--run", default=None, type=str, help="nama run")
    p.add_argument("--lr", default=0.001, type=float)
    # --- tambahan teknis ---
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--data_root", default=None, type=str, help="folder dataset (default ~/.medmnist)")
    p.add_argument("--log_all", action="store_true", help="hitung metrik train & test tiap epoch (lebih lambat)")
    p.add_argument("--print_every", default=5, type=int)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--exp", default="baseline", type=str, help="label eksperimen untuk results.csv")
    # --- EKSPERIMEN (default = paper) ---
    p.add_argument("--augment", "--aug", dest="augment", default="none",
                   choices=list(AUGMENTATION_CHOICES),
                   help="variasi augmentasi data Anggota 1 (default: none)")   # Anggota 1
    p.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"])                        # Anggota 2
    p.add_argument("--scheduler", default="multistep", choices=["multistep", "cosine", "none"])            # Anggota 2
    p.add_argument("--loss", default="ce", choices=["ce", "label_smoothing", "focal"],
                   help="fungsi loss Anggota 3 (default: ce)")                                           # Anggota 3
    p.add_argument("--weight_decay", default=0.0, type=float)                                              # Anggota 3
    p.add_argument("--label_smoothing", default=0.1, type=float,
                   help="nilai label smoothing, aktif saat --loss label_smoothing (default: 0.1)")        # Anggota 3
    p.add_argument("--focal_gamma", default=2.0, type=float,
                   help="parameter fokus gamma saat --loss focal (default: 2.0)")                        # Anggota 3
    p.add_argument("--focal_alpha", default="none", choices=["none", "balanced"],
                   help="bobot kelas saat --loss focal (default: none)")                                   # Anggota 3
    p.add_argument("--class_weighted", action="store_true")                                                # Anggota 3
    p.add_argument("--pretrained", action="store_true")                                                    # Anggota 4
    p.add_argument("--dropout", default=0.0, type=float)                                                   # Anggota 4
    p.add_argument("--se", action="store_true")                                                            # Anggota 4
    p.add_argument("--cbam", action="store_true",
                   help="blok CBAM (channel + spatial attention), tidak bisa bersama --se")             # Anggota 4
    return p


if __name__ == "__main__":
    main(get_parser().parse_args())
