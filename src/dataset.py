"""
Modul pemuatan data, transformasi, dan DataLoader untuk MedMNIST2D (Anggota 1).

Bagian reproduksi (MedMNIST v2 / Yang et al., 2023 & repo resmi MedMNIST/experiments):
  - Memuat split resmi train / val / test via library `medmnist` (tanpa custom split).
  - Mendukung konversi grayscale ke 3 kanal (--as_rgb) dan resize 28 -> 224
    dengan InterpolationMode.NEAREST (--resize).
  - Normalisasi piksel standar kode resmi: ToTensor() + Normalize(mean=[.5], std=[.5]).
  - DataLoader train dengan shuffle=True dan torch.Generator terikat --seed.

Sumbu eksperimen Anggota 1 (augmentasi data, default 'none' = baseline paper):
  - none        : tanpa augmentasi (baseline persis dengan kode resmi)
  - flip_rot    : RandomHorizontalFlip + RandomRotation(15)
  - trivial     : TrivialAugmentWide
  - randaugment : RandAugment
"""

import os

import medmnist
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
from medmnist import INFO
from torchvision.transforms import InterpolationMode

AUGMENTATION_CHOICES = ("none", "flip_rot", "trivial", "randaugment")


def build_transforms(args):
    """Bangun transformasi train dan evaluasi.

    Transformasi evaluasi mengikuti kode resmi tanpa augmentasi.
    Transformasi train menambahkan augmentasi hanya bila args.augment != 'none'.
    """
    base = []
    if getattr(args, "resize", False):
        base.append(transforms.Resize((224, 224), interpolation=InterpolationMode.NEAREST))

    tail = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]

    augment_mode = getattr(args, "augment", "none")
    if augment_mode == "none":
        aug = []
    elif augment_mode == "flip_rot":
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
        ]
    elif augment_mode == "trivial":
        aug = [transforms.TrivialAugmentWide()]
    elif augment_mode == "randaugment":
        aug = [transforms.RandAugment()]
    else:
        raise ValueError(
            f"Mode augmentasi tidak valid: {augment_mode!r}. "
            f"Pilihan: {AUGMENTATION_CHOICES}"
        )

    train_tf = transforms.Compose(base + aug + tail)
    eval_tf = transforms.Compose(base + tail)
    return train_tf, eval_tf


def build_dataloaders(args, device):
    """Siapkan dataset resmi MedMNIST dan DataLoader untuk train, val, dan test."""
    if args.data_flag not in INFO:
        raise ValueError(f"Subset MedMNIST tidak dikenal: {args.data_flag!r}")

    info = INFO[args.data_flag]
    task = info["task"]
    n_channels = 3 if args.as_rgb else info["n_channels"]
    n_classes = len(info["label"])
    data_class = getattr(medmnist, info["python_class"])

    train_tf, eval_tf = build_transforms(args)

    kw = dict(download=args.download, as_rgb=args.as_rgb, size=args.size)
    if args.data_root:
        os.makedirs(args.data_root, exist_ok=True)
        kw["root"] = args.data_root

    train_ds = data_class(split="train", transform=train_tf, **kw)
    train_ds_eval = data_class(split="train", transform=eval_tf, **kw)
    val_ds = data_class(split="val", transform=eval_tf, **kw)
    test_ds = data_class(split="test", transform=eval_tf, **kw)

    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    train_loader = data.DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs)
    train_loader_eval = data.DataLoader(train_ds_eval, shuffle=False, **loader_kwargs)
    val_loader = data.DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = data.DataLoader(test_ds, shuffle=False, **loader_kwargs)

    return {
        "info": info,
        "task": task,
        "n_channels": n_channels,
        "n_classes": n_classes,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "train_loader": train_loader,
        "train_loader_eval": train_loader_eval,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }
