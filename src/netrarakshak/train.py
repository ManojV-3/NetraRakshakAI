"""Reproducible two-stage training loop for NetraRakshak AI EfficientNet-B0.

Optimized for 4 GB VRAM GPUs (NVIDIA GeForce RTX 3050 Laptop GPU) with:
  - Strict CUDA device selection (never silently falling back to CPU)
  - FP16 mixed precision (AMP + GradScaler)
  - Gradient accumulation (2 steps) and OOM batch-size fallback (8 -> 4 -> 2)
  - Per-epoch GPU VRAM and system/process RAM monitoring with low-RAM safety stop
  - Periodic recovery checkpointing + best validation macro-F1 checkpointing
  - Full training logs and individual loss, accuracy, and macro-F1 graphs
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

from src.netrarakshak.config import (
    ARTIFACTS_DIR,
    DEFAULT_SEED,
    DR_CLASSES,
    IMAGE_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
)

_mpl_dir = ARTIFACTS_DIR / ".mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.netrarakshak.config import VALID_LABELS
from src.netrarakshak.model import (
    build_efficientnet_b0,
    build_loss_function,
    build_weighted_sampler,
    compute_class_weights,
    compute_effective_number_weights,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_top_backbone_layers,
)
from src.netrarakshak.preprocessing import (
    PreprocessingConfig,
    RetinalFundusDataset,
    make_advanced_augmentation,
    save_preprocessing_config,
)


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MemStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_ram_usage_stats() -> dict[str, float | None]:
    """Query process working-set RAM (MiB) and system RAM used/available (GiB)."""
    if os.name != "nt":
        return {
            "process_ram_mb": None,
            "system_ram_used_gb": None,
            "system_ram_avail_gb": None,
            "system_ram_total_gb": None,
        }

    status = _MemStatusEx()
    status.dwLength = ctypes.sizeof(_MemStatusEx)
    avail_gb: float | None = None
    total_gb: float | None = None
    used_gb: float | None = None
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        total_gb = round(float(status.ullTotalPhys) / (1024.0**3), 2)
        avail_gb = round(float(status.ullAvailPhys) / (1024.0**3), 2)
        used_gb = round(float(status.ullTotalPhys - status.ullAvailPhys) / (1024.0**3), 2)

    proc_mb: float | None = None
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            proc_mb = round(float(counters.WorkingSetSize) / (1024.0**2), 1)
    except OSError:
        proc_mb = None

    return {
        "process_ram_mb": proc_mb,
        "system_ram_used_gb": used_gb,
        "system_ram_avail_gb": avail_gb,
        "system_ram_total_gb": total_gb,
    }


def select_training_device(require_cuda: bool = True) -> tuple[torch.device, dict[str, Any]]:
    """Select CUDA NVIDIA GPU when available; fail loudly if require_cuda=True and absent."""
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device = torch.device("cuda:0")
        name = torch.cuda.get_device_name(device)
        cap = torch.cuda.get_device_capability(device)
        free_b, total_b = torch.cuda.mem_get_info(device)
        fp16_supported = cap[0] >= 6
        info: dict[str, Any] = {
            "device": str(device),
            "cuda_available": True,
            "cuda_version": torch.version.cuda,
            "device_name": name,
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "vram_total_mb": round(total_b / (1024.0**2), 1),
            "vram_free_mb": round(free_b / (1024.0**2), 1),
            "fp16_supported": fp16_supported,
        }
        return device, info

    if require_cuda:
        raise RuntimeError(
            "CUDA GPU is unavailable; refusing to silently switch to CPU. "
            "Pass --allow-cpu only if CPU training is explicitly intended."
        )

    device = torch.device("cpu")
    return device, {
        "device": "cpu",
        "cuda_available": False,
        "cuda_version": None,
        "device_name": "CPU",
        "compute_capability": None,
        "vram_total_mb": 0.0,
        "vram_free_mb": 0.0,
        "fp16_supported": False,
    }


def get_gpu_memory_stats(device: torch.device) -> dict[str, float]:
    """Return peak allocated, peak reserved, and currently free VRAM in MiB."""
    if device.type != "cuda":
        return {"peak_alloc_mb": 0.0, "peak_reserved_mb": 0.0, "free_vram_mb": 0.0}
    free_b, _ = torch.cuda.mem_get_info(device)
    return {
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0**2), 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0**2), 1),
        "free_vram_mb": round(free_b / (1024.0**2), 1),
    }


def choose_adaptive_loader_settings(
    requested_batch_size: int | None,
    requested_workers: int | None,
    requested_grad_accum: int | None,
    device: torch.device,
) -> tuple[int, int, int]:
    """Select batch size, worker count, and gradient accumulation for available hardware."""
    if requested_batch_size is not None:
        batch_size = max(1, requested_batch_size)
    elif device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
        if vram_gb <= 4.5:
            batch_size = 8
        elif vram_gb <= 8.5:
            batch_size = 16
        else:
            batch_size = 32
    else:
        batch_size = 8

    if requested_grad_accum is not None:
        grad_accum_steps = max(1, requested_grad_accum)
    elif batch_size <= 8:
        grad_accum_steps = 2
    else:
        grad_accum_steps = 1

    avail_ram_gb = get_ram_usage_stats()["system_ram_avail_gb"]
    if requested_workers is not None:
        num_workers = max(0, requested_workers)
    elif avail_ram_gb is not None and avail_ram_gb < 0.8:
        num_workers = 0
    else:
        num_workers = 2

    return batch_size, num_workers, grad_accum_steps


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one training or validation epoch with optional FP16 AMP & gradient accumulation."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    if total_batches == 0:
        raise ValueError("DataLoader produced 0 batches.")

    accum_steps = max(1, grad_accum_steps)
    context = torch.enable_grad() if is_train else torch.no_grad()
    pin_non_blocking = device.type == "cuda"

    with context:
        window_size = 1
        for batch_idx, (images, targets) in enumerate(loader):
            if batch_idx >= total_batches:
                break

            if is_train and (batch_idx % accum_steps == 0):
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                window_size = min(accum_steps, total_batches - batch_idx)

            images = images.to(device, non_blocking=pin_non_blocking)
            targets = targets.to(device, non_blocking=pin_non_blocking)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                assert optimizer is not None
                scaled_loss = loss / float(window_size)
                if scaler is not None and use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_step_boundary = ((batch_idx + 1) % accum_steps == 0) or (
                    batch_idx + 1 == total_batches
                )
                if is_step_boundary:
                    if scaler is not None and use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()

            batch_n = int(targets.size(0))
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(all_targets, all_preds))
    bal_acc = float(balanced_accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    qwk = (
        float(cohen_kappa_score(all_targets, all_preds, labels=list(VALID_LABELS), weights="quadratic"))
        if len(set(all_targets)) > 1 and len(set(all_preds)) > 1
        else 0.0
    )
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "samples": float(total_samples),
    }


def evaluate_validation_checkpoint(
    checkpoint_path: Path,
    val_csv: Path,
    artifacts_dir: Path,
    cache_dir: Path | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate a saved checkpoint strictly on val.csv and save validation diagnostics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    prep_cfg = PreprocessingConfig.from_dict(ckpt["preprocessing_config"])
    ds = RetinalFundusDataset(val_csv, prep_cfg, is_training=False, image_cache_dir=cache_dir)
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, max(1, len(ds))),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_efficientnet_b0(
        num_classes=int(ckpt.get("num_classes", NUM_CLASSES)), pretrained=False
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds: list[int] = []
    targs: list[int] = []
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device, non_blocking=(device.type == "cuda")))
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            targs.extend(targets.tolist())

    labels = list(VALID_LABELS)
    target_names = [f"{c}: {DR_CLASSES[c]}" for c in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        targs, preds, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targs, preds, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(targs, preds, labels=labels)
    acc = float(accuracy_score(targs, preds))
    bal_acc = float(balanced_accuracy_score(targs, preds))
    w_f1 = float(f1_score(targs, preds, labels=labels, average="weighted", zero_division=0))
    qwk = (
        float(cohen_kappa_score(targs, preds, labels=labels, weights="quadratic"))
        if len(set(targs)) > 1 and len(set(preds)) > 1
        else 0.0
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    cm_df.to_csv(artifacts_dir / "val_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(target_names)),
        yticks=np.arange(len(target_names)),
        xticklabels=target_names,
        yticklabels=target_names,
        title="Validation Confusion Matrix",
        ylabel="Actual Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(artifacts_dir / "val_confusion_matrix.png", dpi=150)
    plt.close(fig)

    per_class = {
        str(c): {
            "class_name": DR_CLASSES[c],
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, c in enumerate(labels)
    }
    payload = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "val_samples": len(targs),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": w_f1,
        "quadratic_weighted_kappa": qwk,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    with open(artifacts_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def _save_single_metric_curve(
    epochs: pd.Series,
    train_vals: pd.Series,
    val_vals: pd.Series,
    title: str,
    ylabel: str,
    train_label: str,
    val_label: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Save an individual metric curve PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, train_vals, marker="o", markersize=3.5, label=train_label)
    ax.plot(epochs, val_vals, marker="s", markersize=3.5, label=val_label)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_all_training_curves(history_df: pd.DataFrame, artifacts_dir: Path) -> None:
    """Save individual loss, accuracy, macro-F1 graphs plus combined overview."""
    if history_df.empty:
        return
    epochs = history_df["epoch"]
    _save_single_metric_curve(
        epochs,
        history_df["train_loss"],
        history_df["val_loss"],
        title="Training & Validation Loss",
        ylabel="Weighted Cross-Entropy Loss",
        train_label="Train Loss",
        val_label="Val Loss",
        output_path=artifacts_dir / "loss_curve.png",
    )
    _save_single_metric_curve(
        epochs,
        history_df["train_accuracy"],
        history_df["val_accuracy"],
        title="Training & Validation Accuracy",
        ylabel="Accuracy",
        train_label="Train Accuracy",
        val_label="Val Accuracy",
        output_path=artifacts_dir / "accuracy_curve.png",
        ylim=(0.0, 1.0),
    )
    _save_single_metric_curve(
        epochs,
        history_df["train_macro_f1"],
        history_df["val_macro_f1"],
        title="Training & Validation Macro F1",
        ylabel="Macro F1-Score",
        train_label="Train Macro-F1",
        val_label="Val Macro-F1",
        output_path=artifacts_dir / "macro_f1_curve.png",
        ylim=(0.0, 1.0),
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["train_accuracy"], label="Train Accuracy")
    axes[1].plot(epochs, history_df["val_accuracy"], label="Val Accuracy")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history_df["train_macro_f1"], label="Train Macro-F1")
    axes[2].plot(epochs, history_df["val_macro_f1"], label="Val Macro-F1")
    axes[2].set_title("Macro-F1 per Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(artifacts_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def _build_checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    phase_name: str,
    best_val_macro_f1: float,
    val_metrics: dict[str, float],
    prep_config: PreprocessingConfig,
    training_config: dict[str, Any],
    hw_info: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assemble complete self-contained checkpoint dictionary."""
    return {
        "backbone": "efficientnet_b0",
        "num_classes": NUM_CLASSES,
        "class_names": DR_CLASSES,
        "epoch": epoch,
        "phase": phase_name,
        "best_val_macro_f1": best_val_macro_f1,
        "val_metrics": val_metrics,
        "preprocessing_config": prep_config.to_dict(),
        "training_config": training_config,
        "hardware_config": hw_info,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "seed": seed,
    }


def train_pipeline(
    train_csv: Path = PROCESSED_DATA_DIR / "train.csv",
    val_csv: Path = PROCESSED_DATA_DIR / "val.csv",
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    artifacts_dir: Path = ARTIFACTS_DIR,
    head_epochs: int = 5,
    finetune_epochs: int = 15,
    unfreeze_blocks: int = 2,
    head_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 5,
    batch_size: int | None = None,
    fallback_batch_size: int = 4,
    num_workers: int | None = None,
    grad_accum_steps: int | None = None,
    use_amp: bool | None = None,
    seed: int = DEFAULT_SEED,
    pretrained: bool = True,
    overwrite_checkpoint: bool = False,
    require_cuda: bool = True,
    min_free_ram_gb: float = 0.35,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    image_size: tuple[int, int] = IMAGE_SIZE,
    loss_type: str = "weighted_ce",
    weight_power: float = 0.75,
    effective_beta: float = 0.999,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
    use_weighted_sampler: bool = False,
    sampler_power: float = 0.5,
    use_advanced_aug: bool = False,
    cache_dir: Path | None = None,
    save_recovery: bool = True,
) -> dict[str, Any]:
    """Train EfficientNet-B0 in two stages (head warmup + partial backbone fine-tuning)."""
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(
            f"Prepared manifests not found ({train_csv}, {val_csv}). Run prepare_data.py first."
        )
    if checkpoint_path.exists() and not overwrite_checkpoint:
        raise FileExistsError(
            f"Checkpoint already exists at {checkpoint_path}. Pass --overwrite to replace it "
            "or specify a different --checkpoint path."
        )

    set_seed(seed)
    device, hw_info = select_training_device(require_cuda=require_cuda)
    effective_batch_size, effective_workers, effective_accum = choose_adaptive_loader_settings(
        batch_size, num_workers, grad_accum_steps, device
    )
    amp_enabled = hw_info["fp16_supported"] if use_amp is None else (use_amp and device.type == "cuda")

    prep_config = (
        PreprocessingConfig(image_size=image_size, train_augmentation=make_advanced_augmentation())
        if use_advanced_aug
        else PreprocessingConfig(image_size=image_size)
    )
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    save_preprocessing_config(prep_config, artifacts_dir / "preprocessing_config.json")

    train_dataset = RetinalFundusDataset(
        train_csv, prep_config, is_training=True, image_cache_dir=cache_dir
    )
    val_dataset = RetinalFundusDataset(
        val_csv, prep_config, is_training=False, image_cache_dir=cache_dir
    )

    if loss_type == "effective_ce":
        class_weights = compute_effective_number_weights(
            train_dataset.labels, num_classes=NUM_CLASSES, beta=effective_beta
        ).to(device)
    elif loss_type in ("weighted_ce", "focal"):
        class_weights = compute_class_weights(
            train_dataset.labels, num_classes=NUM_CLASSES, power=weight_power
        ).to(device)
    else:
        class_weights = None

    criterion = build_loss_function(
        class_weights=class_weights,
        label_smoothing=label_smoothing,
        loss_type=loss_type,
        focal_gamma=focal_gamma,
    )

    model = build_efficientnet_b0(
        num_classes=NUM_CLASSES, pretrained=pretrained, dropout=0.2
    ).to(device)

    training_config: dict[str, Any] = {
        "architecture": "efficientnet_b0",
        "pretrained": pretrained,
        "input_size": list(image_size),
        "num_classes": NUM_CLASSES,
        "class_names": DR_CLASSES,
        "optimizer": "AdamW",
        "loss": loss_type,
        "label_smoothing": label_smoothing,
        "weight_power": weight_power,
        "effective_beta": effective_beta,
        "focal_gamma": focal_gamma,
        "use_weighted_sampler": use_weighted_sampler,
        "sampler_power": sampler_power,
        "use_advanced_aug": use_advanced_aug,
        "class_weights": [round(float(w), 6) for w in class_weights.detach().cpu()]
        if class_weights is not None
        else None,
        "head_epochs": head_epochs,
        "finetune_epochs": finetune_epochs,
        "unfreeze_blocks": unfreeze_blocks,
        "head_lr": head_lr,
        "finetune_head_lr": head_lr * 0.3,
        "backbone_lr": backbone_lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "initial_batch_size": effective_batch_size,
        "fallback_batch_size": fallback_batch_size,
        "grad_accum_steps": effective_accum,
        "num_workers": effective_workers,
        "pin_memory": device.type == "cuda",
        "fp16_amp": amp_enabled,
        "seed": seed,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }
    with open(artifacts_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    ram_start = get_ram_usage_stats()
    print(
        f"Device: {hw_info['device']} ({hw_info['device_name']}) | "
        f"CUDA: {hw_info['cuda_available']} ({hw_info['cuda_version']}) | "
        f"VRAM Free/Total: {hw_info['vram_free_mb']}/{hw_info['vram_total_mb']} MiB | "
        f"System RAM Avail: {ram_start['system_ram_avail_gb']}/{ram_start['system_ram_total_gb']} GB"
    )
    print(
        f"Batch size: {effective_batch_size} (fallback: {fallback_batch_size}) | "
        f"Grad accum: {effective_accum} (effective bs={effective_batch_size * effective_accum}) | "
        f"Workers: {effective_workers} | Pin memory: {device.type == 'cuda'} | "
        f"FP16 AMP: {amp_enabled}"
    )
    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    print(f"Class weights: {training_config['class_weights']}")

    def _make_loaders(bs: int, workers: int) -> tuple[DataLoader[Any], DataLoader[Any]]:
        pin = device.type == "cuda"
        use_persist = workers > 0
        sampler = (
            build_weighted_sampler(
                train_dataset.labels, num_classes=NUM_CLASSES, power=sampler_power, seed=seed
            )
            if use_weighted_sampler
            else None
        )
        tr_loader = DataLoader(
            train_dataset,
            batch_size=min(bs, max(1, len(train_dataset))),
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=workers,
            pin_memory=pin,
            persistent_workers=use_persist,
        )
        va_loader = DataLoader(
            val_dataset,
            batch_size=min(bs, max(1, len(val_dataset))),
            shuffle=False,
            num_workers=0 if workers == 0 else min(workers, 2),
            pin_memory=pin,
            persistent_workers=False,
        )
        return tr_loader, va_loader

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None
    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    oom_events = 0
    low_ram_stopped = False
    recovery_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_latest_recovery.pt")

    phases: list[tuple[str, int]] = []
    if head_epochs > 0:
        phases.append(("head_warmup", head_epochs))
    if finetune_epochs > 0:
        phases.append(("finetune", finetune_epochs))
    if not phases:
        raise ValueError("At least one of head_epochs or finetune_epochs must be > 0.")

    run_start_time = time.perf_counter()
    global_epoch = 0

    train_loader, val_loader = _make_loaders(effective_batch_size, effective_workers)
    loader_bs = effective_batch_size

    for phase_name, num_epochs in phases:
        if low_ram_stopped:
            break
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if phase_name == "head_warmup":
            freeze_backbone(model)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=head_lr,
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, num_epochs)
            )
        else:
            unfreeze_top_backbone_layers(model, num_blocks=unfreeze_blocks)
            head_params = [p for p in model.classifier.parameters() if p.requires_grad]
            backbone_params = [p for p in model.features.parameters() if p.requires_grad]
            param_groups = [{"params": head_params, "lr": head_lr * 0.3}]
            if backbone_params:
                param_groups.append({"params": backbone_params, "lr": backbone_lr})
            optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2
            )

        trainable, total = count_trainable_parameters(model)
        print(
            f"\n--- Phase: {phase_name} ({num_epochs} epoch(s)) | "
            f"Trainable params: {trainable:,}/{total:,} ---"
        )

        epochs_without_improve = 0
        for _ in range(num_epochs):
            ram_check = get_ram_usage_stats()
            if (
                ram_check["system_ram_avail_gb"] is not None
                and ram_check["system_ram_avail_gb"] < min_free_ram_gb
            ):
                low_ram_stopped = True
                print(
                    f"[SAFETY STOP] Available system RAM dropped to "
                    f"{ram_check['system_ram_avail_gb']:.2f} GB (< {min_free_ram_gb:.2f} GB). "
                    "Stopping safely to preserve system stability."
                )
                break

            global_epoch += 1
            epoch_start = time.perf_counter()
            while True:
                if loader_bs != effective_batch_size:
                    train_loader, val_loader = _make_loaders(effective_batch_size, effective_workers)
                    loader_bs = effective_batch_size
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                try:
                    train_metrics = _run_one_epoch(
                        model,
                        train_loader,
                        criterion,
                        device,
                        optimizer=optimizer,
                        scaler=scaler,
                        use_amp=amp_enabled,
                        grad_accum_steps=effective_accum,
                        max_batches=max_train_batches,
                    )
                    val_metrics = _run_one_epoch(
                        model,
                        val_loader,
                        criterion,
                        device,
                        optimizer=None,
                        scaler=None,
                        use_amp=amp_enabled,
                        grad_accum_steps=1,
                        max_batches=max_val_batches,
                    )
                    break
                except torch.cuda.OutOfMemoryError:
                    oom_events += 1
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    next_bs = (
                        fallback_batch_size
                        if effective_batch_size > fallback_batch_size
                        else max(2, effective_batch_size // 2)
                    )
                    if next_bs >= effective_batch_size and effective_batch_size <= 2:
                        raise
                    effective_batch_size = next_bs
                    effective_accum = min(4, effective_accum * 2)
                    print(
                        f"[OOM Recovery #{oom_events}] Reduced batch_size to {effective_batch_size}, "
                        f"grad_accum_steps to {effective_accum}; retrying epoch."
                    )

            epoch_sec = time.perf_counter() - epoch_start
            vram_stats = get_gpu_memory_stats(device)
            ram_stats = get_ram_usage_stats()

            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics["macro_f1"])
            else:
                scheduler.step()

            head_lr_curr = float(optimizer.param_groups[0]["lr"])
            backbone_lr_curr = (
                float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0
            )
            row = {
                "epoch": global_epoch,
                "phase": phase_name,
                "lr": head_lr_curr,
                "backbone_lr": backbone_lr_curr,
                "batch_size": effective_batch_size,
                "grad_accum_steps": effective_accum,
                "fp16_amp": amp_enabled,
                "epoch_duration_sec": round(epoch_sec, 2),
                "peak_vram_alloc_mb": vram_stats["peak_alloc_mb"],
                "peak_vram_reserved_mb": vram_stats["peak_reserved_mb"],
                "free_vram_mb": vram_stats["free_vram_mb"],
                "process_ram_mb": ram_stats["process_ram_mb"],
                "system_ram_used_gb": ram_stats["system_ram_used_gb"],
                "system_ram_avail_gb": ram_stats["system_ram_avail_gb"],
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_qwk": val_metrics["qwk"],
            }
            history.append(row)

            # Flush CSV incrementally every epoch so progress is preserved on disk
            pd.DataFrame(history).to_csv(artifacts_dir / "training_log.csv", index=False)

            print(
                f"Epoch {global_epoch:02d} [{phase_name}] ({epoch_sec:.1f}s) | "
                f"LR: {head_lr_curr:.2e}/{backbone_lr_curr:.2e} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} "
                f"F1: {train_metrics['macro_f1']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} "
                f"F1: {val_metrics['macro_f1']:.4f} | "
                f"VRAM: {vram_stats['peak_alloc_mb']:.0f}/{vram_stats['peak_reserved_mb']:.0f} MiB | "
                f"ProcRAM: {ram_stats['process_ram_mb']} MiB"
            )

            improved = (val_metrics["macro_f1"] > best_val_f1 + 1e-4) or (
                abs(val_metrics["macro_f1"] - best_val_f1) <= 1e-4
                and val_metrics["loss"] < best_val_loss
            )
            if improved:
                best_val_f1 = val_metrics["macro_f1"]
                best_val_loss = val_metrics["loss"]
                best_epoch = global_epoch
                epochs_without_improve = 0
                payload = _build_checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=best_epoch,
                    phase_name=phase_name,
                    best_val_macro_f1=best_val_f1,
                    val_metrics=val_metrics,
                    prep_config=prep_config,
                    training_config=training_config,
                    hw_info=hw_info,
                    seed=seed,
                )
                torch.save(payload, checkpoint_path)
                print(f"  -> Saved new best checkpoint to {checkpoint_path} (Val F1={best_val_f1:.4f})")
            else:
                epochs_without_improve += 1

            # Periodic recovery checkpoint every epoch
            if save_recovery:
                torch.save(
                    _build_checkpoint_payload(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=global_epoch,
                        phase_name=phase_name,
                        best_val_macro_f1=best_val_f1,
                        val_metrics=val_metrics,
                        prep_config=prep_config,
                        training_config=training_config,
                        hw_info=hw_info,
                        seed=seed,
                    ),
                    recovery_path,
                )

            if phase_name == "finetune" and epochs_without_improve >= patience:
                print(f"Early stopping triggered after {patience} epochs without improvement.")
                break

    if device.type == "cuda":
        torch.cuda.empty_cache()

    total_duration_sec = time.perf_counter() - run_start_time
    history_df = pd.DataFrame(history)
    if not history_df.empty:
        history_df.to_csv(artifacts_dir / "training_log.csv", index=False)
        _plot_all_training_curves(history_df, artifacts_dir)

    proc_ram_vals = (
        history_df["process_ram_mb"].dropna().tolist()
        if "process_ram_mb" in history_df.columns
        else []
    )
    sys_ram_used_vals = (
        history_df["system_ram_used_gb"].dropna().tolist()
        if "system_ram_used_gb" in history_df.columns
        else []
    )

    best_val_acc = (
        float(history_df.loc[history_df["epoch"] == best_epoch, "val_accuracy"].iloc[0])
        if best_epoch > 0 and not history_df.empty
        else 0.0
    )

    val_eval_summary: dict[str, Any] | None = None
    if checkpoint_path.exists():
        val_eval_summary = evaluate_validation_checkpoint(
            checkpoint_path=checkpoint_path,
            val_csv=val_csv,
            artifacts_dir=artifacts_dir,
            cache_dir=cache_dir,
            batch_size=max(8, effective_batch_size),
        )

    summary = {
        "hardware": hw_info,
        "training_config": training_config,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "epochs_completed": int(len(history_df)),
        "final_batch_size": effective_batch_size,
        "fallback_batch_size": fallback_batch_size,
        "grad_accum_steps": effective_accum,
        "num_workers": effective_workers,
        "pin_memory": device.type == "cuda",
        "fp16_amp": amp_enabled,
        "oom_events": oom_events,
        "low_ram_stopped": low_ram_stopped,
        "total_duration_sec": round(total_duration_sec, 2),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss,
        "val_eval": val_eval_summary,
        "max_peak_vram_alloc_mb": float(history_df["peak_vram_alloc_mb"].max())
        if not history_df.empty
        else 0.0,
        "max_peak_vram_reserved_mb": float(history_df["peak_vram_reserved_mb"].max())
        if not history_df.empty
        else 0.0,
        "peak_process_ram_mb": max(proc_ram_vals) if proc_ram_vals else None,
        "peak_system_ram_used_gb": max(sys_ram_used_vals) if sys_ram_used_vals else None,
        "checkpoint_path": str(checkpoint_path),
        "recovery_checkpoint_path": str(recovery_path) if save_recovery else None,
    }
    with open(artifacts_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on prepared DR splits.")
    parser.add_argument("--train-csv", type=Path, default=PROCESSED_DATA_DIR / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=PROCESSED_DATA_DIR / "val.csv")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pt")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--fallback-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true", help="Disable FP16 mixed precision.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing checkpoint file.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow CPU fallback if CUDA is unavailable.",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Square input resolution (e.g. 224 or 300).")
    parser.add_argument(
        "--loss-type",
        choices=("ce", "weighted_ce", "effective_ce", "focal"),
        default="weighted_ce",
    )
    parser.add_argument("--weight-power", type=float, default=0.75)
    parser.add_argument("--effective-beta", type=float, default=0.999)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--weighted-sampler", action="store_true")
    parser.add_argument("--sampler-power", type=float, default=0.5)
    parser.add_argument("--advanced-aug", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    """Entry point for training."""
    args = parse_args()
    train_pipeline(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        checkpoint_path=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        unfreeze_blocks=args.unfreeze_blocks,
        head_lr=args.head_lr,
        backbone_lr=args.backbone_lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        batch_size=args.batch_size,
        fallback_batch_size=args.fallback_batch_size,
        num_workers=args.num_workers,
        grad_accum_steps=args.grad_accum_steps,
        use_amp=(False if args.no_amp else None),
        seed=args.seed,
        pretrained=not args.no_pretrained,
        overwrite_checkpoint=args.overwrite,
        require_cuda=not args.allow_cpu,
        image_size=(args.image_size, args.image_size),
        loss_type=args.loss_type,
        weight_power=args.weight_power,
        effective_beta=args.effective_beta,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        use_weighted_sampler=args.weighted_sampler,
        sampler_power=args.sampler_power,
        use_advanced_aug=args.advanced_aug,
        cache_dir=args.cache_dir,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
