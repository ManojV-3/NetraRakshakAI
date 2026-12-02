"""Controlled Phase 9 experiments for DR detection accuracy (train & val ONLY).

Strict leakage protection:
  - Uses ONLY data/processed/train.csv and data/processed/val.csv.
  - Never accesses data/processed/test.csv during training or threshold/model selection.
  - Never overwrites models/best_model.pt or existing experiment directories.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader

from src.netrarakshak.binary_eval import (
    compute_binary_metrics,
    compute_dr_probability_mass,
    derive_binary_labels,
    sweep_validation_thresholds,
)
from src.netrarakshak.config import ARTIFACTS_DIR, DEFAULT_SEED, DR_CLASSES, NUM_CLASSES, PROCESSED_DATA_DIR
from src.netrarakshak.model import (
    BinaryFocalWithLogitsLoss,
    build_loss_function,
    build_model_by_name,
    build_weighted_sampler,
    compute_class_weights,
    count_trainable_parameters,
    freeze_backbone,
    unfreeze_top_backbone_layers,
)
from src.netrarakshak.preprocessing import (
    PreprocessingConfig,
    RetinalFundusDataset,
    _apply_ben_graham_rgb,
    build_resized_image_cache,
    build_transforms,
)
from src.netrarakshak.train import set_seed

EXPERIMENTS_DIR: Path = ARTIFACTS_DIR / "experiments"


@dataclass
class BinaryExperimentSpec:
    exp_id: str
    description: str
    task: str  # "binary" or "multiclass"
    arch: str = "efficientnet_b0"
    image_size: int = 300
    fundus_preprocess: str = "square_crop"
    pos_weight: float = 1.35
    focal_gamma: float = 2.0
    use_weighted_sampler: bool = False
    head_epochs: int = 2
    finetune_epochs: int = 8
    unfreeze_blocks: int = 4
    head_lr: float = 1e-3
    backbone_lr: float = 1.5e-4
    batch_size: int = 8
    grad_accum_steps: int = 2
    patience: int = 4
    seed: int = DEFAULT_SEED


def _make_robust_augmentation(fundus_preprocess: str) -> dict[str, Any]:
    if fundus_preprocess == "ben_graham":
        jitter = {"brightness": 0.14, "contrast": 0.16, "saturation": 0.06, "hue": 0.01}
    else:
        jitter = {"brightness": 0.22, "contrast": 0.22, "saturation": 0.16, "hue": 0.04}
    return {
        "horizontal_flip_p": 0.5,
        "vertical_flip_p": 0.5,
        "rotation_degrees": 25,
        "color_jitter": jitter,
        "random_resized_crop": {
            "enabled": True,
            "scale": [0.85, 1.0],
            "ratio": [0.92, 1.08],
        },
    }


@torch.no_grad()
def _evaluate_model_on_val(
    model: nn.Module,
    val_loader: DataLoader[tuple[torch.Tensor, int]],
    task: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y5_list, score_list, pred5_list = [], [], []
    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        if task == "binary":
            probs = torch.sigmoid(logits.view(-1).float())
            score_list.append(probs.cpu().numpy())
            pred5_list.append((probs >= 0.5).long().cpu().numpy())
        else:
            probs = torch.softmax(logits.float(), dim=1)
            score_list.append(probs[:, 1:5].sum(dim=1).cpu().numpy())
            pred5_list.append(torch.argmax(probs, dim=1).cpu().numpy())
        y5_list.append(y.numpy())
    return (
        np.concatenate(y5_list),
        np.concatenate(score_list),
        np.concatenate(pred5_list),
    )


@torch.no_grad()
def _evaluate_domain_shift_val(
    model: nn.Module,
    val_df: pd.DataFrame,
    prep_cfg: PreprocessingConfig,
    raw_cache_dir: Path,
    task: str,
    device: torch.device,
) -> dict[str, Any]:
    """Measure binary DR stability when simulated camera shifts happen BEFORE preprocessing."""
    model.eval()
    tf = build_transforms(prep_cfg, is_training=False)
    imgs = [cv2.imread(str(raw_cache_dir / f"{r['sha256']}.png")) for _, r in val_df.iterrows()]
    ybins = derive_binary_labels(val_df["label"].to_numpy())
    w, h = prep_cfg.image_size
    results: dict[str, Any] = {}

    for shift in ("none", "cool_camera", "warm_camera", "low_contrast"):
        scores = []
        batch_tensors: list[torch.Tensor] = []
        for bgr in imgs:
            arr = bgr.astype(np.float32) / 255.0
            if shift == "cool_camera":
                arr[..., 0] = np.clip(arr[..., 0] * 1.18, 0.0, 1.0)
                arr[..., 2] = np.clip(arr[..., 2] * 0.86, 0.0, 1.0)
                arr = np.power(arr, 0.92)
            elif shift == "warm_camera":
                arr[..., 2] = np.clip(arr[..., 2] * 1.18, 0.0, 1.0)
                arr[..., 0] = np.clip(arr[..., 0] * 0.86, 0.0, 1.0)
                arr = np.power(arr, 1.08)
            elif shift == "low_contrast":
                arr = np.clip((arr - arr.mean()) * 0.72 + arr.mean() * 0.90, 0.0, 1.0)

            rgb_uint8 = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_BGR2RGB)
            if rgb_uint8.shape[1] != w or rgb_uint8.shape[0] != h:
                rgb_uint8 = cv2.resize(rgb_uint8, (w, h), interpolation=cv2.INTER_AREA)
            if prep_cfg.fundus_preprocess == "ben_graham":
                rgb_uint8 = _apply_ben_graham_rgb(rgb_uint8)
            batch_tensors.append(tf(Image.fromarray(rgb_uint8)))

        for start in range(0, len(batch_tensors), 32):
            bx = torch.stack(batch_tensors[start : start + 32]).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(bx)
            if task == "binary":
                p = torch.sigmoid(logits.view(-1).float()).cpu().numpy()
            else:
                p = torch.softmax(logits.float(), dim=1)[:, 1:5].sum(dim=1).cpu().numpy()
            scores.extend(p.tolist())

        results[shift] = compute_binary_metrics(ybins, np.asarray(scores), threshold=0.5)
    return results


def run_binary_experiment(
    spec: BinaryExperimentSpec,
    train_csv: Path,
    val_csv: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    exp_dir = EXPERIMENTS_DIR / spec.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / "checkpoint.pt"
    set_seed(spec.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prep_cfg = PreprocessingConfig(
        image_size=(spec.image_size, spec.image_size),
        fundus_preprocess=spec.fundus_preprocess,
        train_augmentation=_make_robust_augmentation(spec.fundus_preprocess),
    )

    train_ds = RetinalFundusDataset(train_csv, prep_cfg, is_training=True, image_cache_dir=cache_dir)
    val_ds = RetinalFundusDataset(val_csv, prep_cfg, is_training=False, image_cache_dir=cache_dir)
    val_df = pd.read_csv(val_csv)

    if spec.use_weighted_sampler:
        sampler = build_weighted_sampler(train_ds.labels, num_classes=NUM_CLASSES, power=0.5, seed=spec.seed)
        train_loader = DataLoader(train_ds, batch_size=spec.batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=spec.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)

    num_out = 1 if spec.task == "binary" else NUM_CLASSES
    model = build_model_by_name(spec.arch, num_classes=num_out, pretrained=True, dropout=0.25).to(device)

    if spec.task == "binary":
        criterion: nn.Module = BinaryFocalWithLogitsLoss(
            gamma=spec.focal_gamma, pos_weight=spec.pos_weight
        ).to(device)
    else:
        cw = compute_class_weights(train_ds.labels, num_classes=NUM_CLASSES, power=0.65).to(device)
        criterion = build_loss_function(
            class_weights=cw, label_smoothing=0.05, loss_type="focal", focal_gamma=1.75
        ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_sel_score = -1.0
    best_epoch = -1
    best_val_metrics: dict[str, Any] = {}
    epochs_without_improve = 0
    history: list[dict[str, Any]] = []
    start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_epochs = spec.head_epochs + spec.finetune_epochs
    print(f"\n=== Training {spec.exp_id} ({spec.arch}, {spec.image_size}px, {spec.fundus_preprocess}, {spec.task}) ===", flush=True)

    for epoch in range(1, total_epochs + 1):
        phase = "head_warmup" if epoch <= spec.head_epochs else "finetune"
        if epoch == 1:
            freeze_backbone(model)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=spec.head_lr,
                weight_decay=1e-4,
            )
            scheduler = None
        elif epoch == spec.head_epochs + 1:
            unfreeze_top_backbone_layers(model, num_blocks=spec.unfreeze_blocks)
            optimizer = torch.optim.AdamW(
                [
                    {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": spec.backbone_lr},
                    {"params": list(model.classifier.parameters()), "lr": spec.head_lr * 0.4},
                ],
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, spec.finetune_epochs), eta_min=1e-6
            )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, (bx, by) in enumerate(train_loader, start=1):
            bx = bx.to(device, non_blocking=True)
            targets = ((by > 0).float() if spec.task == "binary" else by.long()).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, targets) / float(spec.grad_accum_steps)
            scaler.scale(loss).backward()
            if step % spec.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.item()) * float(spec.grad_accum_steps)
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        y5_val, val_scores, val_preds = _evaluate_model_on_val(model, val_loader, spec.task, device)
        ybin_val = derive_binary_labels(y5_val)
        bin_met = compute_binary_metrics(ybin_val, val_scores, threshold=0.5)

        if spec.task == "binary":
            roc = float(bin_met["roc_auc"] or 0.0)
            sel_score = 0.55 * roc + 0.45 * float(bin_met["f2_score"])
            extra = f"AUC={roc:.4f} Sens={bin_met['sensitivity']:.4f} Spec={bin_met['specificity']:.4f} F2={bin_met['f2_score']:.4f}"
        else:
            macro_f1 = float(f1_score(y5_val, val_preds, average="macro", zero_division=0))
            qwk = float(cohen_kappa_score(y5_val, val_preds, weights="quadratic"))
            sel_score = 0.70 * macro_f1 + 0.30 * float(bin_met["roc_auc"] or 0.0)
            extra = f"MacroF1={macro_f1:.4f} QWK={qwk:.4f} BinAUC={bin_met['roc_auc']:.4f} BinSens={bin_met['sensitivity']:.4f}"

        train_loss = running_loss / max(n_batches, 1)
        history.append({"epoch": epoch, "phase": phase, "train_loss": round(train_loss, 4), "binary": bin_met, "sel_score": round(sel_score, 5)})
        print(f"  Ep {epoch:02d}/{total_epochs} [{phase:11s}] Loss={train_loss:.4f} | {extra} | Sel={sel_score:.4f}", flush=True)

        if sel_score > best_sel_score:
            best_sel_score = sel_score
            best_epoch = epoch
            best_val_metrics = {
                "binary_at_0_5": bin_met,
                "selection_score": round(sel_score, 5),
                **({"macro_f1": round(macro_f1, 4), "qwk": round(qwk, 4)} if spec.task == "multiclass" else {}),
            }
            epochs_without_improve = 0
            torch.save(
                {
                    "task": spec.task,
                    "backbone": spec.arch,
                    "num_classes": num_out,
                    "class_names": ({0: "No DR", 1: "DR"} if spec.task == "binary" else DR_CLASSES),
                    "epoch": epoch,
                    "phase": phase,
                    "preprocessing_config": prep_cfg.to_dict(),
                    "val_metrics": best_val_metrics,
                    "model_state_dict": model.state_dict(),
                    "seed": spec.seed,
                },
                ckpt_path,
            )
        elif phase == "finetune":
            epochs_without_improve += 1
            if epochs_without_improve >= spec.patience:
                print(f"  Early stopping triggered at epoch {epoch} (best={best_epoch}).", flush=True)
                break

    duration = round(time.time() - start_time, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    # Reload best checkpoint to compute full val threshold sweep & camera domain-shift benchmark
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    y5_val, best_val_scores, _ = _evaluate_model_on_val(model, val_loader, spec.task, device)
    ybin_val = derive_binary_labels(y5_val)
    sweep = sweep_validation_thresholds(ybin_val, best_val_scores)
    domain_shift = _evaluate_domain_shift_val(
        model, val_df, prep_cfg, ARTIFACTS_DIR / "cache_sqcrop_300", spec.task, device
    )

    val_summary = {
        "exp_id": spec.exp_id,
        "description": spec.description,
        "spec": asdict(spec),
        "best_epoch": best_epoch,
        "duration_sec": duration,
        "peak_vram_mb": peak_vram,
        "best_val_metrics": best_val_metrics,
        "threshold_sweep": sweep,
        "domain_shift_val": domain_shift,
        "history": history,
    }
    (exp_dir / "config.json").write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")
    (exp_dir / "validation_binary_eval.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

    # Save threshold sweep inside checkpoint metadata cleanly too
    best_ckpt["val_threshold_sweep"] = {
        "best_balanced_accuracy": sweep["best_balanced_accuracy"],
        "best_f2_score": sweep["best_f2_score"],
        "target_sens_95_operating_point": sweep["target_sens_95_operating_point"],
        "target_sens_97_operating_point": sweep["target_sens_97_operating_point"],
    }
    torch.save(best_ckpt, ckpt_path)

    del model, optimizer, scaler, train_ds, val_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return val_summary


def _build_fast_caches(train_csv: Path, val_csv: Path, cache_sq: Path, cache_bg: Path) -> None:
    """Build square_crop cache (parallel for remaining files), then derive ben_graham directly."""
    from concurrent.futures import ThreadPoolExecutor
    from src.netrarakshak.preprocessing import load_and_resize_rgb

    cache_sq.mkdir(parents=True, exist_ok=True)
    cache_bg.mkdir(parents=True, exist_ok=True)

    todo: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for csv_p in (train_csv, val_csv):
        df = pd.read_csv(csv_p)
        for _, r in df.iterrows():
            sha = str(r["sha256"])
            if sha in seen:
                continue
            seen.add(sha)
            out_p = cache_sq / f"{sha}.png"
            if not out_p.exists():
                todo.append((str(r["image_path"]), out_p))

    def _worker_sq(item: tuple[str, Path]) -> None:
        src_p, dst_p = item
        if not dst_p.exists():
            img = load_and_resize_rgb(src_p, (300, 300), fundus_preprocess="square_crop")
            img.save(dst_p, format="PNG")

    if todo:
        print(f"  Caching remaining {len(todo)} square_crop images (4 threads)...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_worker_sq, todo))

    bg_todo = []
    for sha in seen:
        bg_out = cache_bg / f"{sha}.png"
        if not bg_out.exists():
            bg_todo.append((cache_sq / f"{sha}.png", bg_out))

    def _worker_bg(item: tuple[Path, Path]) -> None:
        sq_p, bg_p = item
        bgr = cv2.imread(str(sq_p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(_apply_ben_graham_rgb(rgb)).save(bg_p, format="PNG")

    if bg_todo:
        print(f"  Deriving {len(bg_todo)} ben_graham images from square_crop cache...", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(_worker_bg, bg_todo))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled Phase 9 DR detection experiments.")
    parser.add_argument("--train-csv", type=Path, default=PROCESSED_DATA_DIR / "train.csv")
    parser.add_argument("--val-csv", type=Path, default=PROCESSED_DATA_DIR / "val.csv")
    args = parser.parse_args()

    cache_sq = ARTIFACTS_DIR / "cache_sqcrop_300"
    cache_bg = ARTIFACTS_DIR / "cache_graham_300"
    print("Building train+val caches for square_crop (300) and ben_graham (300)...", flush=True)
    _build_fast_caches(args.train_csv, args.val_csv, cache_sq, cache_bg)

    specs = [
        (
            BinaryExperimentSpec(
                exp_id="phase9_bin_effb0_sqcrop_300",
                description="Dedicated Binary DR (EfficientNet-B0, 300x300, square_crop, BinaryFocal pos_weight=1.35)",
                task="binary",
                arch="efficientnet_b0",
                image_size=300,
                fundus_preprocess="square_crop",
                batch_size=8,
                grad_accum_steps=2,
            ),
            cache_sq,
        ),
        (
            BinaryExperimentSpec(
                exp_id="phase9_bin_effb0_graham_300",
                description="Dedicated Binary DR (EfficientNet-B0, 300x300, ben_graham illumination normalization)",
                task="binary",
                arch="efficientnet_b0",
                image_size=300,
                fundus_preprocess="ben_graham",
                batch_size=8,
                grad_accum_steps=2,
            ),
            cache_bg,
        ),
        (
            BinaryExperimentSpec(
                exp_id="phase9_bin_effb2_sqcrop_300",
                description="Dedicated Binary DR (EfficientNet-B2, 300x300, square_crop, BinaryFocal pos_weight=1.35)",
                task="binary",
                arch="efficientnet_b2",
                image_size=300,
                fundus_preprocess="square_crop",
                batch_size=6,
                grad_accum_steps=3,
            ),
            cache_sq,
        ),
        (
            BinaryExperimentSpec(
                exp_id="phase9_bin_effb2_graham_300",
                description="Dedicated Binary DR (EfficientNet-B2, 300x300, ben_graham illumination normalization)",
                task="binary",
                arch="efficientnet_b2",
                image_size=300,
                fundus_preprocess="ben_graham",
                batch_size=6,
                grad_accum_steps=3,
            ),
            cache_bg,
        ),
        (
            BinaryExperimentSpec(
                exp_id="phase9_bin_effb3_sqcrop_300",
                description="Dedicated Binary DR (EfficientNet-B3, 300x300, square_crop, BinaryFocal pos_weight=1.35)",
                task="binary",
                arch="efficientnet_b3",
                image_size=300,
                fundus_preprocess="square_crop",
                batch_size=4,
                grad_accum_steps=4,
            ),
            cache_sq,
        ),
        (
            BinaryExperimentSpec(
                exp_id="phase9_multi_effb2_sqcrop_300",
                description="5-Class Grading + DR Mass (EfficientNet-B2, 300x300, square_crop, Focal Loss)",
                task="multiclass",
                arch="efficientnet_b2",
                image_size=300,
                fundus_preprocess="square_crop",
                use_weighted_sampler=True,
                batch_size=6,
                grad_accum_steps=3,
            ),
            cache_sq,
        ),
    ]

    all_summaries = []
    for spec, cdir in specs:
        all_summaries.append(run_binary_experiment(spec, args.train_csv, args.val_csv, cdir))

    # Print and save concise comparison table strictly from val.csv
    comp_rows = []
    for s in all_summaries:
        b = s["best_val_metrics"]["binary_at_0_5"]
        warm = s["domain_shift_val"]["warm_camera"]
        s95 = s["threshold_sweep"]["target_sens_95_operating_point"]
        comp_rows.append({
            "exp_id": s["exp_id"],
            "arch": s["spec"]["arch"],
            "prep": s["spec"]["fundus_preprocess"],
            "task": s["spec"]["task"],
            "best_epoch": s["best_epoch"],
            "val_sens_05": b["sensitivity"],
            "val_spec_05": b["specificity"],
            "val_bal_05": b["balanced_accuracy"],
            "val_auc": b["roc_auc"],
            "val_pr_auc": b["pr_auc"],
            "val_fn_05": b["fn"],
            "val_fp_05": b["fp"],
            "warm_shift_bal": warm["balanced_accuracy"],
            "warm_shift_spec": warm["specificity"],
            "sens95_thr": s95["threshold"],
            "sens95_spec": s95["specificity"],
            "peak_vram_mb": s["peak_vram_mb"],
            "duration_sec": s["duration_sec"],
        })

    comp_df = pd.DataFrame(comp_rows)
    out_json = EXPERIMENTS_DIR / "phase9_val_comparison.json"
    out_csv = EXPERIMENTS_DIR / "phase9_val_comparison.csv"
    out_json.write_text(json.dumps({"rows": comp_rows}, indent=2), encoding="utf-8")
    comp_df.to_csv(out_csv, index=False)
    print("\n=== Phase 9 Validation Comparison ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
