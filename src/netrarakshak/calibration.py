"""Validation-only temperature scaling calibration and reliability threshold analysis.

Strictly uses data/processed/val.csv (never touches test.csv or modifies model weights).
Saves calibration artifacts separately under artifacts/calibration/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.netrarakshak.config import ARTIFACTS_DIR, DR_CLASSES, MODELS_DIR, NUM_CLASSES, PROCESSED_DATA_DIR
from src.netrarakshak.model import build_efficientnet_b0
from src.netrarakshak.preprocessing import PreprocessingConfig, RetinalFundusDataset

CALIBRATION_DIR: Path = ARTIFACTS_DIR / "calibration"


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute top-label Expected Calibration Error (ECE) over `n_bins` bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = max(1, len(targets))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        bin_acc = float(accuracies[mask].mean())
        bin_conf = float(confidences[mask].mean())
        ece += (float(mask.sum()) / total) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, targets: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    """Compute mean squared error between predicted probability vectors and one-hot labels."""
    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature_on_validation(
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    val_csv: Path = PROCESSED_DATA_DIR / "val.csv",
    output_path: Path = CALIBRATION_DIR / "baseline_temperature.json",
    checkpoint_key: str = "baseline",
    cache_dir: Path | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Fit scalar temperature T > 0 on validation logits only and save calibration JSON."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Validation CSV not found: {val_csv}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    prep_cfg = PreprocessingConfig.from_dict(ckpt["preprocessing_config"])
    val_ds = RetinalFundusDataset(val_csv, prep_cfg, is_training=False, image_cache_dir=cache_dir)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    model = build_efficientnet_b0(
        num_classes=int(ckpt.get("num_classes", NUM_CLASSES)), pretrained=False
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logits_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, targets in val_loader:
            logits = model(images.to(device))
            logits_list.append(logits.detach().cpu().float())
            targets_list.append(targets.detach().cpu().long())

    all_logits = torch.cat(logits_list, dim=0)
    all_targets = torch.cat(targets_list, dim=0)
    targets_np = all_targets.numpy()

    raw_probs = F.softmax(all_logits, dim=1).numpy()
    nll_before = float(F.cross_entropy(all_logits, all_targets).item())
    ece_before = compute_ece(raw_probs, targets_np, n_bins=n_bins)
    brier_before = compute_multiclass_brier(raw_probs, targets_np)

    log_temp = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=100)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.1, max=10.0)
        loss = F.cross_entropy(all_logits / temp, all_targets)
        loss.backward()
        return loss

    optimizer.step(_closure)
    temperature = float(torch.exp(log_temp).clamp(min=0.1, max=10.0).item())

    cal_logits = all_logits / temperature
    cal_probs = F.softmax(cal_logits, dim=1).numpy()
    nll_after = float(F.cross_entropy(cal_logits, all_targets).item())
    ece_after = compute_ece(cal_probs, targets_np, n_bins=n_bins)
    brier_after = compute_multiclass_brier(cal_probs, targets_np)

    # Validation confidence / entropy statistics for principled threshold selection
    max_cal = cal_probs.max(axis=1)
    sorted_cal = np.sort(cal_probs, axis=1)
    margins = sorted_cal[:, -1] - sorted_cal[:, -2]
    norm_ent = -np.sum(cal_probs * np.log(np.clip(cal_probs, 1e-12, 1.0)), axis=1) / np.log(NUM_CLASSES)
    correct_mask = cal_probs.argmax(axis=1) == targets_np

    val_class_counts = {
        f"{c}: {DR_CLASSES[c]}": int((targets_np == c).sum()) for c in range(NUM_CLASSES)
    }

    payload = {
        "checkpoint_key": checkpoint_key,
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "calibration_method": "temperature_scaling",
        "fitted_on": "data/processed/val.csv",
        "val_samples": int(len(targets_np)),
        "val_class_counts": val_class_counts,
        "temperature": round(temperature, 6),
        "n_bins": n_bins,
        "metrics": {
            "val_nll_before": round(nll_before, 6),
            "val_nll_after": round(nll_after, 6),
            "val_ece_before": round(ece_before, 6),
            "val_ece_after": round(ece_after, 6),
            "val_brier_before": round(brier_before, 6),
            "val_brier_after": round(brier_after, 6),
        },
        "validation_confidence_diagnostics": {
            "correct_mean_max_score": round(float(max_cal[correct_mask].mean()), 4),
            "incorrect_mean_max_score": round(float(max_cal[~correct_mask].mean()), 4),
            "correct_mean_margin": round(float(margins[correct_mask].mean()), 4),
            "incorrect_mean_margin": round(float(margins[~correct_mask].mean()), 4),
            "correct_mean_norm_entropy": round(float(norm_ent[correct_mask].mean()), 4),
            "incorrect_mean_norm_entropy": round(float(norm_ent[~correct_mask].mean()), 4),
            "minority_3_4_min_max_score": round(
                float(max_cal[(targets_np == 3) | (targets_np == 4)].min()), 4
            ),
            "minority_3_4_median_max_score": round(
                float(np.median(max_cal[(targets_np == 3) | (targets_np == 4)])), 4
            ),
            "minority_3_4_max_norm_entropy": round(
                float(norm_ent[(targets_np == 3) | (targets_np == 4)].max()), 4
            ),
        },
        "limitations": [
            "Scalar temperature scaling was fitted on 505 validation samples only; Severe NPDR (n=26) and Proliferative DR (n=40) have small validation sample sizes.",
            "Temperature scaling adjusts global softmax sharpness (NLL/ECE) without altering class rank order or fixing minority-class recall.",
            "Temperature-scaled scores remain statistical model outputs and are NOT calibrated probabilities of clinical correctness.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_calibration_params(calibration_path: Path) -> dict[str, Any] | None:
    """Load saved temperature-scaling calibration JSON if present."""
    if not calibration_path.exists():
        return None
    with open(calibration_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "temperature" not in data or float(data["temperature"]) <= 0.0:
        return None
    return data


def apply_temperature_scaling(probs_or_logits: np.ndarray, temperature: float, is_logits: bool = True) -> np.ndarray:
    """Apply scalar temperature scaling to logits (or log-probabilities)."""
    t = max(0.1, float(temperature))
    if is_logits:
        scaled = probs_or_logits / t
    else:
        scaled = np.log(np.clip(probs_or_logits, 1e-12, 1.0)) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit validation-only temperature scaling calibration.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pt")
    parser.add_argument("--checkpoint-key", type=str, default="baseline")
    parser.add_argument("--val-csv", type=Path, default=PROCESSED_DATA_DIR / "val.csv")
    parser.add_argument("--output", type=Path, default=CALIBRATION_DIR / "baseline_temperature.json")
    parser.add_argument("--cache-dir", type=Path, default=ARTIFACTS_DIR / "cache_224")
    args = parser.parse_args()

    res = fit_temperature_on_validation(
        checkpoint_path=args.checkpoint,
        val_csv=args.val_csv,
        output_path=args.output,
        checkpoint_key=args.checkpoint_key,
        cache_dir=(args.cache_dir if args.cache_dir.exists() else None),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
