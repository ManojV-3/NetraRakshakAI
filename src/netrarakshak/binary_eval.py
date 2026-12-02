"""Dedicated binary DR (No DR vs DR 1-4) evaluation and threshold analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.netrarakshak.model import build_efficientnet_b0
from src.netrarakshak.preprocessing import PreprocessingConfig, RetinalFundusDataset


def derive_binary_labels(labels_5class: np.ndarray | list[int]) -> np.ndarray:
    """Map ICDR grades 0 -> 0 (No DR) and {1,2,3,4} -> 1 (DR)."""
    arr = np.asarray(labels_5class, dtype=np.int64).reshape(-1)
    return (arr > 0).astype(np.int64)


def compute_dr_probability_mass(probs_5class: np.ndarray) -> np.ndarray:
    """Compute P(DR) = P(1) + P(2) + P(3) + P(4) cleanly bounded in [0, 1]."""
    arr = np.asarray(probs_5class, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected (N, 5) probability array, got shape {arr.shape}.")
    return np.clip(arr[:, 1:5].sum(axis=1), 0.0, 1.0)


def compute_binary_metrics(
    y_true_bin: np.ndarray,
    dr_scores: np.ndarray,
    y_pred_bin: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate comprehensive binary sensitivity/specificity/AUC/FNR/FPR metrics."""
    y_true = np.asarray(y_true_bin, dtype=np.int64).reshape(-1)
    scores = np.asarray(dr_scores, dtype=np.float64).reshape(-1)
    if y_pred_bin is None:
        y_pred = (scores >= float(threshold)).astype(np.int64)
    else:
        y_pred = np.asarray(y_pred_bin, dtype=np.int64).reshape(-1)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0

    prec_arr, rec_arr, f1_arr, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    precision_dr = float(prec_arr[1])
    f1_dr = float(f1_arr[1])
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float((tp + tn) / max(len(y_true), 1))

    # Clinical screening F2 score (weights recall 4x more than precision)
    beta2 = 4.0
    f2_dr = (
        float((1.0 + beta2) * precision_dr * sensitivity / (beta2 * precision_dr + sensitivity))
        if (precision_dr + sensitivity) > 0
        else 0.0
    )

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, scores)) if has_both else None
    pr_auc = float(average_precision_score(y_true, scores)) if has_both else None

    return {
        "threshold": round(float(threshold), 4),
        "samples": int(len(y_true)),
        "support_no_dr": int(tn + fp),
        "support_dr": int(tp + fn),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision_dr, 4),
        "f1_score": round(f1_dr, 4),
        "f2_score": round(f2_dr, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def sweep_validation_thresholds(
    y_true_bin: np.ndarray,
    dr_scores: np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Sweep thresholds strictly on validation scores to quantify sensitivity vs specificity."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.85, 76), 4)

    rows = [compute_binary_metrics(y_true_bin, dr_scores, threshold=float(t)) for t in thresholds]
    best_bal = max(rows, key=lambda r: (r["balanced_accuracy"], r["sensitivity"]))
    best_f2 = max(rows, key=lambda r: (r["f2_score"], r["sensitivity"]))

    sens95 = [r for r in rows if r["sensitivity"] >= 0.95]
    best_sens95 = (
        max(sens95, key=lambda r: (r["specificity"], r["sensitivity"], -r["threshold"]))
        if sens95
        else max(rows, key=lambda r: (r["sensitivity"], r["specificity"]))
    )

    sens97 = [r for r in rows if r["sensitivity"] >= 0.97]
    best_sens97 = (
        max(sens97, key=lambda r: (r["specificity"], r["sensitivity"], -r["threshold"]))
        if sens97
        else max(rows, key=lambda r: (r["sensitivity"], r["specificity"]))
    )

    sample_grid = [
        compute_binary_metrics(y_true_bin, dr_scores, threshold=t)
        for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70)
    ]

    return {
        "best_balanced_accuracy": best_bal,
        "best_f2_score": best_f2,
        "target_sens_95_operating_point": best_sens95,
        "target_sens_97_operating_point": best_sens97,
        "reference_grid": sample_grid,
    }


@torch.no_grad()
def predict_dataset_probabilities(
    checkpoint_path: Path,
    manifest_csv: Path,
    cache_dir: Path | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference on a manifest and return (y_true_5, logits, probs)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    num_classes = int(ckpt.get("num_classes", 5))
    prep_cfg = PreprocessingConfig.from_dict(ckpt["preprocessing_config"])
    arch = str(ckpt.get("backbone", "efficientnet_b0")).lower()

    if arch == "efficientnet_b0":
        model = build_efficientnet_b0(num_classes=num_classes, pretrained=False).to(device)
    else:
        from src.netrarakshak.model import build_model_by_name
        model = build_model_by_name(arch=arch, num_classes=num_classes, pretrained=False).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = RetinalFundusDataset(
        manifest_csv=manifest_csv,
        config=prep_cfg,
        is_training=False,
        image_cache_dir=cache_dir,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        out = model(x)
        prob = torch.softmax(out, dim=1)
        all_logits.append(out.cpu().numpy())
        all_probs.append(prob.cpu().numpy())
        all_targets.append(y.numpy())

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_probs, axis=0),
    )
