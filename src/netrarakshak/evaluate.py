"""Independent held-out test set evaluation for NetraRakshak AI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import cv2

from src.netrarakshak.config import (
    AI_SCREENING_DISCLAIMER,
    ARTIFACTS_DIR,
    DR_CLASSES,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    VALID_LABELS,
)

EVALUATION_DIR: Path = ARTIFACTS_DIR / "evaluation"

_mpl_dir = ARTIFACTS_DIR / ".mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.netrarakshak.model import build_efficientnet_b0
from src.netrarakshak.preprocessing import PreprocessingConfig, RetinalFundusDataset


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_labels: list[str],
    output_path: Path,
    normalized: bool = False,
) -> None:
    """Render 5x5 confusion matrix heatmap (raw counts or row-normalized)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(cm.astype(np.float64), np.where(row_sums == 0, 1, row_sums))
        title = "Held-Out Test Confusion Matrix (Row-Normalized)"
    else:
        matrix = cm.astype(np.float64)
        title = "Held-Out Test Confusion Matrix (Sample Counts)"

    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=(1.0 if normalized else None))
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_labels)),
        yticks=np.arange(len(class_labels)),
        xticklabels=class_labels,
        yticklabels=class_labels,
        title=title,
        ylabel="Actual Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = f"{matrix[i, j]:.2f}\n({int(cm[i, j])})" if normalized else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=9 if normalized else 10,
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_per_class_metrics(
    per_class: dict[str, dict[str, Any]], output_path: Path
) -> None:
    """Render grouped bar chart of per-class precision, recall, and F1-score."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classes = list(VALID_LABELS)
    labels = [f"{c}: {DR_CLASSES[c]}\n(n={per_class[str(c)]['support']})" for c in classes]
    precisions = [per_class[str(c)]["precision"] for c in classes]
    recalls = [per_class[str(c)]["recall"] for c in classes]
    f1s = [per_class[str(c)]["f1_score"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - width, precisions, width=width, label="Precision")
    ax.bar(x, recalls, width=width, label="Recall")
    ax.bar(x + width, f1s, width=width, label="F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision, Recall, and F1-Score (Held-Out Test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for offset, vals in ((-width, precisions), (0.0, recalls), (width, f1s)):
        for xi, v in zip(x + offset, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_roc_and_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_path: Path,
    pr_path: Path,
) -> dict[str, Any]:
    """Compute and plot one-vs-rest ROC and Precision-Recall curves where valid."""
    roc_path.parent.mkdir(parents=True, exist_ok=True)
    y_bin = label_binarize(y_true, classes=list(VALID_LABELS))

    per_class_roc_auc: dict[str, float | None] = {}
    per_class_ap: dict[str, float | None] = {}
    valid_roc_scores: list[float] = []
    valid_ap_scores: list[float] = []
    skipped_notes: list[str] = []

    fig_roc, ax_roc = plt.subplots(figsize=(7.5, 6.0))
    fig_pr, ax_pr = plt.subplots(figsize=(7.5, 6.0))

    for idx, c in enumerate(VALID_LABELS):
        positives = int(y_bin[:, idx].sum())
        negatives = int(len(y_true) - positives)
        label_name = f"{c}: {DR_CLASSES[c]}"
        if positives == 0 or negatives == 0:
            per_class_roc_auc[str(c)] = None
            per_class_ap[str(c)] = None
            skipped_notes.append(
                f"Class {label_name} has {positives} positive / {negatives} negative test sample(s); "
                "ROC-AUC / AP undefined."
            )
            continue

        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
        auc_val = float(roc_auc_score(y_bin[:, idx], y_prob[:, idx]))
        per_class_roc_auc[str(c)] = auc_val
        valid_roc_scores.append(auc_val)
        ax_roc.plot(fpr, tpr, lw=1.8, label=f"{label_name} (AUC = {auc_val:.3f})")

        prec_curve, rec_curve, _ = precision_recall_curve(y_bin[:, idx], y_prob[:, idx])
        ap_val = float(average_precision_score(y_bin[:, idx], y_prob[:, idx]))
        per_class_ap[str(c)] = ap_val
        valid_ap_scores.append(ap_val)
        ax_pr.plot(rec_curve, prec_curve, lw=1.8, label=f"{label_name} (AP = {ap_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, label="Random Chance")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("One-vs-Rest ROC Curves (Held-Out Test)")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(alpha=0.3)
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=150)
    plt.close(fig_roc)

    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("One-vs-Rest Precision-Recall Curves (Held-Out Test)")
    ax_pr.legend(loc="best", fontsize=8.5)
    ax_pr.grid(alpha=0.3)
    fig_pr.tight_layout()
    fig_pr.savefig(pr_path, dpi=150)
    plt.close(fig_pr)

    macro_roc_auc = float(np.mean(valid_roc_scores)) if len(valid_roc_scores) == NUM_CLASSES else None
    macro_ap = float(np.mean(valid_ap_scores)) if len(valid_ap_scores) == NUM_CLASSES else None
    return {
        "macro_roc_auc_ovr": macro_roc_auc,
        "per_class_roc_auc_ovr": per_class_roc_auc,
        "macro_average_precision": macro_ap,
        "per_class_average_precision": per_class_ap,
        "notes": skipped_notes,
    }


def _plot_confidence_distribution(
    predictions_df: pd.DataFrame, output_path: Path
) -> dict[str, Any]:
    """Plot softmax max-score distribution for correct vs misclassified predictions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct_scores = predictions_df.loc[predictions_df["correct"], "confidence"].to_numpy()
    wrong_scores = predictions_df.loc[~predictions_df["correct"], "confidence"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bins = np.linspace(0.0, 1.0, 21)
    if correct_scores.size > 0:
        ax.hist(
            correct_scores,
            bins=bins,
            alpha=0.65,
            label=f"Correct (n={len(correct_scores)}, mean={correct_scores.mean():.3f})",
        )
    if wrong_scores.size > 0:
        ax.hist(
            wrong_scores,
            bins=bins,
            alpha=0.65,
            label=f"Misclassified (n={len(wrong_scores)}, mean={wrong_scores.mean():.3f})",
        )
    ax.set_xlabel("Uncalibrated Softmax Confidence (Max Class Score)")
    ax.set_ylabel("Image Count")
    ax.set_title("Softmax Confidence Distribution (Not Calibrated Clinical Probability)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return {
        "note": "Softmax confidence scores are uncalibrated model scores, not calibrated probabilities of clinical correctness.",
        "overall_mean": float(predictions_df["confidence"].mean()),
        "overall_median": float(predictions_df["confidence"].median()),
        "correct_mean": float(correct_scores.mean()) if correct_scores.size else None,
        "misclassified_mean": float(wrong_scores.mean()) if wrong_scores.size else None,
    }


def _plot_visual_gallery(
    predictions_df: pd.DataFrame, output_path: Path, max_per_group: int = 4
) -> None:
    """Create a read-only visual gallery of representative correct and misclassified images."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct_df = predictions_df[predictions_df["correct"]].sort_values(
        by="confidence", ascending=False
    )
    wrong_df = predictions_df[~predictions_df["correct"]].sort_values(
        by="confidence", ascending=False
    )

    samples_correct = correct_df.head(max_per_group)
    samples_wrong = wrong_df.head(max_per_group)
    cols = max(len(samples_correct), len(samples_wrong), 1)

    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.8))
    if cols == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for row_idx, (row_title, subset) in enumerate(
        (("Correctly Classified", samples_correct), ("Misclassified (Highest Confidence)", samples_wrong))
    ):
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(subset):
                continue
            item = subset.iloc[col_idx]
            bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                ax.imshow(rgb)
            prefix = f"{row_title}\n" if col_idx == 0 else ""
            ax.set_title(
                f"{prefix}{item['image_filename']}\n"
                f"True: {item['actual_class']} ({item['actual_label']})\n"
                f"Pred: {item['predicted_class']} ({item['predicted_label']}) [{item['confidence']:.2f}]",
                fontsize=8.2,
                color=("green" if item["correct"] else "crimson"),
            )

    fig.suptitle(
        "Representative Held-Out Test Predictions (Read-Only Visualization)",
        fontsize=11,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _find_top_confusions(cm: np.ndarray, top_k: int = 8) -> list[dict[str, Any]]:
    """List the most frequent off-diagonal actual -> predicted confusion pairs."""
    pairs: list[dict[str, Any]] = []
    for actual_idx in VALID_LABELS:
        row_total = int(cm[actual_idx].sum())
        for pred_idx in VALID_LABELS:
            if actual_idx == pred_idx:
                continue
            count = int(cm[actual_idx, pred_idx])
            if count > 0:
                pairs.append(
                    {
                        "actual_class": actual_idx,
                        "actual_label": DR_CLASSES[actual_idx],
                        "predicted_class": pred_idx,
                        "predicted_label": DR_CLASSES[pred_idx],
                        "count": count,
                        "fraction_of_actual": round(count / max(1, row_total), 4),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def _write_evaluation_markdown(
    summary: dict[str, Any],
    training_summary: dict[str, Any] | None,
    output_path: Path,
) -> None:
    """Write a comprehensive human-readable evaluation report."""
    lines: list[str] = [
        "# NetraRakshak AI — Phase 4 Independent Held-Out Test Evaluation",
        "",
        f"> **Disclaimer:** {AI_SCREENING_DISCLAIMER}",
        "",
        "## Evaluation Setup",
        "",
        f"- **Checkpoint evaluated:** `{summary['checkpoint_path']}` (Epoch `{summary['checkpoint_epoch']}`, phase `{summary['checkpoint_phase']}`)",
        f"- **Test manifest:** `{summary['test_csv_path']}`",
        f"- **Device:** `{summary['device']}` (`{summary['device_name']}`)",
        f"- **Expected / Evaluated samples:** `{summary['test_samples']}` valid, `{summary['missing_images']}` missing, `{summary['corrupted_images']}` corrupted",
        "",
        "## Overall Test Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Accuracy | `{summary['accuracy']:.4f}` |",
        f"| Balanced Accuracy | `{summary['balanced_accuracy']:.4f}` |",
        f"| Macro Precision | `{summary['macro_precision']:.4f}` |",
        f"| Macro Recall | `{summary['macro_recall']:.4f}` |",
        f"| Macro F1-Score | `{summary['macro_f1']:.4f}` |",
        f"| Weighted F1-Score | `{summary['weighted_f1']:.4f}` |",
        f"| Quadratic Weighted Kappa | `{summary['quadratic_weighted_kappa']:.4f}` |",
        f"| Macro ROC-AUC (OvR) | `{summary['roc_and_pr']['macro_roc_auc_ovr']}` |",
        "",
        "## Per-Class Performance",
        "",
        "| Class | Label | Support | Correct | Incorrect | Precision | Recall | F1-Score | ROC-AUC | PR-AP |",
        "| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in VALID_LABELS:
        k = str(c)
        pc = summary["per_class"][k]
        auc_v = summary["roc_and_pr"]["per_class_roc_auc_ovr"][k]
        ap_v = summary["roc_and_pr"]["per_class_average_precision"][k]
        auc_s = f"{auc_v:.4f}" if auc_v is not None else "N/A"
        ap_s = f"{ap_v:.4f}" if ap_v is not None else "N/A"
        lines.append(
            f"| `{c}` | {pc['class_name']} | {pc['support']} | {pc['correct_predictions']} | "
            f"{pc['incorrect_predictions']} | {pc['precision']:.4f} | {pc['recall']:.4f} | "
            f"{pc['f1_score']:.4f} | {auc_s} | {ap_s} |"
        )

    if training_summary is not None:
        val_acc = float(training_summary.get("best_val_accuracy", 0.0))
        val_f1 = float(training_summary.get("best_val_macro_f1", 0.0))
        lines.extend(
            [
                "",
                "## Validation vs. Held-Out Test Comparison",
                "",
                f"- **Validation (Epoch {training_summary.get('best_epoch')}, n={training_summary.get('val_samples')}):** Accuracy `{val_acc:.4f}`, Macro-F1 `{val_f1:.4f}`",
                f"- **Held-Out Test (n={summary['test_samples']}):** Accuracy `{summary['accuracy']:.4f}` (delta `{summary['accuracy'] - val_acc:+.4f}`), Macro-F1 `{summary['macro_f1']:.4f}` (delta `{summary['macro_f1'] - val_f1:+.4f}`)",
            ]
        )

    lines.extend(["", "## Most Frequent Confusion Pairs", ""])
    for pair in summary["top_confusions"]:
        lines.append(
            f"- Actual `{pair['actual_class']} ({pair['actual_label']})` → "
            f"Predicted `{pair['predicted_class']} ({pair['predicted_label']})`: "
            f"`{pair['count']}` image(s) ({pair['fraction_of_actual'] * 100:.1f}% of actual class)"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def evaluate_on_test_set(
    test_csv: Path = PROCESSED_DATA_DIR / "test.csv",
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    artifacts_dir: Path = EVALUATION_DIR,
    batch_size: int = 16,
    training_summary_path: Path | None = ARTIFACTS_DIR / "training_summary.json",
) -> dict[str, Any]:
    """Evaluate a trained checkpoint strictly on the held-out labelled test split."""
    if not test_csv.exists():
        raise FileNotFoundError(f"Held-out test manifest not found at {test_csv}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found at {checkpoint_path}")

    test_df = pd.read_csv(test_csv)
    if "label" not in test_df.columns or "image_path" not in test_df.columns:
        raise ValueError(
            f"Test manifest {test_csv} must contain ground-truth 'label' and 'image_path' columns. "
            "Do not pass Kaggle's unlabelled test.csv."
        )

    missing_files: list[str] = []
    corrupted_files: list[str] = []
    for raw_path in test_df["image_path"].astype(str):
        p = Path(raw_path)
        if not p.exists():
            missing_files.append(raw_path)
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            corrupted_files.append(raw_path)

    if missing_files or corrupted_files:
        raise RuntimeError(
            f"Held-out test split integrity check failed: "
            f"{len(missing_files)} missing, {len(corrupted_files)} corrupted."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    prep_config = PreprocessingConfig.from_dict(checkpoint["preprocessing_config"])
    test_dataset = RetinalFundusDataset(test_df, prep_config, is_training=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=min(batch_size, max(1, len(test_dataset))),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_efficientnet_b0(
        num_classes=int(checkpoint.get("num_classes", NUM_CLASSES)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds: list[int] = []
    all_targets: list[int] = []
    all_probs: list[list[float]] = []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.tolist())
            all_probs.extend(probs.cpu().tolist())

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.asarray(all_probs, dtype=np.float64)

    labels = list(VALID_LABELS)
    target_names = [f"{c}: {DR_CLASSES[c]}" for c in labels]

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    qwk = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(artifacts_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    pd.DataFrame(report_dict).transpose().to_csv(artifacts_dir / "classification_report.csv")

    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    cm_df.to_csv(artifacts_dir / "confusion_matrix.csv")
    _plot_confusion_matrix(cm, target_names, artifacts_dir / "confusion_matrix.png", normalized=False)
    _plot_confusion_matrix(
        cm, target_names, artifacts_dir / "confusion_matrix_normalized.png", normalized=True
    )

    per_class = {
        str(c): {
            "class_name": DR_CLASSES[c],
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
            "correct_predictions": int(cm[idx, idx]),
            "incorrect_predictions": int(support[idx] - cm[idx, idx]),
        }
        for idx, c in enumerate(labels)
    }

    _plot_per_class_metrics(per_class, artifacts_dir / "per_class_metrics.png")
    roc_pr_summary = _plot_roc_and_pr_curves(
        y_true,
        y_prob,
        artifacts_dir / "roc_curve.png",
        artifacts_dir / "precision_recall_curve.png",
    )

    pred_rows: list[dict[str, Any]] = []
    for idx in range(len(test_df)):
        row_meta = test_df.iloc[idx]
        img_path = Path(str(row_meta["image_path"]))
        probs_row = y_prob[idx]
        actual_c = int(y_true[idx])
        pred_c = int(y_pred[idx])
        pred_rows.append(
            {
                "image_filename": img_path.name,
                "image_id": str(row_meta.get("image_id", img_path.stem)),
                "image_path": str(img_path),
                "actual_class": actual_c,
                "actual_label": DR_CLASSES[actual_c],
                "predicted_class": pred_c,
                "predicted_label": DR_CLASSES[pred_c],
                "confidence": float(probs_row[pred_c]),
                "prob_0_no_dr": float(probs_row[0]),
                "prob_1_mild_npdr": float(probs_row[1]),
                "prob_2_moderate_npdr": float(probs_row[2]),
                "prob_3_severe_npdr": float(probs_row[3]),
                "prob_4_proliferative_dr": float(probs_row[4]),
                "correct": bool(actual_c == pred_c),
            }
        )

    predictions_df = pd.DataFrame(pred_rows)
    predictions_df.to_csv(artifacts_dir / "predictions_test.csv", index=False)

    misclassified_df = predictions_df[~predictions_df["correct"]].sort_values(
        by="confidence", ascending=False
    )
    misclassified_df.to_csv(artifacts_dir / "misclassified_images.csv", index=False)

    confidence_summary = _plot_confidence_distribution(
        predictions_df, artifacts_dir / "confidence_distribution.png"
    )
    _plot_visual_gallery(predictions_df, artifacts_dir / "visual_gallery.png")

    top_confusions = _find_top_confusions(cm)

    training_summary: dict[str, Any] | None = None
    if training_summary_path is not None and training_summary_path.exists():
        with open(training_summary_path, "r", encoding="utf-8") as f:
            training_summary = json.load(f)

    summary = {
        "disclaimer": AI_SCREENING_DISCLAIMER,
        "test_csv_path": str(test_csv),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_phase": str(checkpoint.get("phase", "unknown")),
        "device": str(device),
        "device_name": device_name,
        "test_samples": int(len(y_true)),
        "missing_images": len(missing_files),
        "corrupted_images": len(corrupted_files),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": weighted_f1,
        "quadratic_weighted_kappa": qwk,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions,
        "roc_and_pr": roc_pr_summary,
        "confidence_summary": confidence_summary,
        "misclassified_count": int(len(misclassified_df)),
    }
    with open(artifacts_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _write_evaluation_markdown(summary, training_summary, artifacts_dir / "evaluation_details.md")

    print("=== NetraRakshak AI — Held-Out Test Evaluation ===")
    print(f"Device: {device} ({device_name}) | Checkpoint: {checkpoint_path} (Epoch {summary['checkpoint_epoch']})")
    print(
        f"Samples: {len(y_true)} | Accuracy: {accuracy:.4f} | Balanced Acc: {balanced_acc:.4f} | "
        f"Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f} | QWK: {qwk:.4f}\n"
    )
    print(report_text)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(cm_df)

    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for test evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained DR model on held-out test set.")
    parser.add_argument("--test-csv", type=Path, default=PROCESSED_DATA_DIR / "test.csv")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best_model.pt")
    parser.add_argument("--artifacts-dir", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    """Entry point for test evaluation."""
    args = parse_args()
    evaluate_on_test_set(
        test_csv=args.test_csv,
        checkpoint_path=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
