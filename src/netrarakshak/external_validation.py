"""External dataset validation workflow kept strictly separate from APTOS training/validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.netrarakshak.binary_eval import (
    compute_binary_metrics,
    compute_dr_probability_mass,
    derive_binary_labels,
)
from src.netrarakshak.config import (
    ARTIFACTS_DIR,
    DR_CLASSES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    VALID_LABELS,
)
from src.netrarakshak.model import build_efficientnet_b0, build_model_by_name
from src.netrarakshak.preprocessing import PreprocessingConfig, RetinalFundusDataset
from src.netrarakshak.prepare_data import compute_file_sha256, index_images_by_stem

EXTERNAL_VALIDATION_DIR: Path = ARTIFACTS_DIR / "external_validation"

_CANDIDATE_ID_COLS: tuple[str, ...] = ("Image name", "image_id", "id_code", "image", "filename")
_CANDIDATE_LABEL_COLS: tuple[str, ...] = (
    "Retinopathy grade",
    "adjudicated_dr_grade",
    "diagnosis",
    "label",
    "dr_grade",
    "grade",
)


def _pick_column(df: pd.DataFrame, explicit: str | None, candidates: tuple[str, ...], kind: str) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Requested {kind} column '{explicit}' not found in CSV columns {list(df.columns)}.")
        return explicit
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not auto-detect {kind} column from CSV columns {list(df.columns)}.")


def load_external_manifest(
    csv_path: Path,
    images_dir: Path,
    dataset_name: str,
    id_col: str | None = None,
    label_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate an externally labelled dataset manifest and check zero overlap with APTOS train/val."""
    if not csv_path.exists():
        raise FileNotFoundError(f"External CSV manifest not found: {csv_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"External images directory not found: {images_dir}")

    df = pd.read_csv(csv_path)
    resolved_id = _pick_column(df, id_col, _CANDIDATE_ID_COLS, "image identifier")
    resolved_lbl = _pick_column(df, label_col, _CANDIDATE_LABEL_COLS, "DR grade label")

    stem_map, dup_stems = index_images_by_stem([images_dir])
    missing_files: list[str] = []
    invalid_labels: list[str] = []
    rows: list[dict[str, Any]] = []

    aptos_train_val_hashes: set[str] = set()
    for split_csv in (PROCESSED_DATA_DIR / "train.csv", PROCESSED_DATA_DIR / "val.csv"):
        if split_csv.exists():
            sdf = pd.read_csv(split_csv)
            if "sha256" in sdf.columns:
                aptos_train_val_hashes.update(sdf["sha256"].dropna().astype(str).tolist())

    overlap_hashes: list[str] = []
    for idx, row in df.iterrows():
        raw_id = str(row[resolved_id]).strip()
        stem = Path(raw_id).stem
        if stem not in stem_map:
            missing_files.append(raw_id)
            continue
        raw_val = row[resolved_lbl]
        try:
            num = float(raw_val)
            if not np.isfinite(num) or not num.is_integer() or int(num) not in VALID_LABELS:
                raise ValueError
            lbl = int(num)
        except Exception:
            invalid_labels.append(f"row={idx} id={raw_id} val={raw_val}")
            continue

        img_path = stem_map[stem]
        if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            missing_files.append(raw_id)
            continue
        sha = compute_file_sha256(img_path)
        if sha in aptos_train_val_hashes:
            overlap_hashes.append(raw_id)
            continue

        rows.append(
            {
                "image_id": stem,
                "image_path": str(img_path),
                "label": lbl,
                "class_name": DR_CLASSES[lbl],
                "sha256": sha,
            }
        )

    if not rows:
        raise ValueError(
            f"No trustworthy non-overlapping labelled images found for external dataset '{dataset_name}'."
        )

    clean_df = pd.DataFrame(rows)
    diagnostics = {
        "dataset_name": dataset_name,
        "csv_rows": int(len(df)),
        "evaluated_samples": int(len(clean_df)),
        "missing_files_count": len(missing_files),
        "invalid_labels_count": len(invalid_labels),
        "duplicate_stems_count": len(dup_stems),
        "aptos_train_val_overlap_excluded": len(overlap_hashes),
        "class_distribution": {
            str(c): int((clean_df["label"] == c).sum()) for c in VALID_LABELS
        },
    }
    return clean_df, diagnostics


def _load_classifier_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any], PreprocessingConfig]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = str(ckpt.get("architecture") or ckpt.get("backbone") or "efficientnet_b0")
    num_out = int(ckpt.get("num_classes", 5))
    model = (
        build_efficientnet_b0(pretrained=False, num_classes=num_out)
        if (arch == "efficientnet_b0" and num_out == 5)
        else build_model_by_name(arch, pretrained=False, num_classes=num_out)
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    if "preprocessing_config" in ckpt:
        prep_cfg = PreprocessingConfig.from_dict(ckpt["preprocessing_config"])
    elif (ARTIFACTS_DIR / "preprocessing_config.json").exists():
        prep_cfg = PreprocessingConfig.from_dict(
            json.loads((ARTIFACTS_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))
        )
    else:
        prep_cfg = PreprocessingConfig()
    return model, ckpt, prep_cfg


@torch.no_grad()
def evaluate_external_dataset(
    csv_path: Path,
    images_dir: Path,
    dataset_name: str,
    checkpoint_path: Path = MODELS_DIR / "best_model.pt",
    stage1_checkpoint_path: Path | None = None,
    id_col: str | None = None,
    label_col: str | None = None,
    batch_size: int = 16,
    output_dir: Path = EXTERNAL_VALIDATION_DIR,
) -> dict[str, Any]:
    """Run strictly isolated external validation without modifying training/validation splits."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    manifest_df, data_diag = load_external_manifest(
        csv_path=csv_path,
        images_dir=images_dir,
        dataset_name=dataset_name,
        id_col=id_col,
        label_col=label_col,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt, prep_cfg = _load_classifier_from_checkpoint(checkpoint_path, device)
    ds = RetinalFundusDataset(manifest_df, prep_cfg, is_training=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(lbls.numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0).astype(np.int64)
    y_pred = np.argmax(probs_np, axis=1).astype(np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    qwk = (
        float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
        if len(np.unique(y_true)) > 1 or len(np.unique(y_pred)) > 1
        else 0.0
    )

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=list(VALID_LABELS), zero_division=0
    )
    per_class = {
        str(c): {
            "class_name": DR_CLASSES[c],
            "support": int(sup_arr[i]),
            "precision": round(float(prec_arr[i]), 6),
            "recall": round(float(rec_arr[i]), 6),
            "f1_score": round(float(f1_arr[i]), 6),
        }
        for i, c in enumerate(VALID_LABELS)
    }
    cm = confusion_matrix(y_true, y_pred, labels=list(VALID_LABELS)).tolist()

    # Binary DR detection metrics (No DR vs Any DR 1-4)
    y_true_bin = derive_binary_labels(y_true)
    if stage1_checkpoint_path is not None and stage1_checkpoint_path.exists():
        s1_model, s1_ckpt, s1_cfg = _load_classifier_from_checkpoint(stage1_checkpoint_path, device)
        s1_ds = RetinalFundusDataset(manifest_df, s1_cfg, is_training=False)
        s1_loader = DataLoader(s1_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        s1_scores: list[np.ndarray] = []
        for imgs, _ in s1_loader:
            imgs = imgs.to(device)
            s1_scores.append(torch.sigmoid(s1_model(imgs).view(-1).float()).cpu().numpy())
        dr_scores = np.concatenate(s1_scores, axis=0)
        bin_metrics = compute_binary_metrics(y_true_bin, dr_scores, threshold=0.48)
        bin_source = f"stage1:{stage1_checkpoint_path.name}@0.48"
    else:
        dr_scores = compute_dr_probability_mass(probs_np)
        bin_metrics = compute_binary_metrics(y_true_bin, dr_scores, threshold=0.50)
        bin_source = "5class_probability_mass@0.50"

    safe_key = "".join(ch.lower() if ch.isalnum() else "_" for ch in dataset_name).strip("_") or "external"
    report = {
        "evaluated": True,
        "dataset_name": dataset_name,
        "dataset_key": safe_key,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint_name": checkpoint_path.name,
        "architecture": str(ckpt.get("architecture", "efficientnet_b0")),
        "binary_detector_source": bin_source,
        "data_integrity": data_diag,
        "metrics": {
            "samples": int(len(y_true)),
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "sensitivity": round(float(bin_metrics["sensitivity"]), 6),
            "specificity": round(float(bin_metrics["specificity"]), 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "quadratic_weighted_kappa": round(qwk, 6),
            "binary_roc_auc": bin_metrics.get("roc_auc"),
        },
        "per_class": per_class,
        "confusion_matrix": cm,
        "note": (
            "External dataset evaluation executed strictly outside APTOS 2019 training/validation splits."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{safe_key}_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def get_external_validation_status(output_dir: Path = EXTERNAL_VALIDATION_DIR) -> dict[str, Any]:
    """Return existing external validation reports, or an explicit 'Not Yet Evaluated' status."""
    reports: list[dict[str, Any]] = []
    if output_dir.exists():
        for p in sorted(output_dir.glob("*_report.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("evaluated") is True and isinstance(data.get("metrics"), dict):
                    reports.append(data)
            except Exception:
                continue

    if not reports:
        return {
            "evaluated": False,
            "status": "Not Yet Evaluated",
            "message": (
                "No externally labelled dataset (such as IDRiD or Messidor-2) has been evaluated yet. "
                "Do not claim external clinical or cross-dataset generalization until verified labels are supplied "
                "and evaluated via external_validate.py."
            ),
            "reports": [],
        }

    return {
        "evaluated": True,
        "status": f"Evaluated ({len(reports)} external dataset(s))",
        "message": "Metrics below reflect actual isolated external dataset evaluations on verified labels.",
        "reports": reports,
    }
