"""Dataset validation, label harmonization, leakage-aware splitting, and statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from src.netrarakshak.config import (
    ARTIFACTS_DIR,
    DEFAULT_SEED,
    DR_CLASSES,
    PROCESSED_DATA_DIR,
    RAW_APTOS_DIR,
    RAW_IDRID_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    VALID_LABELS,
)

_mpl_dir = ARTIFACTS_DIR / ".mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMBINATION_LIMITATIONS: list[str] = [
    (
        "Label harmonization: APTOS 2019 (`diagnosis` 0-4) and IDRiD (`Retinopathy grade` 0-4) "
        "both follow the International Clinical Diabetic Retinopathy (ICDR) 5-grade severity scale."
    ),
    (
        "Domain & imaging differences: APTOS 2019 combines heterogeneous clinic cameras, resolutions, "
        "field-of-view cropping, and lighting conditions; IDRiD grading images were captured uniformly "
        "with a Kowa VX-10 alpha fundus camera at 4288x2848 resolution."
    ),
    (
        "Class prior shift: APTOS 2019 is heavily skewed toward Grade 0 (No DR), whereas IDRiD grading "
        "has a higher proportion of moderate-to-severe DR cases."
    ),
    (
        "Patient-level metadata limitation: Public APTOS 2019 (`train.csv`) and IDRiD grading CSVs "
        "provide image-level identifiers (`id_code` / `Image name`) without a `patient_id` column. "
        "Left/right eye pairing from the same patient cannot be verified from released CSV metadata "
        "alone. Exact image-content SHA-256 hashing is used to prevent duplicate images from leaking "
        "across splits, and IDRiD's official test set is kept strictly in `test`."
    ),
]


@dataclass
class ValidationSummary:
    """Validation diagnostics for a single raw dataset source."""

    dataset: str
    total_csv_rows: int
    valid_rows: int
    missing_files: list[str]
    duplicate_ids: list[str]
    invalid_labels: list[dict[str, Any]]
    unreadable_images: list[str]
    class_counts: dict[str, int]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def index_images_by_stem(search_dirs: list[Path]) -> tuple[dict[str, Path], list[str]]:
    """Index image files by stem across directories and detect filename collisions."""
    stem_map: dict[str, Path] = {}
    duplicate_stems: list[str] = []
    for root in search_dirs:
        if not root.exists():
            continue
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            stem = file_path.stem
            if stem in stem_map:
                duplicate_stems.append(f"{stem} ({file_path})")
            else:
                stem_map[stem] = file_path
    return stem_map, duplicate_stems


def _validate_and_normalize_label(raw_label: Any) -> int | None:
    """Validate that a label is an exact integer in {0, 1, 2, 3, 4}."""
    if pd.isna(raw_label):
        return None
    if isinstance(raw_label, bool):
        return None
    try:
        numeric = float(raw_label)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric) or not numeric.is_integer():
        return None
    label = int(numeric)
    return label if label in VALID_LABELS else None


def _verify_image_readable(image_path: Path) -> bool:
    """Verify an image can be decoded by OpenCV with 3 channels or grayscale."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    return img is not None and img.size > 0


def _inspect_image_properties(
    image_path: Path, decode_pixels: bool
) -> tuple[bool, int, int, int, str]:
    """Return (readable, width, height, channels, extension) for an image file."""
    ext = image_path.suffix.lower()
    if decode_pixels:
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return False, 0, 0, 0, ext
        height, width = int(img.shape[0]), int(img.shape[1])
        channels = int(img.shape[2]) if img.ndim == 3 else 1
        return True, width, height, channels, ext

    from PIL import Image

    try:
        with Image.open(image_path) as im:
            width, height = im.size
            channels = len(im.getbands())
        return True, int(width), int(height), int(channels), ext
    except Exception:
        return False, 0, 0, 0, ext


def summarize_image_metadata(
    image_paths: list[Path], verify_images: bool
) -> dict[str, Any]:
    """Compute format, resolution, channel, and corruption diagnostics for image files."""
    ext_counts: Counter[str] = Counter()
    dim_counts: Counter[str] = Counter()
    channel_counts: Counter[int] = Counter()
    corrupted: list[str] = []
    widths: list[int] = []
    heights: list[int] = []

    for path in image_paths:
        ok, w, h, c, ext = _inspect_image_properties(path, decode_pixels=verify_images)
        ext_counts[ext] += 1
        if not ok:
            corrupted.append(str(path))
            continue
        dim_counts[f"{w}x{h}"] += 1
        channel_counts[c] += 1
        widths.append(w)
        heights.append(h)

    return {
        "total_images_inspected": len(image_paths),
        "corrupted_images": corrupted,
        "formats": dict(ext_counts.most_common()),
        "channels": {str(k): v for k, v in channel_counts.most_common()},
        "unique_resolutions": len(dim_counts),
        "top_resolutions": dict(dim_counts.most_common(10)),
        "min_width": min(widths) if widths else 0,
        "max_width": max(widths) if widths else 0,
        "min_height": min(heights) if heights else 0,
        "max_height": max(heights) if heights else 0,
    }


def inspect_unlabelled_aptos_test(
    aptos_dir: Path, verify_images: bool = False
) -> dict[str, Any] | None:
    """Read-only inspection of APTOS unlabelled competition test.csv and test_images/."""
    test_csv = aptos_dir / "test.csv"
    test_images_dir = aptos_dir / "test_images"
    if not test_csv.exists() and not test_images_dir.exists():
        return None

    image_files = (
        sorted(
            p
            for p in test_images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if test_images_dir.exists()
        else []
    )
    stem_map, stem_dups = index_images_by_stem([test_images_dir] if test_images_dir.exists() else [])

    csv_rows = 0
    csv_cols: list[str] = []
    missing_from_disk: list[str] = []
    if test_csv.exists():
        df = pd.read_csv(test_csv)
        csv_rows = int(len(df))
        csv_cols = [str(c) for c in df.columns]
        if "id_code" in df.columns:
            for raw_id in df["id_code"].astype(str).str.strip():
                if Path(raw_id).stem not in stem_map:
                    missing_from_disk.append(raw_id)

    img_meta = summarize_image_metadata(image_files, verify_images=verify_images)
    return {
        "note": (
            "APTOS competition test.csv contains no ground-truth DR labels; kept untouched and "
            "excluded from supervised train/val/test splits."
        ),
        "test_csv_rows": csv_rows,
        "test_csv_columns": csv_cols,
        "test_images_on_disk": len(image_files),
        "duplicate_test_stems": stem_dups,
        "missing_test_images": missing_from_disk,
        "image_metadata": img_meta,
    }


def _collect_validated_records(
    df: pd.DataFrame,
    id_col: str,
    label_col: str,
    dataset_name: str,
    official_split: str,
    stem_map: dict[str, Path],
    stem_duplicates: list[str],
    verify_images: bool,
    patient_col: str | None = None,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate CSV rows against image files and return clean records + diagnostics."""
    cleaned_df = df.copy()
    cleaned_df.columns = [str(c).strip() for c in cleaned_df.columns]
    cleaned_df = cleaned_df.loc[:, ~cleaned_df.columns.str.startswith("Unnamed")]

    if id_col not in cleaned_df.columns or label_col not in cleaned_df.columns:
        raise ValueError(
            f"[{dataset_name}] Required columns ({id_col!r}, {label_col!r}) not found. "
            f"Found: {list(cleaned_df.columns)}"
        )

    cleaned_df[id_col] = cleaned_df[id_col].astype(str).str.strip()
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = list(stem_duplicates)
    missing_files: list[str] = []
    invalid_labels: list[dict[str, Any]] = []
    unreadable_images: list[str] = []
    records: list[dict[str, Any]] = []

    for row_idx, row in cleaned_df.iterrows():
        raw_id = row[id_col]
        stem = Path(raw_id).stem
        if not stem or stem.lower() == "nan":
            invalid_labels.append({"row": int(row_idx), "id": raw_id, "reason": "Empty image ID"})
            continue

        if stem in seen_ids:
            duplicate_ids.append(stem)
            continue
        seen_ids.add(stem)

        image_path = stem_map.get(stem)
        if image_path is None:
            missing_files.append(raw_id)
            continue

        label = _validate_and_normalize_label(row[label_col])
        if label is None:
            invalid_labels.append(
                {"row": int(row_idx), "id": raw_id, "label": str(row[label_col])}
            )
            continue

        if verify_images and not _verify_image_readable(image_path):
            unreadable_images.append(str(image_path))
            continue

        file_hash = compute_file_sha256(image_path)
        patient_id = (
            str(row[patient_col]).strip()
            if patient_col and patient_col in cleaned_df.columns and not pd.isna(row[patient_col])
            else ""
        )
        group_id = f"{dataset_name}_patient_{patient_id}" if patient_id else f"sha256_{file_hash}"

        records.append(
            {
                "image_id": stem,
                "image_path": str(image_path.resolve()),
                "label": label,
                "class_name": DR_CLASSES[label],
                "dataset": dataset_name,
                "official_split": official_split,
                "patient_id": patient_id,
                "sha256": file_hash,
                "group_id": group_id,
            }
        )

    out_df = pd.DataFrame(records)
    class_counts = {
        f"{cls_id}:{DR_CLASSES[cls_id]}": int((out_df["label"] == cls_id).sum())
        if not out_df.empty
        else 0
        for cls_id in VALID_LABELS
    }
    summary = ValidationSummary(
        dataset=f"{dataset_name}:{official_split}",
        total_csv_rows=int(len(cleaned_df)),
        valid_rows=int(len(out_df)),
        missing_files=missing_files,
        duplicate_ids=duplicate_ids,
        invalid_labels=invalid_labels,
        unreadable_images=unreadable_images,
        class_counts=class_counts,
    )
    return out_df, summary


def load_aptos_dataset(
    aptos_dir: Path, verify_images: bool = False
) -> tuple[pd.DataFrame, list[ValidationSummary]]:
    """Load and validate APTOS 2019 training labels and images."""
    train_csv = aptos_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"APTOS train.csv not found at {train_csv}")

    image_dirs = [aptos_dir / "train_images", aptos_dir]
    stem_map, stem_dups = index_images_by_stem([aptos_dir / "train_images"])
    if not stem_map:
        stem_map, stem_dups = index_images_by_stem(image_dirs)

    df = pd.read_csv(train_csv)
    patient_col = "patient_id" if "patient_id" in df.columns else None
    records_df, summary = _collect_validated_records(
        df=df,
        id_col="id_code",
        label_col="diagnosis",
        dataset_name="aptos2019",
        official_split="train",
        stem_map=stem_map,
        stem_duplicates=stem_dups,
        verify_images=verify_images,
        patient_col=patient_col,
    )
    return records_df, [summary]


def _find_idrid_files(idrid_dir: Path) -> tuple[Path, Path | None, list[Path]]:
    """Locate IDRiD Disease Grading training/testing CSVs and image directories."""
    csv_files = sorted(idrid_dir.rglob("*.csv"))
    train_csv: Path | None = None
    test_csv: Path | None = None
    for csv_path in csv_files:
        lower = csv_path.name.lower()
        if "disease grading" in lower or "grading" in lower:
            if "train" in lower:
                train_csv = csv_path
            elif "test" in lower:
                test_csv = csv_path

    if train_csv is None:
        raise FileNotFoundError(
            f"Could not locate IDRiD Disease Grading training CSV under {idrid_dir}."
        )

    image_dirs = [
        p
        for p in idrid_dir.rglob("*")
        if p.is_dir() and any(f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS for f in p.iterdir() if f.is_file())
    ]
    if not image_dirs:
        image_dirs = [idrid_dir]
    return train_csv, test_csv, image_dirs


def load_idrid_dataset(
    idrid_dir: Path, verify_images: bool = False
) -> tuple[pd.DataFrame, list[ValidationSummary]]:
    """Load and validate IDRiD Disease Grading training and testing datasets."""
    train_csv, test_csv, image_dirs = _find_idrid_files(idrid_dir)

    train_img_dirs = [d for d in image_dirs if "train" in str(d).lower()] or image_dirs
    test_img_dirs = [d for d in image_dirs if "test" in str(d).lower()] or image_dirs

    train_stem_map, train_dups = index_images_by_stem(train_img_dirs)
    train_df = pd.read_csv(train_csv)
    train_records, train_summary = _collect_validated_records(
        df=train_df,
        id_col="Image name",
        label_col="Retinopathy grade",
        dataset_name="idrid",
        official_split="train",
        stem_map=train_stem_map,
        stem_duplicates=train_dups,
        verify_images=verify_images,
    )

    summaries = [train_summary]
    frames = [train_records]

    if test_csv is not None:
        test_stem_map, test_dups = index_images_by_stem(test_img_dirs)
        test_df = pd.read_csv(test_csv)
        test_records, test_summary = _collect_validated_records(
            df=test_df,
            id_col="Image name",
            label_col="Retinopathy grade",
            dataset_name="idrid",
            official_split="test",
            stem_map=test_stem_map,
            stem_duplicates=test_dups,
            verify_images=verify_images,
        )
        summaries.append(test_summary)
        frames.append(test_records)

    combined = pd.concat(frames, ignore_index=True)
    return combined, summaries


def _assert_no_validation_errors(
    summaries: list[ValidationSummary], allow_drop_invalid: bool
) -> None:
    """Raise an error if dataset validation detected missing/corrupt/invalid entries."""
    problems: list[str] = []
    for s in summaries:
        if s.missing_files:
            problems.append(f"{s.dataset}: {len(s.missing_files)} missing image file(s)")
        if s.duplicate_ids:
            problems.append(f"{s.dataset}: {len(s.duplicate_ids)} duplicate ID(s)/filename(s)")
        if s.invalid_labels:
            problems.append(f"{s.dataset}: {len(s.invalid_labels)} invalid label row(s)")
        if s.unreadable_images:
            problems.append(f"{s.dataset}: {len(s.unreadable_images)} unreadable image(s)")

    if problems and not allow_drop_invalid:
        raise ValueError(
            "Dataset validation failed (errors are never silently ignored). Details:\n  - "
            + "\n  - ".join(problems)
            + "\nRe-run with --allow-drop-invalid only if you have inspected the report and "
            "explicitly want to exclude flagged rows."
        )


def _group_stratified_split(
    df: pd.DataFrame,
    holdout_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df into (majority, holdout) preserving group boundaries and label balance."""
    if df.empty:
        raise ValueError("Cannot split an empty dataframe.")

    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")

    unique_groups = df["group_id"].nunique()
    n_splits = max(2, int(round(1.0 / holdout_fraction)))
    min_class_count = int(df["label"].value_counts().min())

    if unique_groups >= n_splits and min_class_count >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        best_train_idx, best_holdout_idx = min(
            splitter.split(df, df["label"], df["group_id"]),
            key=lambda pair: abs((len(pair[1]) / len(df)) - holdout_fraction),
        )
        return (
            df.iloc[best_train_idx].reset_index(drop=True),
            df.iloc[best_holdout_idx].reset_index(drop=True),
        )

    num_classes_present = int(df["label"].nunique())
    holdout_count = max(int(round(len(df) * holdout_fraction)), num_classes_present)
    if len(df) - holdout_count < num_classes_present or min_class_count < 2:
        raise ValueError(
            f"Too few samples ({len(df)}) or per-class minimum ({min_class_count}) "
            f"across {num_classes_present} class(es) to perform a stratified split."
        )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout_count, random_state=seed)
    train_idx, holdout_idx = next(sss.split(df, df["label"]))
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[holdout_idx].reset_index(drop=True),
    )


def create_reproducible_splits(
    records_df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create leakage-free stratified train/val/test splits.

    - Deduplicates identical image bytes (`sha256`) before splitting.
    - Keeps IDRiD's official test rows strictly in `test`.
    - Ensures zero overlap of `group_id` or `sha256` across splits.
    """
    if records_df.empty:
        raise ValueError("No valid records available to split.")

    dedup_df = records_df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)

    fixed_test_mask = (dedup_df["dataset"] == "idrid") & (dedup_df["official_split"] == "test")
    fixed_test_df = dedup_df.loc[fixed_test_mask].reset_index(drop=True)
    pool_df = dedup_df.loc[~fixed_test_mask].reset_index(drop=True)

    if fixed_test_df.empty:
        train_val_df, test_df = _group_stratified_split(pool_df, test_size, seed=seed)
    else:
        has_aptos = bool((pool_df["dataset"] == "aptos2019").any())
        if has_aptos:
            aptos_pool = pool_df[pool_df["dataset"] == "aptos2019"].reset_index(drop=True)
            idrid_train_pool = pool_df[pool_df["dataset"] == "idrid"].reset_index(drop=True)
            aptos_train_val, aptos_test = _group_stratified_split(
                aptos_pool, test_size, seed=seed
            )
            train_val_df = pd.concat([aptos_train_val, idrid_train_pool], ignore_index=True)
            test_df = pd.concat([aptos_test, fixed_test_df], ignore_index=True)
        else:
            train_val_df = pool_df
            test_df = fixed_test_df

    adjusted_val_fraction = val_size / max(1e-6, 1.0 - test_size)
    adjusted_val_fraction = min(max(adjusted_val_fraction, 0.10), 0.35)
    train_df, val_df = _group_stratified_split(train_val_df, adjusted_val_fraction, seed=seed + 1)

    train_groups = set(train_df["group_id"])
    val_groups = set(val_df["group_id"])
    test_groups = set(test_df["group_id"])
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise RuntimeError("Data leakage detected: overlapping group_id across splits!")

    train_hashes = set(train_df["sha256"])
    val_hashes = set(val_df["sha256"])
    test_hashes = set(test_df["sha256"])
    if (train_hashes & val_hashes) or (train_hashes & test_hashes) or (val_hashes & test_hashes):
        raise RuntimeError("Data leakage detected: identical image SHA-256 across splits!")

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    return train_df, val_df, test_df


def summarize_distribution(df: pd.DataFrame) -> dict[str, Any]:
    """Compute class and source dataset counts for a split DataFrame."""
    counts = {
        str(c): {"class_name": DR_CLASSES[c], "count": int((df["label"] == c).sum())}
        for c in VALID_LABELS
    }
    by_dataset = {
        str(name): int(count) for name, count in df["dataset"].value_counts().items()
    } if not df.empty else {}
    return {"total": int(len(df)), "by_dataset": by_dataset, "classes": counts}


def _analyze_sha256_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Identify identical-byte image groups and flag any label conflicts."""
    dup_mask = df["sha256"].duplicated(keep=False)
    if not dup_mask.any():
        return {"duplicate_groups": 0, "extra_duplicate_rows": 0, "label_conflicts": 0, "groups": []}

    groups: list[dict[str, Any]] = []
    conflicts = 0
    for digest, group in df.loc[dup_mask].groupby("sha256", sort=False):
        unique_labels = sorted(int(v) for v in group["label"].unique())
        if len(unique_labels) > 1:
            conflicts += 1
        groups.append(
            {
                "sha256": digest,
                "image_ids": group["image_id"].tolist(),
                "labels": [int(v) for v in group["label"].tolist()],
                "label_conflict": len(unique_labels) > 1,
            }
        )
    return {
        "duplicate_groups": len(groups),
        "extra_duplicate_rows": int(df["sha256"].duplicated(keep="first").sum()),
        "label_conflicts": conflicts,
        "groups": groups[:50],
    }


def _plot_class_distribution(
    labelled_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save class distribution bar chart (overall + train/val/test splits)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(VALID_LABELS)
    names = [f"{c}: {DR_CLASSES[c]}" for c in labels]
    overall_counts = [int((labelled_df["label"] == c).sum()) for c in labels]
    total = max(1, len(labelled_df))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    bars = axes[0].bar(names, overall_counts, color="#2b6cb0")
    axes[0].set_title(f"Labelled DR Class Distribution (n={len(labelled_df)})")
    axes[0].set_ylabel("Image Count")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, cnt in zip(bars, overall_counts):
        pct = 100.0 * cnt / total
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    x = np.arange(len(labels))
    width = 0.26
    tr_counts = [int((train_df["label"] == c).sum()) for c in labels]
    va_counts = [int((val_df["label"] == c).sum()) for c in labels]
    te_counts = [int((test_df["label"] == c).sum()) for c in labels]

    axes[1].bar(x - width, tr_counts, width=width, label=f"Train (n={len(train_df)})")
    axes[1].bar(x, va_counts, width=width, label=f"Val (n={len(val_df)})")
    axes[1].bar(x + width, te_counts, width=width, label=f"Test (n={len(test_df)})")
    axes[1].set_title("Stratified Split Distribution")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20)
    axes[1].set_ylabel("Image Count")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _write_markdown_report(report: dict[str, Any], output_path: Path) -> None:
    """Write a concise human-readable Markdown dataset validation and split report."""
    lines: list[str] = [
        "# NetraRakshak AI — Dataset Validation & Preparation Report",
        "",
        f"- **Dataset mode:** `{report['dataset_mode']}`",
        f"- **Random seed:** `{report['seed']}`",
        f"- **Valid labelled records:** `{report['total_valid_labelled_records']}`",
        f"- **Exact duplicate rows deduplicated before splitting:** `{report['duplicate_content_summary']['extra_duplicate_rows']}`",
        f"- **Duplicate label conflicts:** `{report['duplicate_content_summary']['label_conflicts']}`",
        "",
        "## Validation Summary",
        "",
        "| Source | CSV Rows | Valid | Missing Files | Duplicate IDs | Invalid Labels | Unreadable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["validation_summaries"]:
        lines.append(
            f"| {s['dataset']} | {s['total_csv_rows']} | {s['valid_rows']} | "
            f"{len(s['missing_files'])} | {len(s['duplicate_ids'])} | "
            f"{len(s['invalid_labels'])} | {len(s['unreadable_images'])} |"
        )

    img_meta = report.get("labelled_image_metadata", {})
    if img_meta:
        lines.extend(
            [
                "",
                "## Labelled Image Formats & Dimensions",
                "",
                f"- **Formats:** `{img_meta.get('formats', {})}`",
                f"- **Channels:** `{img_meta.get('channels', {})}`",
                f"- **Width range:** `{img_meta.get('min_width', 0)}–{img_meta.get('max_width', 0)}` px",
                f"- **Height range:** `{img_meta.get('min_height', 0)}–{img_meta.get('max_height', 0)}` px",
                f"- **Unique resolutions:** `{img_meta.get('unique_resolutions', 0)}`",
                f"- **Top resolutions:** `{img_meta.get('top_resolutions', {})}`",
            ]
        )

    unlabelled = report.get("unlabelled_competition_test")
    if unlabelled:
        u_meta = unlabelled.get("image_metadata", {})
        lines.extend(
            [
                "",
                "## Unlabelled Competition Test Inspection (Untouched)",
                "",
                f"- **Note:** {unlabelled['note']}",
                f"- **`test.csv` rows:** `{unlabelled['test_csv_rows']}` (`columns={unlabelled['test_csv_columns']}`)",
                f"- **`test_images/` files on disk:** `{unlabelled['test_images_on_disk']}`",
                f"- **Missing test images:** `{len(unlabelled['missing_test_images'])}`",
                f"- **Corrupted test images:** `{len(u_meta.get('corrupted_images', []))}`",
                f"- **Test image formats:** `{u_meta.get('formats', {})}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Class Distribution Across Stratified Splits",
            "",
            "| Class | Label | Total | Train | Val | Test |",
            "| :---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    overall = report["overall_class_distribution"]["classes"]
    tr_cls = report["splits"]["train"]["classes"]
    va_cls = report["splits"]["val"]["classes"]
    te_cls = report["splits"]["test"]["classes"]
    for c in VALID_LABELS:
        k = str(c)
        lines.append(
            f"| `{c}` | {DR_CLASSES[c]} | {overall[k]['count']} | "
            f"{tr_cls[k]['count']} | {va_cls[k]['count']} | {te_cls[k]['count']} |"
        )
    lines.append(
        f"| **Total** | | **{report['overall_class_distribution']['total']}** | "
        f"**{report['splits']['train']['total']}** | "
        f"**{report['splits']['val']['total']}** | "
        f"**{report['splits']['test']['total']}** |"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def prepare_datasets(
    dataset_mode: str = "combined",
    aptos_dir: Path = RAW_APTOS_DIR,
    idrid_dir: Path = RAW_IDRID_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = DEFAULT_SEED,
    verify_images: bool = False,
    allow_drop_invalid: bool = False,
) -> dict[str, Any]:
    """Validate raw datasets, report limitations, and write train/val/test CSV manifests."""
    frames: list[pd.DataFrame] = []
    summaries: list[ValidationSummary] = []

    if dataset_mode in ("aptos", "combined"):
        aptos_df, aptos_summaries = load_aptos_dataset(aptos_dir, verify_images=verify_images)
        frames.append(aptos_df)
        summaries.extend(aptos_summaries)

    if dataset_mode in ("idrid", "combined"):
        idrid_df, idrid_summaries = load_idrid_dataset(idrid_dir, verify_images=verify_images)
        frames.append(idrid_df)
        summaries.extend(idrid_summaries)

    if not frames:
        raise ValueError(f"Unsupported dataset_mode: {dataset_mode!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    validation_payload = [asdict(s) for s in summaries]
    with open(artifacts_dir / "data_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(validation_payload, f, indent=2)

    _assert_no_validation_errors(summaries, allow_drop_invalid=allow_drop_invalid)

    all_records = pd.concat(frames, ignore_index=True)
    dup_summary = _analyze_sha256_duplicates(all_records)
    cross_dataset_duplicates = dup_summary["extra_duplicate_rows"]
    labelled_img_meta = summarize_image_metadata(
        [Path(p) for p in all_records["image_path"].tolist()],
        verify_images=verify_images,
    )
    unlabelled_test_summary = (
        inspect_unlabelled_aptos_test(aptos_dir, verify_images=verify_images)
        if dataset_mode in ("aptos", "combined")
        else None
    )

    train_df, val_df, test_df = create_reproducible_splits(
        all_records, val_size=val_size, test_size=test_size, seed=seed
    )

    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    dedup_records = all_records.drop_duplicates(subset=["sha256"], keep="first")
    report = {
        "dataset_mode": dataset_mode,
        "seed": seed,
        "total_valid_labelled_records": int(len(all_records)),
        "cross_dataset_exact_duplicates_removed": cross_dataset_duplicates,
        "duplicate_content_summary": dup_summary,
        "labelled_image_metadata": labelled_img_meta,
        "unlabelled_competition_test": unlabelled_test_summary,
        "combination_and_metadata_limitations": COMBINATION_LIMITATIONS,
        "validation_summaries": validation_payload,
        "overall_class_distribution": summarize_distribution(all_records),
        "deduplicated_class_distribution": summarize_distribution(dedup_records),
        "splits": {
            "train": summarize_distribution(train_df),
            "val": summarize_distribution(val_df),
            "test": summarize_distribution(test_df),
        },
    }
    with open(artifacts_dir / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    _plot_class_distribution(
        dedup_records,
        train_df,
        val_df,
        test_df,
        artifacts_dir / "class_distribution.png",
    )
    _write_markdown_report(report, artifacts_dir / "dataset_report.md")

    print("=== NetraRakshak AI — Dataset Preparation Report ===")
    print(f"Mode: {dataset_mode} | Seed: {seed}")
    if dataset_mode == "combined":
        print("\nImportant limitations before combining APTOS + IDRiD:")
        for note in COMBINATION_LIMITATIONS:
            print(f"  - {note}")
    print(
        f"\nExact duplicate images deduplicated: {cross_dataset_duplicates} "
        f"(groups: {dup_summary['duplicate_groups']}, label conflicts: {dup_summary['label_conflicts']})"
    )
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        dist = summarize_distribution(split_df)
        cls_str = ", ".join(
            f"{k} ({v['class_name']}): {v['count']}" for k, v in dist["classes"].items()
        )
        print(f"  {split_name.upper()} ({dist['total']}): {cls_str}")

    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(description="Validate and split APTOS/IDRiD datasets.")
    parser.add_argument(
        "--dataset",
        choices=("aptos", "idrid", "combined"),
        default="combined",
        help="Which dataset source(s) to prepare.",
    )
    parser.add_argument("--aptos-dir", type=Path, default=RAW_APTOS_DIR)
    parser.add_argument("--idrid-dir", type=Path, default=RAW_IDRID_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode every image with OpenCV during preparation to catch corrupt files.",
    )
    parser.add_argument(
        "--allow-drop-invalid",
        action="store_true",
        help="Allow continuing after logging missing/invalid rows instead of aborting.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for dataset preparation."""
    args = parse_args()
    prepare_datasets(
        dataset_mode=args.dataset,
        aptos_dir=args.aptos_dir,
        idrid_dir=args.idrid_dir,
        output_dir=args.output_dir,
        artifacts_dir=args.artifacts_dir,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
        verify_images=args.verify_images,
        allow_drop_invalid=args.allow_drop_invalid,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
