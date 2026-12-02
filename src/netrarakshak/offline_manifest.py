"""Shared offline model manifest validator used by Windows and exported Android runtime pipelines."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.netrarakshak.config import ARTIFACTS_DIR, DR_CLASSES, MODELS_DIR, PROJECT_ROOT

DEFAULT_MANIFEST_PATH: Path = MODELS_DIR / "offline_model_manifest.json"


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a model or config file without modifying it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def validate_offline_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    checkpoint_path: Path | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Validate `models/offline_model_manifest.json` against preserved checkpoints and specifications."""
    errors: list[str] = []
    if not manifest_path.exists():
        return {
            "valid": False,
            "errors": [f"Shared model manifest missing: {manifest_path}"],
            "manifest": None,
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "valid": False,
            "errors": [f"Failed to parse model manifest JSON: {exc}"],
            "manifest": None,
        }

    expected_classes = {str(k): v for k, v in DR_CLASSES.items()}
    if manifest.get("class_mapping") != expected_classes:
        errors.append("Manifest class_mapping does not match canonical DR_CLASSES (0..4).")

    gradcam_spec = manifest.get("gradcam") or {}
    if gradcam_spec.get("target_layer") != "features[-1]":
        errors.append(f"Unexpected Grad-CAM target layer in manifest: {gradcam_spec.get('target_layer')!r}")

    models_blk = manifest.get("models") or {}
    s2 = models_blk.get("stage2_multiclass") or {}
    if s2.get("channel_order") != "RGB" or s2.get("input_shape") != [1, 3, 224, 224]:
        errors.append("Manifest Stage-2 input_shape or channel_order mismatch.")

    if verify_hashes:
        tracked_s2 = PROJECT_ROOT / str(s2.get("pytorch_checkpoint", "models/best_model.pt"))
        if checkpoint_path is not None and checkpoint_path.resolve() == (MODELS_DIR / "best_model.pt").resolve():
            if not tracked_s2.exists():
                errors.append(f"Tracked Stage-2 checkpoint missing: {tracked_s2}")
            else:
                actual_sha = compute_file_sha256(tracked_s2)
                if actual_sha != s2.get("pytorch_sha256"):
                    errors.append(
                        f"Stage-2 checkpoint SHA-256 mismatch: expected {s2.get('pytorch_sha256')}, got {actual_sha}."
                    )

        s1 = models_blk.get("stage1_binary") or {}
        if s1:
            tracked_s1 = PROJECT_ROOT / str(s1.get("pytorch_checkpoint", ""))
            if tracked_s1.exists() and s1.get("pytorch_sha256"):
                actual_s1 = compute_file_sha256(tracked_s1)
                if actual_s1 != s1.get("pytorch_sha256"):
                    errors.append(
                        f"Stage-1 binary checkpoint SHA-256 mismatch: expected {s1.get('pytorch_sha256')}, got {actual_s1}."
                    )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "manifest": manifest,
        "manifest_version": manifest.get("manifest_version"),
        "export_version": manifest.get("export_version"),
    }
