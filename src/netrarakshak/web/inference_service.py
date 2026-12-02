"""Thread-safe model loader and temporary-file inference service for NetraRakshak AI."""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.netrarakshak.calibration import CALIBRATION_DIR, load_calibration_params
from src.netrarakshak.config import (
    AI_SCREENING_DISCLAIMER,
    ARTIFACTS_DIR,
    DR_CLASSES,
    MODELS_DIR,
    NUM_CLASSES,
    VALID_LABELS,
)
from src.netrarakshak.explainability import (
    GRADCAM_LIMITATIONS_NOTE,
    compute_gradcam_for_tensor,
    render_gradcam_visualizations,
)
from src.netrarakshak.model import build_efficientnet_b0, build_model_by_name
from src.netrarakshak.offline_manifest import DEFAULT_MANIFEST_PATH, validate_offline_manifest
from src.netrarakshak.preprocessing import PreprocessingConfig, preprocess_single_image
from src.netrarakshak.quality_assessment import (
    MAX_IMAGE_DIM,
    MIN_IMAGE_DIM,
    STATUS_UNSUITABLE,
    QualityThresholds,
    assess_retinal_image_quality,
    summarize_quality_assistant,
)
from src.netrarakshak.quality_demo import apply_stress_transform, encode_bgr_data_url
from src.netrarakshak.reliability import (
    ReliabilityThresholds,
    analyze_prediction_confidence,
    assess_prediction_reliability,
)

MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB limit
ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
ALLOWED_CONTENT_TYPES: tuple[str, ...] = ("image/jpeg", "image/jpg", "image/png")


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails extension, size, signature, or decode checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _has_severe_quality_risk(quality_result: dict[str, Any]) -> bool:
    """Return True when image quality issues are severe enough to forbid clearing 'No DR'."""
    status = str(quality_result.get("status", "UNKNOWN")).upper()
    if status == "UNSUITABLE":
        return True
    if status == "GOOD":
        return False

    meas = quality_result.get("measurements") or {}
    blur = meas.get("blur") or {}
    bright = meas.get("brightness") or {}
    contrast = meas.get("contrast") or {}
    fov = meas.get("field_of_view") or {}

    if str(bright.get("status", "GOOD")).upper() != "GOOD":
        return True
    if str(fov.get("status", "GOOD")).upper() != "GOOD":
        return True
    if float(blur.get("laplacian_variance", 100.0)) < 8.0 or float(blur.get("tenengrad_energy", 200.0)) < 60.0:
        return True
    if float(contrast.get("grayscale_std", 50.0)) < 11.0 or float(contrast.get("local_contrast_std", 10.0)) < 2.2:
        return True
    if len(quality_result.get("detected_issues") or []) >= 3:
        return True
    return False


def _has_valid_image_signature(data: bytes) -> bool:
    """Verify JPEG or PNG magic bytes without trusting filename alone."""
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg = data.startswith(b"\xff\xd8\xff")
    return is_png or is_jpeg


class DRScreeningService:
    """Manages a single in-memory EfficientNet-B0 instance for safe concurrent inference."""

    def __init__(
        self,
        checkpoint_path: Path = MODELS_DIR / "best_model.pt",
        checkpoint_key: str = "baseline",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.checkpoint_key = checkpoint_key
        self._lock = threading.Lock()
        self.model: torch.nn.Module | None = None
        self.device: torch.device = torch.device("cpu")
        self.device_name: str = "CPU"
        self.prep_config: PreprocessingConfig = PreprocessingConfig()
        self.class_names: dict[int, str] = dict(DR_CLASSES)
        self.checkpoint_epoch: int = -1
        self.checkpoint_phase: str = "unknown"
        self.backbone_arch: str = "efficientnet_b0"
        self.calibration_params: dict[str, Any] | None = None
        self.reliability_thresholds: ReliabilityThresholds = ReliabilityThresholds()
        self.binary_model: torch.nn.Module | None = None
        self.binary_prep_config: PreprocessingConfig | None = None
        self.binary_loaded: bool = False
        self.binary_model_key: str = "none"
        self.binary_thresholds: dict[str, float] = {
            "no_dr_upper": 0.25,
            "dr_detected_lower": 0.48,
            "multiclass_dr_mass_caution_threshold": 0.60,
        }
        self.loaded: bool = False
        self.load_error: str | None = None
        self.manifest_path: Path = DEFAULT_MANIFEST_PATH
        self.manifest_valid: bool = False
        self.manifest_errors: list[str] = []
        self.manifest_version: str | None = None
        self.inference_in_progress: bool = False
        self.last_inference_status: str = "idle"
        self.runtime_environment: str = "Windows Local"

    def _load_binary_detector(self) -> None:
        """Load the validation-selected Stage-1 dedicated binary DR detector if available."""
        import json

        cfg_path = CALIBRATION_DIR / "binary_screening_config.json"
        binary_ckpt_path = (
            ARTIFACTS_DIR / "experiments" / "phase9_bin_effb2_sqcrop_300" / "checkpoint.pt"
        )
        binary_key = "phase9_bin_effb2_sqcrop_300"
        if cfg_path.exists():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                th = cfg_data.get("thresholds") or {}
                self.binary_thresholds = {
                    "no_dr_upper": float(th.get("no_dr_upper", 0.25)),
                    "dr_detected_lower": float(th.get("dr_detected_lower", 0.48)),
                    "multiclass_dr_mass_caution_threshold": float(
                        th.get("multiclass_dr_mass_caution_threshold", 0.60)
                    ),
                }
                rel_ckpt = cfg_data.get("stage1_binary_checkpoint_rel")
                if isinstance(rel_ckpt, str) and rel_ckpt.strip():
                    candidate = ARTIFACTS_DIR.parent / rel_ckpt
                    if candidate.exists():
                        binary_ckpt_path = candidate
                binary_key = str(cfg_data.get("stage1_binary_checkpoint_key", binary_key))
            except Exception:
                pass

        if not binary_ckpt_path.exists():
            self.binary_model = None
            self.binary_prep_config = None
            self.binary_loaded = False
            self.binary_model_key = "none"
            return

        bin_ckpt = torch.load(binary_ckpt_path, map_location=self.device, weights_only=False)
        bin_arch = str(bin_ckpt.get("backbone", "efficientnet_b2"))
        bin_model = build_model_by_name(
            arch=bin_arch,
            num_classes=int(bin_ckpt.get("num_classes", 1)),
            pretrained=False,
        ).to(self.device)
        bin_model.load_state_dict(bin_ckpt["model_state_dict"])
        bin_model.eval()
        for param in bin_model.parameters():
            param.requires_grad_(False)
        self.binary_model = bin_model
        self.binary_prep_config = PreprocessingConfig.from_dict(bin_ckpt["preprocessing_config"])
        self.binary_loaded = True
        self.binary_model_key = binary_key

    def load(self) -> None:
        """Load trained grading checkpoint (and Stage-1 binary DR detector) into GPU or CPU after manifest validation."""
        if not self.checkpoint_path.exists():
            self.loaded = False
            self.load_error = f"Checkpoint file not found: {self.checkpoint_path.name}"
            raise FileNotFoundError(self.load_error)

        is_default_baseline = (
            self.checkpoint_path.resolve() == (MODELS_DIR / "best_model.pt").resolve()
        )
        m_check = validate_offline_manifest(
            manifest_path=self.manifest_path,
            checkpoint_path=self.checkpoint_path,
            verify_hashes=is_default_baseline,
        )
        self.manifest_valid = bool(m_check.get("valid", False))
        self.manifest_errors = list(m_check.get("errors") or [])
        self.manifest_version = m_check.get("manifest_version")
        if is_default_baseline and not self.manifest_valid:
            self.loaded = False
            self.load_error = "Model manifest validation failed: " + "; ".join(self.manifest_errors)
            raise RuntimeError(self.load_error)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        if "preprocessing_config" in checkpoint:
            self.prep_config = PreprocessingConfig.from_dict(checkpoint["preprocessing_config"])
        else:
            cfg_path = ARTIFACTS_DIR / "preprocessing_config.json"
            if not cfg_path.exists():
                raise FileNotFoundError("Preprocessing configuration missing from checkpoint and artifacts.")
            import json
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.prep_config = PreprocessingConfig.from_dict(json.load(f))

        raw_classes = checkpoint.get("class_names", DR_CLASSES)
        self.class_names = {int(k): str(v) for k, v in raw_classes.items()}
        self.checkpoint_epoch = int(checkpoint.get("epoch", -1))
        self.checkpoint_phase = str(checkpoint.get("phase", "unknown"))
        self.backbone_arch = str(checkpoint.get("backbone", "efficientnet_b0"))

        model = build_model_by_name(
            arch=self.backbone_arch,
            num_classes=int(checkpoint.get("num_classes", NUM_CLASSES)),
            pretrained=False,
        ).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model

        self._load_binary_detector()

        cal_path = CALIBRATION_DIR / f"{self.checkpoint_key}_temperature.json"
        if cal_path.exists():
            try:
                self.calibration_params = load_calibration_params(cal_path)
            except Exception:
                self.calibration_params = None
        else:
            self.calibration_params = None

        self.loaded = True
        self.load_error = None

    def reload_checkpoint(self, new_path: Path, checkpoint_key: str) -> dict[str, Any]:
        """Thread-safely swap the active checkpoint and matching preprocessing config."""
        if not new_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for key '{checkpoint_key}'.")
        with self._lock:
            self.model = None
            self.binary_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.checkpoint_path = new_path
            self.checkpoint_key = checkpoint_key
            self.load()
        return self.get_health()

    def get_calibration_summary(self) -> dict[str, Any]:
        """Return safe validation-only calibration metadata (no filesystem paths)."""
        if not self.calibration_params:
            return {
                "calibrated": False,
                "method": "uncalibrated",
                "temperature": 1.0,
                "label": "Uncalibrated raw softmax scores",
            }
        temp = float(self.calibration_params.get("temperature", 1.0))
        summary: dict[str, Any] = {
            "calibrated": True,
            "method": str(self.calibration_params.get("calibration_method", "validation_temperature_scaling")),
            "temperature": round(temp, 6),
            "label": f"Validation Temperature Scaling (T={temp:.4f})",
        }
        metrics = self.calibration_params.get("metrics") or {}
        if "val_samples" in self.calibration_params:
            summary["val_samples"] = self.calibration_params["val_samples"]
        for key in (
            "val_nll_before",
            "val_nll_after",
            "val_ece_before",
            "val_ece_after",
            "val_brier_before",
            "val_brier_after",
        ):
            if key in metrics:
                summary[key] = metrics[key]
            elif key in self.calibration_params:
                summary[key] = self.calibration_params[key]
        return summary

    def get_health(self) -> dict[str, Any]:
        """Return safe health and model readiness metadata (no filesystem paths)."""
        cal = self.get_calibration_summary()
        if self.inference_in_progress:
            inf_state = "inference_in_progress"
        elif self.loaded:
            inf_state = "model_loaded"
        else:
            inf_state = "model_unavailable"
        return {
            "status": "ok" if self.loaded else "degraded",
            "service_running": True,
            "model_loaded": self.loaded,
            "inference_state": inf_state,
            "inference_in_progress": self.inference_in_progress,
            "last_inference_status": self.last_inference_status,
            "load_error": self.load_error,
            "manifest_valid": self.manifest_valid,
            "manifest_errors": list(self.manifest_errors),
            "manifest_version": self.manifest_version,
            "runtime_environment": self.runtime_environment,
            "local_inference_available": self.loaded,
            "gradcam_available": self.loaded,
            "offline_mode": os.environ.get("NETRARAKSHAK_OFFLINE", "").strip() == "1",
            "active_checkpoint_key": self.checkpoint_key,
            "architecture": self.backbone_arch,
            "checkpoint_epoch": self.checkpoint_epoch,
            "device": str(self.device),
            "device_name": self.device_name,
            "cuda_available": torch.cuda.is_available(),
            "input_size": list(self.prep_config.image_size),
            "fundus_preprocess": self.prep_config.fundus_preprocess,
            "num_classes": NUM_CLASSES,
            "calibration_available": cal["calibrated"],
            "calibration_temperature": cal["temperature"],
            "binary_detector_loaded": self.binary_loaded,
            "binary_detector_key": self.binary_model_key,
            "binary_thresholds": dict(self.binary_thresholds),
        }

    def validate_upload(
        self, filename: str | None, content_type: str | None, data: bytes
    ) -> str:
        """Validate uploaded image extension, MIME type, size, and magic bytes."""
        safe_name = Path(filename or "upload").name
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise UploadValidationError(
                f"Unsupported file extension '{ext or 'none'}'. Upload a JPG, JPEG, or PNG retinal image.",
                status_code=415,
            )

        if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise UploadValidationError(
                f"Unsupported content type '{content_type}'. Only JPEG and PNG images are accepted.",
                status_code=415,
            )

        if not data:
            raise UploadValidationError("Uploaded file is empty.", status_code=400)

        if len(data) > MAX_UPLOAD_BYTES:
            raise UploadValidationError(
                f"File size ({len(data) / (1024 * 1024):.1f} MB) exceeds the 15 MB limit.",
                status_code=413,
            )

        if not _has_valid_image_signature(data):
            raise UploadValidationError(
                "Invalid image file signature. File does not appear to be a valid JPEG or PNG.",
                status_code=422,
            )

        return ext

    def assess_upload_quality(
        self,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> dict[str, Any]:
        """Run CPU technical QA + Smart Image-Quality Assistant summary on an uploaded image without GPU inference."""
        ext = self.validate_upload(filename=filename, content_type=content_type, data=data)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="netrarakshak_qa_", suffix=ext, delete=False
            ) as tmp_file:
                tmp_file.write(data)
                tmp_path = Path(tmp_file.name)

            decoded = cv2.imread(str(tmp_path), cv2.IMREAD_UNCHANGED)
            if isinstance(decoded, np.ndarray) and decoded.ndim == 3 and decoded.shape[2] == 4:
                decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR)
            quality_result = assess_retinal_image_quality(decoded, thresholds=QualityThresholds())
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        quality_result["assistant"] = summarize_quality_assistant(quality_result)
        return quality_result

    def predict_upload(
        self,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> dict[str, Any]:
        """Run validated temporary-file inference without storing uploaded images."""
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded.")

        self.inference_in_progress = True
        self.last_inference_status = "inference_in_progress"
        ext = self.validate_upload(filename, content_type, data)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="netrarakshak_", suffix=ext, delete=False
            ) as tmp_file:
                tmp_file.write(data)
                tmp_path = Path(tmp_file.name)

            decoded = cv2.imread(str(tmp_path), cv2.IMREAD_COLOR)
            quality_result = assess_retinal_image_quality(decoded, thresholds=QualityThresholds())
            quality_result["assistant"] = summarize_quality_assistant(quality_result)
            if quality_result["status"] == STATUS_UNSUITABLE or not quality_result["processable"]:
                issue_msg = "; ".join(quality_result["detected_issues"]) or (
                    "Uploaded image failed technical validity checks."
                )
                raise UploadValidationError(issue_msg, status_code=422)

            dim_info = quality_result["measurements"]["dimensions"]
            width, height = int(dim_info["width"]), int(dim_info["height"])

            input_tensor = preprocess_single_image(tmp_path, self.prep_config)
            bin_input_tensor = (
                preprocess_single_image(tmp_path, self.binary_prep_config)
                if self.binary_loaded and self.binary_prep_config is not None
                else None
            )

            binary_prob: float | None = None
            with self._lock:
                gradcam_res = compute_gradcam_for_tensor(
                    model=self.model,
                    input_tensor=input_tensor,
                )
                if self.binary_loaded and self.binary_model is not None and bin_input_tensor is not None:
                    bin_dev = bin_input_tensor.to(self.device)
                    with torch.inference_mode():
                        bin_logit = self.binary_model(bin_dev).view(-1)
                        binary_prob = float(torch.sigmoid(bin_logit.float()).item())
                    del bin_dev, bin_logit
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
        except Exception:
            self.last_inference_status = "inference_failed"
            self.inference_in_progress = False
            raise
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            self.inference_in_progress = False
        self.last_inference_status = "inference_completed"

        logits_np = gradcam_res.get("logits")
        probs_np = gradcam_res.get("probabilities")
        if probs_np is None or len(probs_np) != NUM_CLASSES:
            raise RuntimeError("Model produced invalid probability scores.")
        probs = [float(x) for x in probs_np]

        if not all(isinstance(p, float) and p == p and 0.0 <= p <= 1.0 for p in probs):
            raise RuntimeError("Model produced invalid probability scores.")

        pred_idx = int(max(range(NUM_CLASSES), key=lambda i: probs[i]))
        pred_label = self.class_names.get(pred_idx, DR_CLASSES[pred_idx])
        timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prediction_id = f"NR-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"

        rendered_cam = render_gradcam_visualizations(
            original_bgr=decoded,
            cam_heatmap=gradcam_res["heatmap"],
        )

        conf_analysis = analyze_prediction_confidence(
            raw_probabilities=probs_np,
            logits=logits_np,
            calibration_params=self.calibration_params,
            thresholds=self.reliability_thresholds,
        )
        cal_summary = self.get_calibration_summary()
        conf_analysis["calibration_info"] = {**conf_analysis.get("calibration_info", {}), **cal_summary}

        reliability_res = assess_prediction_reliability(
            quality_assessment=quality_result,
            confidence_analysis=conf_analysis,
            gradcam_valid=bool(gradcam_res.get("cam_valid", False)),
            model_loaded=self.loaded,
            thresholds=self.reliability_thresholds,
        )

        # Dedicated Stage-1 Binary DR Screening assessment (separate from 5-class severity grading)
        raw_dr_mass = float(sum(probs[1:5]))
        binary_score = binary_prob if binary_prob is not None else raw_dr_mass
        no_dr_upper = float(self.binary_thresholds.get("no_dr_upper", 0.25))
        dr_lower = float(self.binary_thresholds.get("dr_detected_lower", 0.48))
        m5_caution = float(self.binary_thresholds.get("multiclass_dr_mass_caution_threshold", 0.60))

        dr_reasons: list[str] = []
        severe_qa_risk = _has_severe_quality_risk(quality_result)
        if severe_qa_risk:
            dr_reasons.append(
                f"Retinal image quality had clinically limiting artifacts ({quality_result['status']}); low-quality captures cannot safely clear 'No DR'."
            )
        elif quality_result["status"] == "WARNING":
            dr_reasons.append(
                "Mild technical QA advisory noted (retinal vessels, exposure, and field of view remain adequate)."
            )
        if reliability_res["status_code"] == "INSUFFICIENT":
            dr_reasons.append("Model reliability assessment was flagged as Insufficient prediction reliability.")

        if binary_score >= dr_lower:
            dr_status = "DR detected"
            dr_code = "DR_DETECTED"
            dr_reasons.append(
                f"Dedicated binary DR detector score ({binary_score * 100:.2f}%) exceeded the high-sensitivity screening threshold ({dr_lower * 100:.0f}%)."
            )
        elif (
            severe_qa_risk
            or reliability_res["status_code"] == "INSUFFICIENT"
            or binary_score >= no_dr_upper
            or raw_dr_mass >= m5_caution
            or pred_idx > 0
        ):
            dr_status = "Uncertain – further professional evaluation required"
            dr_code = "UNCERTAIN"
            if no_dr_upper <= binary_score < dr_lower:
                dr_reasons.append(
                    f"Binary DR detector score ({binary_score * 100:.2f}%) lies inside the borderline uncertainty band ({no_dr_upper * 100:.0f}%–{dr_lower * 100:.0f}%)."
                )
            if raw_dr_mass >= m5_caution or pred_idx > 0:
                dr_reasons.append(
                    f"Five-class grader indicated DR signal (P(1..4)={raw_dr_mass * 100:.2f}%, Class {pred_idx}); specialist confirmation advised."
                )
        else:
            dr_status = "No DR detected"
            dr_code = "NO_DR_DETECTED"
            dr_reasons.append(
                f"Both dedicated binary DR detector ({binary_score * 100:.2f}% < {no_dr_upper * 100:.0f}%) and 5-class grader agreed on No DR with adequate retinal visibility."
            )

        dr_screening = {
            "status": dr_status,
            "status_code": dr_code,
            "binary_dr_score": round(float(binary_score), 6),
            "binary_dr_percentage": round(float(binary_score) * 100.0, 2),
            "multiclass_dr_probability_mass": round(float(raw_dr_mass), 6),
            "multiclass_dr_percentage": round(float(raw_dr_mass) * 100.0, 2),
            "thresholds": dict(self.binary_thresholds),
            "binary_detector_used": bool(binary_prob is not None),
            "binary_detector_key": self.binary_model_key,
            "reasons": dr_reasons,
            "clinical_note": (
                "AI binary DR screening prioritizes sensitivity to reduce false negatives; it is NOT a medical diagnosis. "
                "Always arrange a dilated ophthalmological eye examination."
            ),
        }

        cal_scores_map = conf_analysis.get("calibrated_scores", {})
        class_scores = [
            {
                "class_id": c,
                "label": self.class_names.get(c, DR_CLASSES[c]),
                "score": float(probs[c]),
                "percentage": round(float(probs[c]) * 100.0, 2),
                "calibrated_score": float(cal_scores_map.get(DR_CLASSES[c], probs[c])),
                "calibrated_percentage": round(
                    float(cal_scores_map.get(DR_CLASSES[c], probs[c])) * 100.0, 2
                ),
            }
            for c in VALID_LABELS
        ]

        return {
            "prediction_id": prediction_id,
            "timestamp_utc": timestamp_utc,
            "image_dimensions": {"width": width, "height": height},
            "quality_assessment": quality_result,
            "predicted_class": pred_idx,
            "predicted_label": pred_label,
            "confidence": float(probs[pred_idx]),
            "confidence_percentage": round(float(probs[pred_idx]) * 100.0, 2),
            "no_dr_probability": round(float(probs[0]), 6),
            "no_dr_percentage": round(float(probs[0]) * 100.0, 2),
            "dr_screening": dr_screening,
            "class_scores": class_scores,
            "explainability": {
                "method": "Grad-CAM",
                "target_layer": gradcam_res.get("target_layer_name", "features[-1]"),
                "target_class": pred_idx,
                "target_label": pred_label,
                "cam_valid": bool(gradcam_res.get("cam_valid", False)),
                "reason": str(gradcam_res.get("reason", "")),
                "gradcam_shape": gradcam_res.get("gradcam_shape", [7, 7]),
                "dimensions": {"width": rendered_cam["width"], "height": rendered_cam["height"]},
                "overlay_alpha": rendered_cam["alpha"],
                "mean_normalized_intensity": rendered_cam["mean_normalized_intensity"],
                "peak_normalized_intensity": rendered_cam["peak_normalized_intensity"],
                "visualizations": {
                    "original_image": rendered_cam["original_data_url"],
                    "heatmap": rendered_cam["heatmap_data_url"],
                    "overlay": rendered_cam["overlay_data_url"],
                },
                "limitations_note": GRADCAM_LIMITATIONS_NOTE,
            },
            "confidence_analysis": conf_analysis,
            "reliability_assessment": reliability_res,
            "model_info": {
                "architecture": self.backbone_arch,
                "checkpoint_key": self.checkpoint_key,
                "model_version": f"aptos2019-{self.backbone_arch}-{self.checkpoint_key}-ep{self.checkpoint_epoch}",
                "checkpoint_epoch": self.checkpoint_epoch,
                "checkpoint_phase": self.checkpoint_phase,
                "input_size": list(self.prep_config.image_size),
                "fundus_preprocess": self.prep_config.fundus_preprocess,
                "device": f"{self.device} ({self.device_name})",
                "runtime": self.runtime_environment,
                "manifest_version": self.manifest_version,
                "calibration_applied": cal_summary["calibrated"],
                "calibration_temperature": cal_summary["temperature"],
                "binary_detector_key": self.binary_model_key,
            },
            "disclaimer": AI_SCREENING_DISCLAIMER,
            "safety_guidance": [
                "AI screening output only – NOT a medical diagnosis.",
                "Softmax and temperature-scaled scores are model confidence scores, not calibrated medical probabilities.",
                "Grad-CAM heatmaps show relative gradient salience for the model output and are not clinically validated lesion segmentations.",
                "A 'No DR' prediction does not guarantee the absence of retinal disease.",
                "This research prototype has limited recall for Severe NPDR (50.0%) and Proliferative DR (25.0%) on held-out test data.",
                "Do not rely on model confidence alone to determine safety; seek a qualified ophthalmologist's examination regardless of the predicted category.",
            ],
        }

    @staticmethod
    def _format_eye_comparison(
        left_eye: dict[str, Any],
        right_eye: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Build structured side-by-side Left Eye (OS) vs Right Eye (OD) comparison rows."""

        def _extract_col(eye: dict[str, Any], field: str) -> str:
            if not eye.get("provided", False) or eye.get("status") == "NOT_PROVIDED":
                return "Not Provided"
            if eye.get("status") == "FAILED":
                return "Failed / Unsuitable" if field == "image_status" else "Unavailable"
            res = eye.get("result") or {}
            dr_scr = res.get("dr_screening") or {}
            conf = res.get("confidence_analysis") or {}
            qa = res.get("quality_assessment") or {}
            rel = res.get("reliability_assessment") or {}
            if field == "image_status":
                dims = res.get("image_dimensions") or {}
                return f"Analyzed ({dims.get('width', '?')}×{dims.get('height', '?')} px)"
            if field == "dr_outcome":
                return str(dr_scr.get("status", "Uncertain"))
            if field == "predicted_grade":
                return f"Class {res.get('predicted_class')} — {res.get('predicted_label')}"
            if field == "dr_probability":
                return (
                    f"{float(dr_scr.get('binary_dr_percentage', 0.0)):.2f}% "
                    f"(5-cls P(1..4): {float(dr_scr.get('multiclass_dr_percentage', 0.0)):.2f}%)"
                )
            if field == "no_dr_probability":
                return f"{float(res.get('no_dr_percentage', 0.0)):.2f}%"
            if field == "confidence":
                return (
                    f"{conf.get('confidence_category', 'N/A')} · "
                    f"{conf.get('uncertainty_level', 'N/A')}"
                )
            if field == "image_quality":
                return str(qa.get("status", "N/A"))
            if field == "reliability":
                return str(rel.get("status", "N/A"))
            return "N/A"

        rows = [
            ("image_status", "Image status"),
            ("dr_outcome", "DR screening status"),
            ("predicted_grade", "Predicted grade"),
            ("dr_probability", "DR probability"),
            ("no_dr_probability", "No-DR probability"),
            ("confidence", "Confidence"),
            ("image_quality", "Image quality"),
            ("reliability", "Reliability"),
        ]
        return [
            {
                "key": key,
                "parameter": label,
                "left_eye": _extract_col(left_eye, key),
                "right_eye": _extract_col(right_eye, key),
            }
            for key, label in rows
        ]

    def _run_single_eye(
        self,
        eye_code: str,
        eye_label: str,
        upload: tuple[str | None, str | None, bytes] | None,
    ) -> dict[str, Any]:
        """Run completely independent inference on a single eye without cross-contamination."""
        if upload is None:
            return {
                "eye": eye_code,
                "eye_label": eye_label,
                "provided": False,
                "status": "NOT_PROVIDED",
                "label": "Not Provided",
            }
        filename, content_type, data = upload
        try:
            result = self.predict_upload(filename=filename, content_type=content_type, data=data)
            return {
                "eye": eye_code,
                "eye_label": eye_label,
                "provided": True,
                "status": "COMPLETED",
                "filename": Path(filename or f"{eye_code.lower()}.png").name,
                "result": result,
            }
        except UploadValidationError as exc:
            return {
                "eye": eye_code,
                "eye_label": eye_label,
                "provided": True,
                "status": "FAILED",
                "filename": Path(filename or f"{eye_code.lower()}.png").name,
                "error": str(exc),
                "error_code": int(exc.status_code),
                "label": "Image Unsuitable / Failed",
            }
        except Exception:
            return {
                "eye": eye_code,
                "eye_label": eye_label,
                "provided": True,
                "status": "FAILED",
                "filename": Path(filename or f"{eye_code.lower()}.png").name,
                "error": f"Inference failed while processing {eye_label}.",
                "error_code": 500,
                "label": "Analysis Failed",
            }

    @staticmethod
    def compute_bilateral_outcome(
        left_eye: dict[str, Any],
        right_eye: dict[str, Any],
    ) -> str:
        """Derive conservative overall screening status without inferring unuploaded eyes."""
        provided_eyes = [e for e in (left_eye, right_eye) if e.get("provided")]
        succeeded_eyes = [e for e in provided_eyes if e.get("status") == "COMPLETED"]
        failed_eyes = [e for e in provided_eyes if e.get("status") == "FAILED"]

        has_dr = any(
            ((e.get("result") or {}).get("dr_screening") or {}).get("status_code") == "DR_DETECTED"
            for e in succeeded_eyes
        )
        has_uncertain = any(
            ((e.get("result") or {}).get("dr_screening") or {}).get("status_code") == "UNCERTAIN"
            or ((e.get("result") or {}).get("reliability_assessment") or {}).get("status_code") != "AVAILABLE"
            for e in succeeded_eyes
        )
        partial_missing = len(provided_eyes) == 1

        if failed_eyes and succeeded_eyes:
            return "Review Required — Partial Analysis (One Eye Failed)"
        if failed_eyes and not succeeded_eyes:
            return "Review Required — Image Quality / Analysis Failed"
        if has_dr:
            return "Review Required — DR Suspected"
        if has_uncertain:
            return "Awaiting Clinical Review — Uncertain / Caution"
        if partial_missing:
            return "Incomplete Bilateral Screening (One Eye Not Provided)"
        if not provided_eyes:
            return "Pending AI Analysis"
        return "Completed — No DR Detected (Screening Only)"

    def analyze_single_eye_upload(
        self,
        eye_code: str,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> dict[str, Any]:
        """Run independent single-eye quality gate & AI inference for offline-synced captures."""
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded.")
        norm_code = str(eye_code or "").strip().upper()
        if norm_code not in ("OS", "OD"):
            raise UploadValidationError("Eye code must be 'OS' or 'OD'.", status_code=400)
        label = "Left Eye (OS)" if norm_code == "OS" else "Right Eye (OD)"
        try:
            qa = self.assess_upload_quality(filename=filename, content_type=content_type, data=data)
            if str(qa.get("status", "")).upper() == "UNSUITABLE":
                issues = "; ".join(qa.get("detected_issues") or []) or str(qa.get("summary_note") or "Unsuitable retinal image quality.")
                return {
                    "eye": norm_code,
                    "eye_label": label,
                    "provided": True,
                    "status": "FAILED",
                    "filename": Path(filename or f"{norm_code.lower()}.png").name,
                    "error": issues,
                    "error_code": 422,
                    "label": "Image Unsuitable / Failed",
                    "quality_assessment": qa,
                }
        except UploadValidationError as exc:
            return {
                "eye": norm_code,
                "eye_label": label,
                "provided": True,
                "status": "FAILED",
                "filename": Path(filename or f"{norm_code.lower()}.png").name,
                "error": str(exc),
                "error_code": int(exc.status_code),
                "label": "Image Unsuitable / Failed",
            }
        return self._run_single_eye(norm_code, label, (filename, content_type, data))

    def predict_bilateral(
        self,
        left_upload: tuple[str | None, str | None, bytes] | None = None,
        right_upload: tuple[str | None, str | None, bytes] | None = None,
        patient_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyze Left Eye (OS) and Right Eye (OD) independently and return structured bilateral results."""
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded.")
        if left_upload is None and right_upload is None:
            raise UploadValidationError(
                "Upload at least one retinal image (Left Eye OS or Right Eye OD).",
                status_code=400,
            )

        left_eye = self._run_single_eye("OS", "Left Eye (OS)", left_upload)
        right_eye = self._run_single_eye("OD", "Right Eye (OD)", right_upload)

        provided_eyes = [e for e in (left_eye, right_eye) if e.get("provided")]
        succeeded_eyes = [e for e in provided_eyes if e.get("status") == "COMPLETED"]
        failed_eyes = [e for e in provided_eyes if e.get("status") == "FAILED"]

        if not succeeded_eyes and failed_eyes:
            err_msg = "; ".join(f"{e['eye_label']}: {e['error']}" for e in failed_eyes)
            raise UploadValidationError(err_msg, status_code=int(failed_eyes[0].get("error_code", 422)))

        overall_status = self.compute_bilateral_outcome(left_eye, right_eye)

        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        screening_id = f"NRS-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        pinfo = dict(patient_info or {})
        clean_patient = {
            "patient_id": str(pinfo.get("patient_id") or screening_id).strip() or screening_id,
            "patient_name": str(pinfo.get("patient_name") or "").strip(),
            "age": str(pinfo.get("age") or "").strip(),
            "gender": str(pinfo.get("gender") or "").strip(),
            "screening_date": str(
                pinfo.get("screening_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ).strip(),
            "camera_model": str(pinfo.get("camera_model") or "").strip(),
            "notes": str(pinfo.get("notes") or "").strip(),
        }

        return {
            "screening_id": screening_id,
            "timestamp_utc": ts,
            "patient_info": clean_patient,
            "left_eye": left_eye,
            "right_eye": right_eye,
            "comparison": self._format_eye_comparison(left_eye, right_eye),
            "overall_status": overall_status,
            "runtime_info": {
                "runtime": self.runtime_environment,
                "device": f"{self.device} ({self.device_name})",
                "model_version": f"aptos2019-{self.backbone_arch}-{self.checkpoint_key}-ep{self.checkpoint_epoch}",
                "manifest_version": self.manifest_version,
                "offline_mode": os.environ.get("NETRARAKSHAK_OFFLINE", "").strip() == "1",
            },
            "disclaimer": AI_SCREENING_DISCLAIMER,
        }

    def run_stress_test_upload(
        self,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        transform_type: str,
        intensity: str | float = "moderate",
    ) -> dict[str, Any]:
        """Run a controlled in-memory robustness comparison (original vs transformed) without modifying inputs or checkpoints."""
        if not self.loaded or self.model is None:
            raise RuntimeError("Model is not loaded.")

        ext = self.validate_upload(filename=filename, content_type=content_type, data=data)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="netrarakshak_stress_", suffix=ext, delete=False
            ) as tmp_file:
                tmp_file.write(data)
                tmp_path = Path(tmp_file.name)
            orig_bgr = cv2.imread(str(tmp_path), cv2.IMREAD_COLOR)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if orig_bgr is None:
            raise UploadValidationError("Uploaded image could not be decoded.", status_code=422)

        orig_qa = assess_retinal_image_quality(orig_bgr)
        if orig_qa["status"] == STATUS_UNSUITABLE or not orig_qa["processable"]:
            raise UploadValidationError(
                "; ".join(orig_qa.get("detected_issues") or ["Original image is unsuitable for stress testing."]),
                status_code=422,
            )

        try:
            trans_bgr, transform_meta = apply_stress_transform(orig_bgr, transform_type, intensity)
        except ValueError as exc:
            raise UploadValidationError(str(exc), status_code=400) from exc

        ok_orig, orig_png = cv2.imencode(".png", orig_bgr)
        ok_trans, trans_png = cv2.imencode(".png", trans_bgr)
        if not ok_orig or not ok_trans:
            raise RuntimeError("Failed to encode stress-test image buffers.")

        # Evaluate original & transformed images independently via the standard screening pipeline
        orig_res = self.predict_upload("stress_original.png", "image/png", orig_png.tobytes())
        orig_summary = {
            "image_data_url": encode_bgr_data_url(orig_bgr),
            "ai_blocked": False,
            "predicted_class": orig_res["predicted_class"],
            "predicted_label": orig_res["predicted_label"],
            "class_scores": orig_res["class_scores"],
            "combined_dr_percentage": (orig_res.get("dr_screening") or {}).get("binary_dr_percentage"),
            "multiclass_dr_percentage": (orig_res.get("dr_screening") or {}).get("multiclass_dr_percentage"),
            "dr_status": (orig_res.get("dr_screening") or {}).get("status"),
            "confidence_percentage": orig_res["confidence_percentage"],
            "confidence_category": (orig_res.get("confidence_analysis") or {}).get("confidence_category"),
            "quality_assessment": orig_res["quality_assessment"],
        }

        trans_bytes = trans_png.tobytes()
        try:
            trans_res = self.predict_upload("stress_transformed.png", "image/png", trans_bytes)
            trans_summary = {
                "image_data_url": encode_bgr_data_url(trans_bgr),
                "ai_blocked": False,
                "predicted_class": trans_res["predicted_class"],
                "predicted_label": trans_res["predicted_label"],
                "class_scores": trans_res["class_scores"],
                "combined_dr_percentage": (trans_res.get("dr_screening") or {}).get("binary_dr_percentage"),
                "multiclass_dr_percentage": (trans_res.get("dr_screening") or {}).get("multiclass_dr_percentage"),
                "dr_status": (trans_res.get("dr_screening") or {}).get("status"),
                "confidence_percentage": trans_res["confidence_percentage"],
                "confidence_category": (trans_res.get("confidence_analysis") or {}).get("confidence_category"),
                "quality_assessment": trans_res["quality_assessment"],
            }
        except UploadValidationError as exc:
            trans_qa = assess_retinal_image_quality(trans_bgr)
            trans_qa["assistant"] = summarize_quality_assistant(trans_qa)
            trans_summary = {
                "image_data_url": encode_bgr_data_url(trans_bgr),
                "ai_blocked": True,
                "block_reason": str(exc),
                "predicted_class": None,
                "predicted_label": "Blocked by QA Gate",
                "class_scores": [],
                "combined_dr_percentage": None,
                "multiclass_dr_percentage": None,
                "dr_status": "Blocked",
                "confidence_percentage": None,
                "confidence_category": "Blocked",
                "quality_assessment": trans_qa,
            }

        dr_delta = None
        conf_delta = None
        if trans_summary["combined_dr_percentage"] is not None and orig_summary["combined_dr_percentage"] is not None:
            dr_delta = round(float(trans_summary["combined_dr_percentage"]) - float(orig_summary["combined_dr_percentage"]), 2)
        if trans_summary["confidence_percentage"] is not None and orig_summary["confidence_percentage"] is not None:
            conf_delta = round(float(trans_summary["confidence_percentage"]) - float(orig_summary["confidence_percentage"]), 2)

        return {
            "experimental_notice": (
                "EXPERIMENTAL ROBUSTNESS DEMONSTRATION ONLY — NOT CLINICAL VALIDATION. "
                "Controlled degradations test sensitivity to capture artifacts without modifying original images or model weights."
            ),
            "transform": transform_meta,
            "original": orig_summary,
            "transformed": trans_summary,
            "deltas": {
                "prediction_changed": orig_summary["predicted_class"] != trans_summary["predicted_class"],
                "combined_dr_pct_delta": dr_delta,
                "confidence_pct_delta": conf_delta,
                "quality_shifted": (orig_summary["quality_assessment"].get("status") != trans_summary["quality_assessment"].get("status")),
            },
        }
