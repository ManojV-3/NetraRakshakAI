"""Prediction confidence, uncertainty, and reliability assessment for NetraRakshak AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.netrarakshak.calibration import CALIBRATION_DIR, apply_temperature_scaling
from src.netrarakshak.config import AI_SCREENING_DISCLAIMER, DR_CLASSES, NUM_CLASSES

DEFAULT_RELIABILITY_THRESHOLDS_PATH = CALIBRATION_DIR / "reliability_thresholds.json"

CONFIDENCE_DISCLAIMER = (
    "Model confidence scores and temperature-scaled scores quantify relative neural network output "
    "agreement on the validation distribution; they are not calibrated clinical probabilities or "
    "diagnostic certainty."
)
SCORE_INTERPRETATION_NOTE = CONFIDENCE_DISCLAIMER


@dataclass(frozen=True)
class ReliabilityThresholds:
    """Explicit, validation-grounded thresholds separating confidence and abstention levels."""

    # Higher vs Moderate vs Lower confidence boundaries (derived from val.csv distributions)
    higher_min_max_score: float = 0.75
    higher_max_norm_entropy: float = 0.45
    higher_min_margin: float = 0.40

    moderate_min_max_score: float = 0.50
    moderate_max_norm_entropy: float = 0.75

    # Caution triggers without rejecting valid minority predictions
    caution_norm_entropy: float = 0.65
    caution_margin: float = 0.22

    # Extreme ambiguity abstention gate (requires high entropy, tiny margin, and low max score)
    abstain_max_norm_entropy: float = 0.88
    abstain_min_margin: float = 0.08
    abstain_min_max_score: float = 0.40

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def save_reliability_thresholds(
    thresholds: ReliabilityThresholds | None = None,
    output_path: Path = DEFAULT_RELIABILITY_THRESHOLDS_PATH,
) -> Path:
    """Persist explicit reliability thresholds JSON for auditability."""
    cfg = thresholds or ReliabilityThresholds()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thresholds": cfg.to_dict(),
        "grounding": {
            "source": "artifacts/calibration/baseline_temperature.json (val.csv, n=505)",
            "val_correct_mean_max_score": 0.8481,
            "val_incorrect_mean_max_score": 0.6426,
            "val_correct_mean_margin": 0.7543,
            "val_incorrect_mean_margin": 0.4063,
            "val_correct_mean_norm_entropy": 0.2899,
            "val_incorrect_mean_norm_entropy": 0.5230,
        },
        "rationale": (
            "Calibrated against validation split (val.csv) separation between correct and incorrect "
            "predictions while preserving Severe NPDR and Proliferative DR minority-class predictions "
            "under Prediction available with caution rather than blindly abstaining."
        ),
        "test_split_used": False,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _safe_probability_vector(values: np.ndarray | list[float]) -> tuple[np.ndarray, bool]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != NUM_CLASSES or not np.all(np.isfinite(arr)):
        return np.full(NUM_CLASSES, np.nan, dtype=np.float64), False
    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(NUM_CLASSES, np.nan, dtype=np.float64), False
    return arr / total, True


def analyze_prediction_confidence(
    raw_probabilities: np.ndarray | list[float],
    logits: np.ndarray | list[float] | None = None,
    calibration_params: dict[str, Any] | None = None,
    thresholds: ReliabilityThresholds | None = None,
) -> dict[str, Any]:
    """Compute max score, Shannon entropy, top-two margin, confidence category, and uncertainty."""
    cfg = thresholds or ReliabilityThresholds()
    raw_vec, raw_ok = _safe_probability_vector(raw_probabilities)

    if not raw_ok:
        return {
            "scores_finite": False,
            "max_score": 0.0,
            "raw_max_score": 0.0,
            "top_two_margin": 0.0,
            "shannon_entropy": float(np.log(NUM_CLASSES)),
            "max_entropy": float(np.log(NUM_CLASSES)),
            "normalized_entropy": 1.0,
            "confidence_category": "Lower model confidence",
            "uncertainty_level": "High uncertainty",
            "predicted_class": None,
            "runner_up_class": None,
            "raw_scores": {},
            "calibrated_scores": {},
            "calibration_info": {
                "calibrated": False,
                "method": "none",
                "temperature": 1.0,
                "label": "Invalid scores",
            },
            "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
        }

    calibrated = False
    temperature = 1.0
    cal_vec = raw_vec

    if calibration_params and calibration_params.get("temperature") is not None:
        t_val = float(calibration_params["temperature"])
        if np.isfinite(t_val) and t_val > 0.0:
            if logits is not None and np.all(np.isfinite(np.asarray(logits, dtype=np.float64))):
                cal_candidate = apply_temperature_scaling(
                    np.asarray(logits, dtype=np.float64),
                    temperature=t_val,
                    is_logits=True,
                )
            else:
                cal_candidate = apply_temperature_scaling(raw_vec, temperature=t_val, is_logits=False)
            cal_candidate, cal_ok = _safe_probability_vector(cal_candidate)
            if cal_ok:
                cal_vec = cal_candidate
                calibrated = True
                temperature = round(t_val, 6)

    active_vec = cal_vec
    order = np.argsort(active_vec)[::-1]
    top_idx = int(order[0])
    second_idx = int(order[1])
    max_score = float(active_vec[top_idx])
    second_score = float(active_vec[second_idx])
    top_two_margin = float(max(0.0, max_score - second_score))

    clipped = np.clip(active_vec, 1e-12, 1.0)
    shannon_entropy = float(-np.sum(active_vec * np.log(clipped)))
    max_entropy = float(np.log(NUM_CLASSES))
    normalized_entropy = float(np.clip(shannon_entropy / max_entropy, 0.0, 1.0))

    if (
        max_score >= cfg.higher_min_max_score
        and normalized_entropy <= cfg.higher_max_norm_entropy
        and top_two_margin >= cfg.higher_min_margin
    ):
        confidence_category = "Higher model confidence"
        uncertainty_level = "Low uncertainty"
    elif (
        max_score >= cfg.moderate_min_max_score
        and normalized_entropy <= cfg.moderate_max_norm_entropy
    ):
        confidence_category = "Moderate model confidence"
        uncertainty_level = "Moderate uncertainty"
    else:
        confidence_category = "Lower model confidence"
        uncertainty_level = "High uncertainty"

    raw_scores_dict = {DR_CLASSES[i]: round(float(raw_vec[i]), 6) for i in range(NUM_CLASSES)}
    cal_scores_dict = {DR_CLASSES[i]: round(float(cal_vec[i]), 6) for i in range(NUM_CLASSES)}

    cal_info: dict[str, Any] = {
        "calibrated": calibrated,
        "method": "validation_temperature_scaling" if calibrated else "uncalibrated",
        "temperature": temperature,
        "label": (
            f"Validation Temperature Scaling (T={temperature:.4f})"
            if calibrated
            else "Uncalibrated raw softmax output"
        ),
    }
    if calibration_params and calibrated:
        metrics = calibration_params.get("metrics") or {}
        if "val_samples" in calibration_params:
            cal_info["val_samples"] = calibration_params["val_samples"]
        for k in ("val_ece_before", "val_ece_after", "val_nll_before", "val_nll_after", "val_brier_before", "val_brier_after"):
            if k in metrics:
                cal_info[k] = metrics[k]
            elif k in calibration_params:
                cal_info[k] = calibration_params[k]

    return {
        "scores_finite": True,
        "max_score": round(max_score, 6),
        "raw_max_score": round(float(np.max(raw_vec)), 6),
        "top_two_margin": round(top_two_margin, 6),
        "shannon_entropy": round(shannon_entropy, 6),
        "max_entropy": round(max_entropy, 6),
        "normalized_entropy": round(normalized_entropy, 6),
        "confidence_category": confidence_category,
        "uncertainty_level": uncertainty_level,
        "predicted_class": {
            "index": top_idx,
            "label": DR_CLASSES[top_idx],
            "score": round(max_score, 6),
        },
        "runner_up_class": {
            "index": second_idx,
            "label": DR_CLASSES[second_idx],
            "score": round(second_score, 6),
        },
        "raw_scores": raw_scores_dict,
        "calibrated_scores": cal_scores_dict,
        "calibration_info": cal_info,
        "confidence_disclaimer": CONFIDENCE_DISCLAIMER,
    }


def assess_prediction_reliability(
    quality_assessment: dict[str, Any] | None,
    confidence_analysis: dict[str, Any],
    gradcam_valid: bool = True,
    model_loaded: bool = True,
    thresholds: ReliabilityThresholds | None = None,
) -> dict[str, Any]:
    """Combine image quality, confidence/entropy, and explainability signals into a reliability decision."""
    cfg = thresholds or ReliabilityThresholds()
    reasons: list[str] = []
    abstain_reasons: list[str] = []
    caution_reasons: list[str] = []

    if not model_loaded:
        abstain_reasons.append("AI classification model is not loaded.")
    if not confidence_analysis.get("scores_finite", False):
        abstain_reasons.append("Model output scores were invalid or non-finite.")

    q_status = str((quality_assessment or {}).get("status", "UNKNOWN")).upper()
    q_score = (quality_assessment or {}).get("quality_score")
    if q_status == "UNSUITABLE":
        score_txt = f" (score {q_score}/100)" if q_score is not None else ""
        abstain_reasons.append(f"Retinal image quality was assessed as UNSUITABLE{score_txt}.")
    elif q_status == "WARNING":
        score_txt = f" (score {q_score}/100)" if q_score is not None else ""
        caution_reasons.append(f"Retinal image quality is suboptimal (WARNING{score_txt}).")
    elif q_status == "UNKNOWN":
        caution_reasons.append("Retinal image quality metadata was unavailable.")

    max_score = float(confidence_analysis.get("max_score", 0.0))
    norm_entropy = float(confidence_analysis.get("normalized_entropy", 1.0))
    margin = float(confidence_analysis.get("top_two_margin", 0.0))
    conf_category = str(confidence_analysis.get("confidence_category", "Lower model confidence"))

    if (
        confidence_analysis.get("scores_finite", False)
        and norm_entropy >= cfg.abstain_max_norm_entropy
        and margin < cfg.abstain_min_margin
        and max_score < cfg.abstain_min_max_score
    ):
        abstain_reasons.append(
            "Output scores are nearly uniform across multiple classes "
            f"(normalized entropy {norm_entropy:.2f}, top-two margin {margin:.2f})."
        )
    else:
        if conf_category == "Lower model confidence":
            caution_reasons.append(
                f"Lower model confidence (top score {max_score:.1%}, high uncertainty)."
            )
        elif conf_category == "Moderate model confidence":
            caution_reasons.append(
                f"Moderate model confidence (top score {max_score:.1%}); specialist review advised."
            )
        if norm_entropy > cfg.caution_norm_entropy and conf_category != "Lower model confidence":
            caution_reasons.append(
                f"Elevated prediction entropy ({norm_entropy:.2f}) indicates competing class plausibility."
            )
        if margin < cfg.caution_margin and conf_category != "Lower model confidence":
            caution_reasons.append(
                f"Narrow separation between top two DR grades (margin {margin:.1%})."
            )

    if not gradcam_valid:
        caution_reasons.append(
            "Grad-CAM spatial explanation returned an empty or negligible positive activation map."
        )

    if abstain_reasons:
        status = "Insufficient prediction reliability"
        status_code = "INSUFFICIENT"
        abstention_recommended = True
        reasons = abstain_reasons + caution_reasons
        recommended_action = (
            "Retake the retinal fundus photograph with improved focus and illumination, and "
            "refer to a qualified ophthalmologist for clinical examination."
        )
    elif caution_reasons:
        status = "Prediction available with caution"
        status_code = "CAUTION"
        abstention_recommended = False
        reasons = caution_reasons
        recommended_action = (
            "Use this screening output as an informational aid only. Schedule a comprehensive "
            "dilated fundus examination with a qualified ophthalmologist."
        )
    else:
        status = "Prediction available"
        status_code = "AVAILABLE"
        abstention_recommended = False
        reasons = [
            "Image quality passed automated checks, model output confidence is higher, and "
            "Grad-CAM explainability completed cleanly."
        ]
        recommended_action = (
            "Research screening result available. Confirm any screening impression with an "
            "ophthalmologist during routine clinical care."
        )

    return {
        "status": status,
        "status_code": status_code,
        "abstention_recommended": abstention_recommended,
        "reasons": reasons,
        "recommended_action": recommended_action,
        "quality_status": q_status,
        "confidence_category": conf_category,
        "gradcam_valid": bool(gradcam_valid),
        "medical_disclaimer": AI_SCREENING_DISCLAIMER,
    }
