"""CPU-based OpenCV technical retinal image quality assessment for NetraRakshak AI.

Evaluates technical image characteristics (blur, brightness/exposure, contrast,
field of view, and image dimensions/validity) before EfficientNet-B0 inference.

IMPORTANT:
  These checks compute heuristic technical image-quality metrics only.
  Technical image quality assessment != clinical image gradability, and a
  'GOOD' technical status does not guarantee medical suitability or accurate
  Diabetic Retinopathy screening.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

MIN_IMAGE_DIM: int = 32
MAX_IMAGE_DIM: int = 12000
RECOMMENDED_MIN_DIM: int = 224

STATUS_GOOD: str = "GOOD"
STATUS_WARNING: str = "WARNING"
STATUS_UNSUITABLE: str = "UNSUITABLE"

QUALITY_DISCLAIMER: str = (
    "Technical image quality assessment != clinical image gradability. "
    "A GOOD technical flag only means heuristic CV checks passed and does not "
    "guarantee medical suitability or accurate DR grading."
)


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable, documented heuristic thresholds (not clinically validated)."""

    analysis_max_dim: int = 640
    min_dim_px: int = MIN_IMAGE_DIM
    max_dim_px: int = MAX_IMAGE_DIM
    recommended_min_dim_px: int = RECOMMENDED_MIN_DIM
    max_aspect_ratio: float = 2.5

    # Blur thresholds evaluated on normalized resolution inside retinal ROI
    laplacian_var_min: float = 25.0
    tenengrad_min: float = 45.0

    # Brightness & exposure thresholds (0-255 grayscale inside ROI)
    bg_dark_threshold: int = 15
    underexposed_mean_max: float = 50.0
    overexposed_mean_min: float = 205.0
    extreme_dark_pixel_val: int = 20
    extreme_bright_pixel_val: int = 240
    max_dark_pixel_pct: float = 35.0
    max_bright_pixel_pct: float = 20.0
    max_quadrant_brightness_std: float = 42.0

    # Contrast thresholds
    min_grayscale_std: float = 22.0
    min_dynamic_range_p5_p95: float = 65.0
    min_local_contrast_std: float = 2.5

    # Field-of-view / black border thresholds
    min_foreground_ratio: float = 0.22
    max_black_border_pct: float = 78.0
    min_circularity: float = 0.45

    def to_dict(self) -> dict[str, Any]:
        """Serialize threshold configuration for API transparency."""
        return asdict(self)


def _resize_for_analysis(bgr: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale large images proportionally on CPU for scale-consistent CV metrics."""
    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    largest = max(height, width)
    if largest <= max_dim:
        return bgr
    scale = max_dim / float(largest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _compute_fov_mask(gray: np.ndarray, thresholds: QualityThresholds) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect non-black foreground mask and estimate geometric retinal field metrics."""
    total_pixels = int(gray.size)
    fg_mask = (gray >= thresholds.bg_dark_threshold).astype(np.uint8)
    fg_pixels = int(fg_mask.sum())
    fg_ratio = float(fg_pixels / max(1, total_pixels))
    black_border_pct = round((1.0 - fg_ratio) * 100.0, 2)

    circularity = 0.0
    touches_edges = 0
    center_offset_ratio = 1.0
    largest_area_ratio = 0.0

    if fg_pixels > 0:
        kernel = np.ones((5, 5), dtype=np.uint8)
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            perimeter = float(cv2.arcLength(largest, True))
            largest_area_ratio = area / float(max(1, total_pixels))
            if perimeter > 1e-6:
                circularity = min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))

            x, y, w, h = cv2.boundingRect(largest)
            img_h, img_w = gray.shape
            touches_edges = int(x <= 2) + int(y <= 2) + int(x + w >= img_w - 2) + int(y + h >= img_h - 2)

            cx = x + w / 2.0
            cy = y + h / 2.0
            dx = (cx - img_w / 2.0) / max(1.0, img_w / 2.0)
            dy = (cy - img_h / 2.0) / max(1.0, img_h / 2.0)
            center_offset_ratio = math.sqrt(dx * dx + dy * dy)

    issues: list[str] = []
    recommendations: list[str] = []
    if fg_ratio < thresholds.min_foreground_ratio:
        issues.append(
            f"Excessive dark background or missing retinal field ({black_border_pct:.1f}% dark border)."
        )
        recommendations.append(
            "Ensure the retinal fundus fills the camera frame without excessive black borders."
        )
        status = STATUS_WARNING
        label = "Excessive Black Borders / Missing Field"
    elif fg_ratio > 0.995 and circularity < thresholds.min_circularity:
        issues.append(
            "No dark border detected and circular fundus boundary is unclear (possible heavy cropping or non-fundus scene)."
        )
        recommendations.append(
            "Verify the image shows a centered retinal fundus field of view rather than a cropped or non-retinal photo."
        )
        status = STATUS_WARNING
        label = "Unclear / Cropped Field of View"
    elif circularity < thresholds.min_circularity and touches_edges >= 3:
        issues.append("Retinal field appears heavily cropped or asymmetric along frame edges.")
        recommendations.append("Recenter the retinal field of view so key anatomical structures remain visible.")
        status = STATUS_WARNING
        label = "Potentially Cropped"
    else:
        status = STATUS_GOOD
        label = "Appears Present"

    return fg_mask, {
        "status": status,
        "label": label,
        "foreground_ratio": round(fg_ratio, 4),
        "black_border_pct": black_border_pct,
        "largest_region_area_ratio": round(largest_area_ratio, 4),
        "circularity": round(circularity, 4),
        "center_offset_ratio": round(center_offset_ratio, 4),
        "edges_touched": touches_edges,
        "explanation": (
            "Estimates whether a centered foreground retinal region is present versus excessive "
            "black borders or heavy edge cropping. Note: a circular foreground mask is a geometric "
            "heuristic only and does NOT guarantee a valid medical retinal fundus image."
        ),
        "issues": issues,
        "recommendations": recommendations,
    }


def _assess_blur(
    gray: np.ndarray, fg_mask: np.ndarray, thresholds: QualityThresholds
) -> dict[str, Any]:
    """Compute Laplacian variance and Tenengrad gradient energy inside foreground ROI."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy

    use_roi = int(fg_mask.sum()) >= max(64, int(0.10 * gray.size))
    if use_roi:
        # Erode slightly so the sharp circular black-border edge does not inflate sharpness
        eroded = cv2.erode(fg_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
        roi_bool = eroded > 0 if int(eroded.sum()) >= 64 else (fg_mask > 0)
        lap_var = float(np.var(lap[roi_bool]))
        tenengrad = float(np.mean(grad_sq[roi_bool]))
    else:
        lap_var = float(np.var(lap))
        tenengrad = float(np.mean(grad_sq))

    issues: list[str] = []
    recommendations: list[str] = []
    is_blurry = (lap_var < thresholds.laplacian_var_min) or (tenengrad < thresholds.tenengrad_min)
    if is_blurry:
        status = STATUS_WARNING
        label = "Potentially Blurry"
        issues.append(
            f"Low focus sharpness detected (Laplacian variance={lap_var:.2f}, Tenengrad={tenengrad:.2f})."
        )
        recommendations.append("Recapture the retinal photograph with improved camera focus and minimal motion.")
    else:
        status = STATUS_GOOD
        label = "Acceptable Sharpness"

    return {
        "status": status,
        "label": label,
        "laplacian_variance": round(lap_var, 2),
        "tenengrad_energy": round(tenengrad, 2),
        "roi_evaluated": use_roi,
        "explanation": (
            "Measures high-frequency edge sharpness inside the retinal region using Laplacian "
            "variance and Sobel Tenengrad energy. Blurry images can obscure fine microaneurysms "
            "and exudates needed for reliable screening."
        ),
        "issues": issues,
        "recommendations": recommendations,
    }


def _assess_brightness(
    gray: np.ndarray, fg_mask: np.ndarray, thresholds: QualityThresholds
) -> dict[str, Any]:
    """Analyze grayscale brightness, dark/bright clipping, and quadrant illumination."""
    use_roi = int(fg_mask.sum()) >= max(64, int(0.15 * gray.size))
    active = gray[fg_mask > 0] if use_roi else gray.reshape(-1)

    mean_val = float(np.mean(active))
    median_val = float(np.median(active))
    full_mean = float(np.mean(gray))
    dark_pct = float(np.mean(active < thresholds.extreme_dark_pixel_val) * 100.0)
    bright_pct = float(np.mean(active > thresholds.extreme_bright_pixel_val) * 100.0)

    h, w = gray.shape
    mid_h, mid_w = max(1, h // 2), max(1, w // 2)
    quadrants = (
        (gray[:mid_h, :mid_w], fg_mask[:mid_h, :mid_w]),
        (gray[:mid_h, mid_w:], fg_mask[:mid_h, mid_w:]),
        (gray[mid_h:, :mid_w], fg_mask[mid_h:, :mid_w]),
        (gray[mid_h:, mid_w:], fg_mask[mid_h:, mid_w:]),
    )
    quad_means: list[float] = []
    for q_gray, q_mask in quadrants:
        if use_roi and int(q_mask.sum()) >= 16:
            quad_means.append(float(np.mean(q_gray[q_mask > 0])))
        elif q_gray.size > 0:
            quad_means.append(float(np.mean(q_gray)))
    quadrant_std = float(np.std(quad_means)) if len(quad_means) >= 2 else 0.0

    issues: list[str] = []
    recommendations: list[str] = []
    flags: list[str] = []

    if mean_val < thresholds.underexposed_mean_max or dark_pct > thresholds.max_dark_pixel_pct:
        flags.append("Underexposed")
        issues.append(
            f"Image appears underexposed (ROI mean={mean_val:.1f}, dark pixels={dark_pct:.1f}%)."
        )
        recommendations.append("Increase flash/illumination level and verify pupil dilation during capture.")

    if mean_val > thresholds.overexposed_mean_min or bright_pct > thresholds.max_bright_pixel_pct:
        flags.append("Overexposed")
        issues.append(
            f"Image appears overexposed (ROI mean={mean_val:.1f}, saturated pixels={bright_pct:.1f}%)."
        )
        recommendations.append("Reduce illumination intensity or flash gain to avoid clipping bright lesions.")

    if quadrant_std > thresholds.max_quadrant_brightness_std:
        flags.append("Uneven Illumination")
        issues.append(f"Uneven illumination across quadrants (quadrant std={quadrant_std:.1f}).")
        recommendations.append("Center the camera alignment to illuminate the retina evenly.")

    status = STATUS_WARNING if flags else STATUS_GOOD
    label = ", ".join(flags) if flags else "Acceptable"

    return {
        "status": status,
        "label": label,
        "mean_brightness": round(mean_val, 2),
        "median_brightness": round(median_val, 2),
        "full_frame_mean_brightness": round(full_mean, 2),
        "extremely_dark_pct": round(dark_pct, 2),
        "extremely_bright_pct": round(bright_pct, 2),
        "quadrant_brightness_std": round(quadrant_std, 2),
        "explanation": (
            "Evaluates active-region grayscale brightness, dark/saturated pixel clipping, and "
            "quadrant uniformity. Severe underexposure, overexposure, or shadowing can hide retinal lesions."
        ),
        "issues": issues,
        "recommendations": recommendations,
    }


def _assess_contrast(
    gray: np.ndarray, fg_mask: np.ndarray, thresholds: QualityThresholds
) -> dict[str, Any]:
    """Evaluate global standard deviation, dynamic range, and local contrast."""
    use_roi = int(fg_mask.sum()) >= max(64, int(0.15 * gray.size))
    active = gray[fg_mask > 0] if use_roi else gray.reshape(-1)

    global_std = float(np.std(active))
    p5 = float(np.percentile(active, 5))
    p95 = float(np.percentile(active, 95))
    dynamic_range = p95 - p5

    gray_f = gray.astype(np.float32)
    mean_local = cv2.boxFilter(gray_f, ddepth=-1, ksize=(15, 15), borderType=cv2.BORDER_REFLECT)
    sq_local = cv2.boxFilter(gray_f * gray_f, ddepth=-1, ksize=(15, 15), borderType=cv2.BORDER_REFLECT)
    local_var = np.maximum(sq_local - mean_local * mean_local, 0.0)
    local_std_map = np.sqrt(local_var)
    local_contrast = float(np.mean(local_std_map[fg_mask > 0])) if use_roi else float(np.mean(local_std_map))

    issues: list[str] = []
    recommendations: list[str] = []
    is_low_contrast = (
        global_std < thresholds.min_grayscale_std
        or dynamic_range < thresholds.min_dynamic_range_p5_p95
        or local_contrast < thresholds.min_local_contrast_std
    )
    if is_low_contrast:
        status = STATUS_WARNING
        label = "Low Contrast"
        issues.append(
            f"Low image contrast (std={global_std:.1f}, P5-P95 range={dynamic_range:.1f}, "
            f"local std={local_contrast:.2f})."
        )
        recommendations.append(
            "Improve optical clarity/illumination (e.g., check for media haze or washed-out exposure)."
        )
    else:
        status = STATUS_GOOD
        label = "Acceptable"

    return {
        "status": status,
        "label": label,
        "grayscale_std": round(global_std, 2),
        "dynamic_range_p5_p95": round(dynamic_range, 2),
        "local_contrast_std": round(local_contrast, 2),
        "explanation": (
            "Measures global intensity spread (standard deviation and 5th-95th percentile range) "
            "plus 15x15 local contrast. Low contrast reduces visibility of subtle vascular and macular changes."
        ),
        "issues": issues,
        "recommendations": recommendations,
    }


def _assess_dimensions_and_validity(
    bgr: np.ndarray | None, thresholds: QualityThresholds
) -> dict[str, Any]:
    """Check decoding validity, channels, aspect ratio, and resolution bounds."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return {
            "status": STATUS_UNSUITABLE,
            "label": "Unreadable / Empty Image",
            "width": 0,
            "height": 0,
            "channels": 0,
            "aspect_ratio": 0.0,
            "explanation": "Verifies image decoding, color channels, and resolution bounds.",
            "issues": ["Image could not be decoded or contains no pixel data."],
            "recommendations": ["Upload a valid, uncorrupted JPG, JPEG, or PNG retinal photograph."],
        }

    if bgr.ndim not in (2, 3):
        return {
            "status": STATUS_UNSUITABLE,
            "label": "Unsupported Array Shape",
            "width": 0,
            "height": 0,
            "channels": 0,
            "aspect_ratio": 0.0,
            "explanation": "Verifies image decoding, color channels, and resolution bounds.",
            "issues": [f"Unexpected image rank ({bgr.ndim}D)."],
            "recommendations": ["Upload a standard 2D RGB retinal photograph."],
        }

    height, width = int(bgr.shape[0]), int(bgr.shape[1])
    channels = int(bgr.shape[2]) if bgr.ndim == 3 else 1
    aspect = round(max(width, height) / max(1, min(width, height)), 3)

    if (
        width < thresholds.min_dim_px
        or height < thresholds.min_dim_px
        or width > thresholds.max_dim_px
        or height > thresholds.max_dim_px
    ):
        return {
            "status": STATUS_UNSUITABLE,
            "label": "Unsupported Dimensions",
            "width": width,
            "height": height,
            "channels": channels,
            "aspect_ratio": aspect,
            "explanation": "Verifies image decoding, color channels, and resolution bounds.",
            "issues": [
                f"Image dimensions ({width}x{height} px) are outside safe bounds "
                f"({thresholds.min_dim_px}–{thresholds.max_dim_px} px)."
            ],
            "recommendations": ["Upload a standard retinal image at least 224x224 px in resolution."],
        }

    issues: list[str] = []
    recommendations: list[str] = []
    if width < thresholds.recommended_min_dim_px or height < thresholds.recommended_min_dim_px:
        issues.append(
            f"Low image resolution ({width}x{height} px); upscaling to 224x224 may blur fine details."
        )
        recommendations.append("Use a higher-resolution retinal fundus image (>= 224x224 px) when available.")

    if channels == 1:
        issues.append("Single-channel grayscale image detected; color fundus information may be missing.")
        recommendations.append("Upload an RGB color retinal fundus photograph if available.")

    if aspect > thresholds.max_aspect_ratio:
        issues.append(f"Unusual aspect ratio ({aspect}:1) may indicate heavy cropping.")
        recommendations.append("Provide an uncropped square or standard fundus aspect ratio image.")

    status = STATUS_WARNING if issues else STATUS_GOOD
    label = "Acceptable" if not issues else "Dimension / Format Warning"
    return {
        "status": status,
        "label": label,
        "width": width,
        "height": height,
        "channels": channels,
        "aspect_ratio": aspect,
        "explanation": (
            "Verifies valid image decoding, RGB channels, aspect ratio, and resolution relative to "
            "the 224x224 model input size."
        ),
        "issues": issues,
        "recommendations": recommendations,
    }


def assess_retinal_image_quality(
    bgr: np.ndarray | None,
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    """Run all CPU-based technical quality checks on a decoded OpenCV image."""
    t_start = time.perf_counter()
    cfg = thresholds or QualityThresholds()

    dim_res = _assess_dimensions_and_validity(bgr, cfg)
    if dim_res["status"] == STATUS_UNSUITABLE:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return {
            "status": STATUS_UNSUITABLE,
            "processable": False,
            "processing_time_ms": elapsed_ms,
            "disclaimer": QUALITY_DISCLAIMER,
            "summary_note": "Image failed fundamental technical validity checks and cannot be screened reliably.",
            "measurements": {"dimensions": dim_res},
            "detected_issues": list(dim_res["issues"]),
            "recommendations": list(dim_res["recommendations"]),
            "warnings": [],
            "thresholds": cfg.to_dict(),
        }

    assert bgr is not None
    if bgr.ndim == 2:
        working_bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    else:
        working_bgr = bgr
    working_bgr = _resize_for_analysis(working_bgr, cfg.analysis_max_dim)
    gray = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2GRAY)

    fg_mask, fov_res = _compute_fov_mask(gray, cfg)
    blur_res = _assess_blur(gray, fg_mask, cfg)
    brightness_res = _assess_brightness(gray, fg_mask, cfg)
    contrast_res = _assess_contrast(gray, fg_mask, cfg)

    modules = (dim_res, blur_res, brightness_res, contrast_res, fov_res)
    all_issues: list[str] = []
    all_recommendations: list[str] = []
    for mod in modules:
        all_issues.extend(mod["issues"])
        for rec in mod["recommendations"]:
            if rec not in all_recommendations:
                all_recommendations.append(rec)

    has_warning = any(mod["status"] == STATUS_WARNING for mod in modules)
    overall_status = STATUS_WARNING if has_warning else STATUS_GOOD
    warnings = list(all_issues) if has_warning else []
    summary_note = (
        "One or more technical quality warnings detected. Screening proceeds with caution; "
        "consider recapturing under improved conditions."
        if has_warning
        else "No major technical quality issues detected under heuristic CV checks (not a clinical gradability guarantee)."
    )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": overall_status,
        "processable": True,
        "processing_time_ms": elapsed_ms,
        "disclaimer": QUALITY_DISCLAIMER,
        "summary_note": summary_note,
        "measurements": {
            "blur": blur_res,
            "brightness": brightness_res,
            "contrast": contrast_res,
            "field_of_view": fov_res,
            "dimensions": dim_res,
        },
        "detected_issues": all_issues,
        "recommendations": all_recommendations,
        "warnings": warnings,
        "thresholds": cfg.to_dict(),
    }


def summarize_quality_assistant(qa: dict[str, Any]) -> dict[str, Any]:
    """Build consistent plain-English parameter statuses, explanations, and retake guidance from QA output."""
    overall_status = str(qa.get("status", STATUS_UNSUITABLE)).upper()
    processable = bool(qa.get("processable", overall_status in (STATUS_GOOD, STATUS_WARNING)))
    meas = qa.get("measurements") or {}

    def _entry(
        key: str,
        label: str,
        mod: dict[str, Any] | None,
        status_label_good: str = "Good",
        fallback_issue: str = "",
        fallback_action: str = "",
    ) -> dict[str, Any]:
        if not mod:
            return {
                "key": key,
                "parameter": label,
                "status": "NOT_EVALUATED" if overall_status == STATUS_UNSUITABLE else STATUS_GOOD,
                "status_label": "Not Evaluated" if overall_status == STATUS_UNSUITABLE else status_label_good,
                "detail": "Skipped after image validity failure" if overall_status == STATUS_UNSUITABLE else "",
                "explanations": [],
                "retake_suggestions": [],
            }
        st = str(mod.get("status", STATUS_GOOD)).upper()
        st_text = (
            status_label_good
            if st == STATUS_GOOD
            else ("Unsuitable" if st == STATUS_UNSUITABLE else "Warning")
        )
        explanations: list[str] = []
        suggestions: list[str] = []
        if st != STATUS_GOOD:
            if fallback_issue:
                explanations.append(fallback_issue)
            if fallback_action:
                suggestions.append(fallback_action)
        return {
            "key": key,
            "parameter": label,
            "status": st,
            "status_label": st_text,
            "detail": str(mod.get("label", st_text)),
            "explanations": explanations,
            "retake_suggestions": suggestions,
        }

    blur = meas.get("blur")
    bright = meas.get("brightness")
    contrast = meas.get("contrast")
    fov = meas.get("field_of_view")
    dims = meas.get("dimensions")

    blur_row = _entry(
        "blur",
        "Focus / Blur",
        blur,
        status_label_good="Good",
        fallback_issue="Blur detected: The retinal image may lack sufficient sharpness.",
        fallback_action="Retake with the camera properly focused",
    )

    bright_row = _entry("brightness", "Brightness", bright, status_label_good="Good")
    if bright and str(bright.get("status", STATUS_GOOD)).upper() != STATUS_GOOD:
        b_label = str(bright.get("label", "")).lower()
        b_expl: list[str] = []
        b_act: list[str] = []
        if "underexposed" in b_label:
            b_expl.append("Low brightness: Retinal details may be difficult to distinguish.")
            b_act.append("Improve illumination and retake")
        if "overexposed" in b_label:
            b_expl.append("Overexposure: Bright regions may hide important retinal details.")
            b_act.append("Reduce excessive lighting and retake")
        if "uneven" in b_label:
            b_expl.append("Uneven illumination: Quadrant lighting differences may obscure retinal regions.")
            b_act.append("Center camera alignment to illuminate the retina evenly")
        if not b_expl:
            b_expl.append("Brightness advisory: Exposure fell outside recommended technical limits.")
            b_act.append("Adjust illumination and retake")
        bright_row["explanations"] = b_expl
        bright_row["retake_suggestions"] = b_act

    contrast_row = _entry(
        "contrast",
        "Contrast",
        contrast,
        status_label_good="Good",
        fallback_issue="Low contrast: Retinal structures may not be clearly visible.",
        fallback_action="Check camera settings and image clarity",
    )
    fov_row = _entry(
        "field_of_view",
        "Field of view",
        fov,
        status_label_good="Good",
        fallback_issue="Incomplete field of view: Part of the retinal area may be missing.",
        fallback_action="Reposition the camera to capture a more complete retinal image",
    )

    dim_st = str((dims or {}).get("status", STATUS_UNSUITABLE)).upper()
    dim_row = _entry(
        "dimensions",
        "Image validity",
        dims,
        status_label_good="Valid",
        fallback_issue=(
            "Invalid image: The uploaded image cannot be processed reliably."
            if dim_st == STATUS_UNSUITABLE
            else "Resolution or format warning: Image size or channels may limit fine vessel visibility."
        ),
        fallback_action=(
            "Upload a supported and valid retinal image"
            if dim_st == STATUS_UNSUITABLE
            else "Use a color RGB retinal image at >= 224x224 px when available"
        ),
    )

    parameters = [blur_row, bright_row, contrast_row, fov_row, dim_row]
    all_explanations: list[str] = []
    all_suggestions: list[str] = []
    for p in parameters:
        for e in p["explanations"]:
            if e not in all_explanations:
                all_explanations.append(e)
        for s in p["retake_suggestions"]:
            if s not in all_suggestions:
                all_suggestions.append(s)

    return {
        "overall_status": overall_status,
        "ready_for_analysis": processable,
        "retake_recommended": overall_status != STATUS_GOOD,
        "retake_required": overall_status == STATUS_UNSUITABLE,
        "parameters": parameters,
        "explanations": all_explanations,
        "retake_suggestions": all_suggestions,
        "technical_note": QUALITY_DISCLAIMER,
    }
