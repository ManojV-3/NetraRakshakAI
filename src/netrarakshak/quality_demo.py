"""Controlled image quality degradations, stress transformations, and demonstration generator."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.netrarakshak.config import RAW_APTOS_DIR
from src.netrarakshak.quality_assessment import (
    assess_retinal_image_quality,
    summarize_quality_assistant,
)

DEMO_REFERENCE_IMAGE: Path = RAW_APTOS_DIR / "train_images" / "2b2f5a0f880d.png"

TRANSFORM_LABELS: dict[str, str] = {
    "blur": "Defocus Blur",
    "dark_exposure": "Dark / Underexposure",
    "bright_exposure": "Overexposure",
    "glare": "Specular Glare Artifact",
    "noise": "Sensor Speckle Noise",
    "jpeg_compression": "Heavy JPEG Compression",
}

INTENSITY_LEVELS: dict[str, float] = {
    "mild": 0.35,
    "moderate": 0.65,
    "severe": 0.95,
}


def encode_bgr_data_url(bgr: np.ndarray, max_dim: int = 440) -> str:
    """Encode an OpenCV BGR array into a clean base64 PNG data URL for read-only UI preview."""
    h, w = bgr.shape[:2]
    largest = max(h, w)
    if largest > max_dim:
        scale = max_dim / float(largest)
        resized = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = bgr
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("Failed to encode demonstration PNG preview.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def apply_stress_transform(
    bgr: np.ndarray,
    transform_type: str,
    intensity: str | float = "moderate",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a deterministic, non-destructive quality/robustness perturbation in memory."""
    if isinstance(intensity, (int, float)):
        sev = float(np.clip(float(intensity), 0.1, 1.0))
        level_name = f"custom ({sev:.2f})"
    else:
        key = str(intensity or "moderate").strip().lower()
        sev = INTENSITY_LEVELS.get(key, 0.65)
        level_name = key if key in INTENSITY_LEVELS else "moderate"

    t_type = str(transform_type or "").strip().lower()
    src = bgr.copy()
    h, w = src.shape[:2]
    rng = np.random.default_rng(2026)

    if t_type == "blur":
        k = int(round(9 + sev * 26))
        if k % 2 == 0:
            k += 1
        sigma = 2.0 + sev * 8.0
        out = cv2.GaussianBlur(src, (k, k), sigma)
        desc = f"Gaussian defocus blur (kernel={k}x{k}, sigma={sigma:.1f})"
    elif t_type == "dark_exposure":
        scale = max(0.08, 0.55 - 0.42 * sev)
        out = np.clip(src.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        desc = f"Attenuated brightness gain (scale={scale:.2f}x)"
    elif t_type == "bright_exposure":
        gain = 1.35 + 1.15 * sev
        offset = 45.0 + 75.0 * sev
        # Keep retinal circular mask contrast low while washing out fundus detail
        out = np.clip(src.astype(np.float32) * gain + offset, 0, 255).astype(np.uint8)
        desc = f"Overexposed luminance shift (gain={gain:.2f}x, offset=+{offset:.0f})"
    elif t_type == "glare":
        out = src.astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        cx = int(w * 0.62)
        cy = int(h * 0.38)
        rad = max(20.0, min(h, w) * (0.16 + 0.16 * sev))
        dist_sq = ((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (rad ** 2))
        spot = np.exp(-dist_sq) * (150.0 + 135.0 * sev)
        for ch in range(3):
            out[:, :, ch] += spot
        out = np.clip(out, 0, 255).astype(np.uint8)
        desc = f"Localized bright glare hotspot (radius={rad:.0f}px, intensity={sev:.2f})"
    elif t_type == "noise":
        std = 14.0 + 46.0 * sev
        noise = rng.normal(0.0, std, size=src.shape).astype(np.float32)
        out = np.clip(src.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        desc = f"Zero-mean Gaussian sensor speckle noise (std={std:.1f})"
    elif t_type == "jpeg_compression":
        q = max(4, int(round(38 - 32 * sev)))
        ok, enc = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("JPEG compression encoding failed.")
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is None:
            raise RuntimeError("JPEG decompression failed.")
        out = dec
        desc = f"Heavy lossy JPEG compression (quality={q}/100)"
    else:
        raise ValueError(
            f"Unsupported transform_type '{transform_type}'. "
            f"Choose one of: {', '.join(TRANSFORM_LABELS.keys())}."
        )

    return out, {
        "transform_type": t_type,
        "transform_label": TRANSFORM_LABELS[t_type],
        "intensity": level_name,
        "severity": round(sev, 3),
        "description": desc,
    }


def _fallback_synthetic_demo_fundus(size: int = 448, radius: int = 190) -> np.ndarray:
    """Fallback synthetic fundus-like fixture only if raw APTOS sample is absent on disk."""
    bg_color = (45, 95, 165)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    mask = dist <= radius
    falloff = np.clip(1.45 - 0.85 * (dist / max(1.0, float(radius))), 0.40, 1.45)
    for ch in range(3):
        channel_vals = np.clip(bg_color[ch] * falloff, 0, 255).astype(np.uint8)
        img[mask, ch] = channel_vals[mask]
    rng = np.random.default_rng(42)
    for _ in range(45):
        angle = float(rng.uniform(0, 2 * np.pi))
        r1 = int(rng.uniform(15, radius * 0.4))
        r2 = int(rng.uniform(radius * 0.45, radius * 0.9))
        p1 = (int(center[0] + r1 * np.cos(angle)), int(center[1] + r1 * np.sin(angle)))
        p2 = (int(center[0] + r2 * np.cos(angle + 0.15)), int(center[1] + r2 * np.sin(angle + 0.15)))
        cv2.line(img, p1, p2, (20, 55, 110), 2)
    cv2.circle(img, (center[0] + 60, center[1] - 10), 28, (140, 190, 235), -1)
    return img


def build_quality_demonstration_payload() -> dict[str, Any]:
    """Generate clearly labelled Before/After image-quality demonstration cards using live Phase 6 QA."""
    if DEMO_REFERENCE_IMAGE.exists():
        raw_ref = cv2.imread(str(DEMO_REFERENCE_IMAGE), cv2.IMREAD_COLOR)
        ref_source = "APTOS 2019 Validation Sample (2b2f5a0f880d.png — Demonstration Reference Only, Not a Live Patient Record)"
    else:
        raw_ref = None
        ref_source = "Synthetic Fundus Reference (Demonstration Only, Not a Patient Record)"

    if raw_ref is None:
        raw_ref = _fallback_synthetic_demo_fundus()

    # Work at 512px max width for crisp, fast demonstration previews
    h, w = raw_ref.shape[:2]
    if max(h, w) > 512:
        sc = 512.0 / float(max(h, w))
        base_bgr = cv2.resize(
            raw_ref,
            (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        base_bgr = raw_ref.copy()

    specs: list[dict[str, Any]] = [
        {
            "key": "clear",
            "title": "Clear Retinal Image (Reference)",
            "transform": None,
            "why_recapture": (
                "Vascular arcades, optic disc margins, and background luminance pass technical sharpness, "
                "brightness, contrast, and field-of-view checks cleanly. Ready for AI screening."
            ),
        },
        {
            "key": "blur",
            "title": "Blurred Image (Defocus / Motion)",
            "transform": ("blur", 0.78),
            "why_recapture": (
                "Defocus or patient eye motion washes out high-frequency vascular edges and fine microaneurysms, "
                "causing false-negative lesion misses or unreliable grading. Requires focus adjustment and recapture."
            ),
        },
        {
            "key": "dark_exposure",
            "title": "Dark / Underexposed Image",
            "transform": ("dark_exposure", 0.85),
            "why_recapture": (
                "Insufficient flash illumination hides macular and peripheral hemorrhages inside crushed dark pixel "
                "values. Requires higher illumination / pupil dilation check and recapture."
            ),
        },
        {
            "key": "bright_exposure",
            "title": "Overexposed Image",
            "transform": ("bright_exposure", 0.85),
            "why_recapture": (
                "Excessive flash gain clips bright fundus intensities toward white saturation, masking hard exudates, "
                "optic disc boundaries, and neovascular tufts. Reduce flash intensity and retake."
            ),
        },
        {
            "key": "glare",
            "title": "Image with Specular Glare",
            "transform": ("glare", 0.90),
            "why_recapture": (
                "Localized corneal/lens reflection creates uneven quadrant illumination and saturated glare artifacts "
                "that obscure underlying retinal pathology. Reposition alignment/chin-rest and recapture."
            ),
        },
        {
            "key": "noise",
            "title": "Image with Sensor Noise",
            "transform": ("noise", 0.80),
            "why_recapture": (
                "High ISO gain or electronic sensor speckle injects artificial grain across the retina that can mimic "
                "small exudates/microaneurysms or distort neural-network gradient attribution. Recapture at lower gain."
            ),
        },
    ]

    examples: list[dict[str, Any]] = []
    for item in specs:
        if item["transform"] is None:
            img_bgr = base_bgr
            t_info = {"description": "Unmodified reference retinal photograph", "intensity": "baseline"}
        else:
            t_type, sev = item["transform"]
            img_bgr, t_info = apply_stress_transform(base_bgr, t_type, sev)

        qa = assess_retinal_image_quality(img_bgr)
        asst = summarize_quality_assistant(qa)
        meas = qa.get("measurements") or {}
        examples.append(
            {
                "key": item["key"],
                "title": item["title"],
                "demo_label": "DEMONSTRATION EXAMPLE — NOT A PATIENT RECORD",
                "image_data_url": encode_bgr_data_url(img_bgr),
                "transform_description": t_info["description"],
                "why_recapture": item["why_recapture"],
                "quality_status": qa["status"],
                "ready_for_analysis": asst["ready_for_analysis"],
                "parameters": asst["parameters"],
                "explanations": asst["explanations"],
                "retake_suggestions": asst["retake_suggestions"],
                "key_metrics": {
                    "laplacian_var": (meas.get("blur") or {}).get("laplacian_variance"),
                    "mean_brightness": (meas.get("brightness") or {}).get("mean_brightness"),
                    "quadrant_std": (meas.get("brightness") or {}).get("quadrant_brightness_std"),
                    "grayscale_std": (meas.get("contrast") or {}).get("grayscale_std"),
                    "foreground_ratio": (meas.get("field_of_view") or {}).get("foreground_ratio"),
                },
            }
        )

    return {
        "title": "Image Quality Demonstration (Before & After Recapture Reference)",
        "reference_source": ref_source,
        "disclaimer": (
            "Controlled demonstration examples generated from a single reference sample for operator training. "
            "Not fabricated patient records; technical quality metrics != clinical retinal gradability."
        ),
        "examples": examples,
    }
