"""Grad-CAM explainability utilities for NetraRakshak AI (EfficientNet-B0)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.netrarakshak.config import DR_CLASSES, IMAGENET_MEAN, IMAGENET_STD

GRADCAM_LIMITATIONS_NOTE = (
    "Grad-CAM visualizations indicate image regions with higher gradient contribution to the "
    "selected model output score. They do not represent clinical lesion segmentation, medical "
    "diagnosis, or clinically validated anatomical localization."
)


def get_efficientnet_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional activation block of torchvision EfficientNet-B0."""
    features = getattr(model, "features", None)
    if isinstance(features, nn.Sequential) and len(features) > 0:
        return features[-1]

    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Unable to locate a target convolutional layer for Grad-CAM.")
    return last_conv


def preprocess_bgr_for_gradcam(
    bgr_image: np.ndarray,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Convert an in-memory BGR image into a normalized NCHW float32 tensor matching inference."""
    if bgr_image is None or bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError("Expected a non-empty 3-channel BGR image for Grad-CAM.")

    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    target_h, target_w = int(image_size[0]), int(image_size[1])
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (arr - mean) / std
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor


def compute_gradcam_for_tensor(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
) -> dict[str, Any]:
    """Compute a normalized [0, 1] Grad-CAM heatmap without retaining hooks or parameter grads."""
    if model is None:
        raise ValueError("Model instance is required for Grad-CAM.")
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(
            f"Grad-CAM expects a single image tensor of shape (1, C, H, W); got {tuple(input_tensor.shape)}."
        )
    if not torch.isfinite(input_tensor).all():
        return {
            "cam_valid": False,
            "reason": "Input tensor contains non-finite values.",
            "heatmap": np.zeros((7, 7), dtype=np.float32),
            "target_class": target_class if target_class is not None else 0,
            "logits": None,
            "gradcam_shape": [0, 0],
            "target_layer_name": "",
        }

    layer = target_layer if target_layer is not None else get_efficientnet_target_layer(model)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    # Temporarily ensure model weights do not accumulate .grad buffers while computing input/activation grads.
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    for param in model.parameters():
        if param.requires_grad:
            param.requires_grad_(False)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    grad_handle = None
    fwd_handle = None

    def _capture_grad(grad: torch.Tensor) -> None:
        gradients.append(grad.detach())

    def _forward_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal grad_handle
        activations.append(output.detach())
        if output.requires_grad:
            grad_handle = output.register_hook(_capture_grad)

    x: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    cam_tensor: torch.Tensor | None = None

    try:
        fwd_handle = layer.register_forward_hook(_forward_hook)
        with torch.enable_grad():
            x = input_tensor.to(device=device, dtype=torch.float32).detach().clone()
            x.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(x)
            if not torch.isfinite(logits).all():
                return {
                    "cam_valid": False,
                    "reason": "Model logits contain non-finite values.",
                    "heatmap": np.zeros((7, 7), dtype=np.float32),
                    "target_class": target_class if target_class is not None else 0,
                    "logits": None,
                    "gradcam_shape": [7, 7],
                    "target_layer_name": layer.__class__.__name__,
                }

            probs = torch.softmax(logits.detach(), dim=1)
            pred_idx = int(torch.argmax(probs[0]).item()) if target_class is None else int(target_class)
            if pred_idx < 0 or pred_idx >= logits.shape[1]:
                raise ValueError(f"target_class {pred_idx} is out of range for {logits.shape[1]} classes.")

            target_logit = logits[0, pred_idx]
            target_logit.backward()

        logits_np = logits.detach().cpu().numpy()[0].astype(np.float64)
        probs_np = torch.softmax(logits.detach(), dim=1).cpu().numpy()[0].astype(np.float64)

        if not activations or not gradients:
            return {
                "cam_valid": False,
                "reason": "Grad-CAM hooks did not capture activations or gradients.",
                "heatmap": np.zeros((7, 7), dtype=np.float32),
                "target_class": pred_idx,
                "target_label": DR_CLASSES.get(pred_idx, str(pred_idx)),
                "logits": logits_np,
                "probabilities": probs_np,
                "gradcam_shape": [7, 7],
                "target_layer_name": layer.__class__.__name__,
            }

        act = activations[0]
        grad = gradients[0]
        if not torch.isfinite(act).all() or not torch.isfinite(grad).all():
            return {
                "cam_valid": False,
                "reason": "Captured Grad-CAM activations or gradients contain non-finite values.",
                "heatmap": np.zeros(tuple(act.shape[-2:]), dtype=np.float32),
                "target_class": pred_idx,
                "target_label": DR_CLASSES.get(pred_idx, str(pred_idx)),
                "logits": logits_np,
                "probabilities": probs_np,
                "gradcam_shape": [int(act.shape[-2]), int(act.shape[-1])],
                "target_layer_name": layer.__class__.__name__,
            }

        grad_abs_max = float(grad.abs().max().item())
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam_tensor = torch.relu((weights * act).sum(dim=1).squeeze(0))
        cam_np = cam_tensor.detach().cpu().numpy().astype(np.float32)

        cam_min = float(np.min(cam_np))
        cam_max = float(np.max(cam_np))
        cam_span = cam_max - cam_min

        if grad_abs_max <= 1e-12 or cam_max <= 1e-8 or cam_span <= 1e-8:
            # All-zero positive contribution: return zero map and surface non-informative CAM flag safely.
            normalized_cam = np.zeros_like(cam_np, dtype=np.float32)
            cam_valid = False
            reason = (
                "Positive spatial gradient contribution was negligible for this output class; "
                "empty activation map returned."
            )
        else:
            normalized_cam = np.clip((cam_np - cam_min) / (cam_span + 1e-8), 0.0, 1.0).astype(np.float32)
            cam_valid = True
            reason = "Grad-CAM computed cleanly from final convolutional block."

        return {
            "cam_valid": cam_valid,
            "reason": reason,
            "heatmap": normalized_cam,
            "target_class": pred_idx,
            "target_label": DR_CLASSES.get(pred_idx, str(pred_idx)),
            "logits": logits_np,
            "probabilities": probs_np,
            "gradcam_shape": [int(normalized_cam.shape[0]), int(normalized_cam.shape[1])],
            "target_layer_name": f"features[-1] ({layer.__class__.__name__})",
            "max_activation_intensity": round(cam_max, 6),
        }
    finally:
        if grad_handle is not None:
            grad_handle.remove()
        if fwd_handle is not None:
            fwd_handle.remove()
        activations.clear()
        gradients.clear()
        del x, logits, cam_tensor
        for param, req in zip(model.parameters(), saved_req_grad):
            if param.requires_grad != req:
                param.requires_grad_(req)
        if was_training:
            model.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _encode_png_and_data_url(bgr_image: np.ndarray) -> tuple[bytes, str]:
    ok, buf = cv2.imencode(".png", bgr_image)
    if not ok:
        raise ValueError("Failed to encode Grad-CAM visualization image as PNG.")
    raw_bytes = buf.tobytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return raw_bytes, f"data:image/png;base64,{b64}"


def render_gradcam_visualizations(
    original_bgr: np.ndarray,
    cam_heatmap: np.ndarray,
    alpha: float = 0.42,
) -> dict[str, Any]:
    """Render Original, Heatmap, and Overlay PNGs preserving exact uploaded image dimensions."""
    if original_bgr is None or original_bgr.ndim != 3 or original_bgr.shape[2] != 3:
        raise ValueError("original_bgr must be a non-empty 3-channel BGR image.")
    if cam_heatmap is None or cam_heatmap.ndim != 2:
        raise ValueError("cam_heatmap must be a 2D array.")

    orig_h, orig_w = int(original_bgr.shape[0]), int(original_bgr.shape[1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("Uploaded image has non-positive dimensions.")

    cam_clean = np.nan_to_num(cam_heatmap.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    cam_clean = np.clip(cam_clean, 0.0, 1.0)
    cam_resized = cv2.resize(cam_clean, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    cam_uint8 = np.uint8(np.round(cam_resized * 255.0))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    blend_alpha = float(np.clip(alpha, 0.1, 0.85))
    overlay_bgr = cv2.addWeighted(original_bgr, 1.0 - blend_alpha, heatmap_bgr, blend_alpha, 0.0)

    original_png_bytes, original_data_url = _encode_png_and_data_url(original_bgr)
    heatmap_png_bytes, heatmap_data_url = _encode_png_and_data_url(heatmap_bgr)
    overlay_png_bytes, overlay_data_url = _encode_png_and_data_url(overlay_bgr)

    return {
        "width": orig_w,
        "height": orig_h,
        "alpha": round(blend_alpha, 2),
        "original_data_url": original_data_url,
        "heatmap_data_url": heatmap_data_url,
        "overlay_data_url": overlay_data_url,
        "original_png_bytes": original_png_bytes,
        "heatmap_png_bytes": heatmap_png_bytes,
        "overlay_png_bytes": overlay_png_bytes,
        "mean_normalized_intensity": round(float(np.mean(cam_resized)), 4),
        "peak_normalized_intensity": round(float(np.max(cam_resized)), 4),
    }


def save_gradcam_artifacts(
    rendered: dict[str, Any],
    output_dir: Path,
    stem: str = "gradcam",
) -> dict[str, str]:
    """Optional helper to write original/heatmap/overlay PNG files to disk for verification."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in ("original", "heatmap", "overlay"):
        target = output_dir / f"{stem}_{key}.png"
        target.write_bytes(rendered[f"{key}_png_bytes"])
        paths[key] = str(target)
    return paths
