"""Export trained PyTorch checkpoints to ONNX & TorchScript and verify numerical + Grad-CAM parity."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn

from src.netrarakshak.calibration import CALIBRATION_DIR
from src.netrarakshak.config import ARTIFACTS_DIR, DR_CLASSES, MODELS_DIR, NUM_CLASSES, PROCESSED_DATA_DIR, PROJECT_ROOT
from src.netrarakshak.explainability import compute_gradcam_for_tensor
from src.netrarakshak.model import build_model_by_name
from src.netrarakshak.preprocessing import PreprocessingConfig, preprocess_single_image

ANDROID_MODEL_ASSETS_DIR: Path = PROJECT_ROOT / "mobile" / "android" / "app" / "src" / "main" / "assets" / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class DualOutputEfficientNet(nn.Module):
    """Wrap torchvision EfficientNet to expose both logits and final convolutional feature maps (`features[-1]`)."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.base.features(x)
        pooled = self.base.avgpool(feat)
        flat = torch.flatten(pooled, 1)
        logits = self.base.classifier(flat)
        return logits, feat


def _compute_gradcam_from_features_and_weights(
    features: np.ndarray,
    classifier_weight: np.ndarray,
    target_class: int,
) -> np.ndarray:
    """Compute exact analytical Grad-CAM from `features[-1]` `(1, C, H, W)` and Linear weights `(K, C)`."""
    # Because `AdaptiveAvgPool2d(1) -> Linear(C, K)` follows `features[-1]` directly in eval mode,
    # d(logit_k) / d(A_{c,i,j}) == W_{k,c} / (H * W) identically.
    fmap = features[0]  # (C, H, W)
    _, h, w = fmap.shape
    alpha = classifier_weight[int(target_class)] / float(max(1, h * w))
    cam = np.tensordot(alpha, fmap, axes=(0, 0)).astype(np.float32)
    cam = np.maximum(cam, 0.0)
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax - cmin > 1e-12:
        cam = (cam - cmin) / (cmax - cmin)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)
    return cam


def export_and_validate_offline_models(
    assets_dir: Path = ANDROID_MODEL_ASSETS_DIR,
    manifest_output_path: Path = MODELS_DIR / "offline_model_manifest.json",
    parity_output_path: Path = ARTIFACTS_DIR / "offline_eval" / "parity_metrics.json",
) -> dict[str, Any]:
    """Export Stage-2 B0 (logits + features[-1]) and Stage-1 B2 binary detector to ONNX & verify parity."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    parity_output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage-2 EfficientNet-B0 checkpoint (read-only)
    s2_ckpt_path = MODELS_DIR / "best_model.pt"
    s2_ckpt = torch.load(s2_ckpt_path, map_location="cpu", weights_only=False)
    s2_prep = PreprocessingConfig.from_dict(s2_ckpt["preprocessing_config"])
    s2_arch = str(s2_ckpt.get("backbone", "efficientnet_b0"))
    s2_model = build_model_by_name(s2_arch, num_classes=int(s2_ckpt.get("num_classes", NUM_CLASSES)), pretrained=False)
    s2_model.load_state_dict(s2_ckpt["model_state_dict"])
    s2_model.eval()

    dual_s2 = DualOutputEfficientNet(s2_model).eval()
    s2_onnx_path = assets_dir / "netrarakshak_effb0_stage2.onnx"
    dummy_s2 = torch.randn(1, 3, s2_prep.image_size[0], s2_prep.image_size[1], dtype=torch.float32)
    torch.onnx.export(
        dual_s2,
        (dummy_s2,),
        str(s2_onnx_path),
        input_names=["input"],
        output_names=["logits", "features_last"],
        opset_version=18,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(s2_onnx_path)))

    # Export TorchScript mobile/JIT comparison artifact strictly to offline_eval for runtime comparison
    s2_ts_path = parity_output_path.parent / "netrarakshak_effb0_stage2_ts.pt"
    with torch.inference_mode():
        ts_mod = torch.jit.trace(dual_s2, dummy_s2)
        ts_mod.save(str(s2_ts_path))

    # Extract exact classifier head weights for analytical Grad-CAM verification on Android
    cls_linear = s2_model.classifier[1]
    w_np = cls_linear.weight.detach().cpu().numpy().astype(np.float32)
    b_np = cls_linear.bias.detach().cpu().numpy().astype(np.float32)
    head_weights_path = assets_dir / "netrarakshak_effb0_head_weights.json"
    head_weights_path.write_text(
        json.dumps(
            {
                "target_layer": "features[-1]",
                "feature_shape": [1, int(w_np.shape[1]), 7, 7],
                "num_classes": int(w_np.shape[0]),
                "weights": w_np.tolist(),
                "bias": b_np.tolist(),
            }
        ),
        encoding="utf-8",
    )

    # 2. Load Stage-1 Binary EfficientNet-B2 checkpoint (read-only)
    bin_cfg_path = CALIBRATION_DIR / "binary_screening_config.json"
    bin_cfg = json.loads(bin_cfg_path.read_text(encoding="utf-8"))
    s1_ckpt_path = PROJECT_ROOT / bin_cfg["stage1_binary_checkpoint_rel"]
    s1_ckpt = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    s1_prep = PreprocessingConfig.from_dict(s1_ckpt["preprocessing_config"])
    s1_arch = str(s1_ckpt.get("backbone", "efficientnet_b2"))
    s1_model = build_model_by_name(s1_arch, num_classes=1, pretrained=False)
    s1_model.load_state_dict(s1_ckpt["model_state_dict"])
    s1_model.eval()

    s1_onnx_path = assets_dir / "netrarakshak_effb2_stage1_binary.onnx"
    dummy_s1 = torch.randn(1, 3, s1_prep.image_size[0], s1_prep.image_size[1], dtype=torch.float32)
    torch.onnx.export(
        s1_model,
        (dummy_s1,),
        str(s1_onnx_path),
        input_names=["input"],
        output_names=["logit"],
        opset_version=18,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(s1_onnx_path)))

    # 3. Validate parity on real validation samples across all 5 classes (val.csv ONLY; never test.csv)
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    sample_rows = []
    for cls_id in range(NUM_CLASSES):
        sub = val_df[val_df["label"] == cls_id].head(5)
        for _, row in sub.iterrows():
            sample_rows.append(row)

    ort_s2 = ort.InferenceSession(str(s2_onnx_path), providers=["CPUExecutionProvider"])
    ort_s1 = ort.InferenceSession(str(s1_onnx_path), providers=["CPUExecutionProvider"])
    ts_loaded = torch.jit.load(str(s2_ts_path), map_location="cpu").eval()

    temp_data = json.loads((CALIBRATION_DIR / "baseline_temperature.json").read_text(encoding="utf-8"))
    temperature = float(temp_data["temperature"])

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    prob_diffs: list[float] = []
    max_cal_prob_diff = 0.0
    max_bin_diff = 0.0
    ts_max_logit_diff = 0.0
    cam_max_diffs: list[float] = []
    cam_corrs: list[float] = []
    agreements = 0
    per_class_total = {str(i): 0 for i in range(NUM_CLASSES)}
    per_class_agree = {str(i): 0 for i in range(NUM_CLASSES)}
    per_sample_records = []

    for row in sample_rows:
        raw_p = Path(str(row["image_path"]))
        img_path = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p)
        label = int(row["label"])
        x2 = preprocess_single_image(img_path, s2_prep)
        x1 = preprocess_single_image(img_path, s1_prep)

        t0 = time.perf_counter()
        cam_pt = compute_gradcam_for_tensor(s2_model, x2)
        pt_ms = (time.perf_counter() - t0) * 1000.0
        pt_logits = np.asarray(cam_pt["logits"], dtype=np.float64)
        pt_probs = np.asarray(cam_pt["probabilities"], dtype=np.float64)
        pt_pred = int(np.argmax(pt_probs))
        pt_cal = np.exp((pt_logits / temperature) - np.max(pt_logits / temperature))
        pt_cal /= np.sum(pt_cal)

        with torch.inference_mode():
            pt_bin = float(torch.sigmoid(s1_model(x1).view(-1)).item())
            ts_logits_t, _ = ts_loaded(x2)
            ts_max_logit_diff = max(ts_max_logit_diff, float(np.max(np.abs(pt_logits - ts_logits_t.numpy()[0]))))

        t1 = time.perf_counter()
        ort_logits_raw, ort_feat = ort_s2.run(["logits", "features_last"], {"input": x2.numpy()})
        ort_logits = ort_logits_raw[0].astype(np.float64)
        exp_l = np.exp(ort_logits - np.max(ort_logits))
        ort_probs = exp_l / np.sum(exp_l)
        ort_pred = int(np.argmax(ort_probs))
        ort_cal = np.exp((ort_logits / temperature) - np.max(ort_logits / temperature))
        ort_cal /= np.sum(ort_cal)
        ort_cam = _compute_gradcam_from_features_and_weights(ort_feat, w_np, ort_pred)
        ort_ms = (time.perf_counter() - t1) * 1000.0

        ort_bin_logit = float(ort_s1.run(["logit"], {"input": x1.numpy()})[0][0, 0])
        ort_bin = float(1.0 / (1.0 + np.exp(-ort_bin_logit)))

        logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
        cal_diff = float(np.max(np.abs(pt_cal - ort_cal)))
        bin_diff = float(abs(pt_bin - ort_bin))
        cam_diff = float(np.max(np.abs(cam_pt["heatmap"].astype(np.float32) - ort_cam)))
        corr = float(np.corrcoef(cam_pt["heatmap"].ravel(), ort_cam.ravel())[0, 1]) if cam_pt["cam_valid"] else 1.0

        max_logit_diff = max(max_logit_diff, logit_diff)
        max_prob_diff = max(max_prob_diff, prob_diff)
        prob_diffs.append(float(np.mean(np.abs(pt_probs - ort_probs))))
        max_cal_prob_diff = max(max_cal_prob_diff, cal_diff)
        max_bin_diff = max(max_bin_diff, bin_diff)
        cam_max_diffs.append(cam_diff)
        cam_corrs.append(corr)

        per_class_total[str(label)] += 1
        if pt_pred == ort_pred:
            agreements += 1
            per_class_agree[str(label)] += 1

        per_sample_records.append(
            {
                "image": Path(img_path).name,
                "true_class": label,
                "pt_pred": pt_pred,
                "ort_pred": ort_pred,
                "logit_max_abs_diff": round(logit_diff, 8),
                "prob_max_abs_diff": round(prob_diff, 8),
                "binary_prob_abs_diff": round(bin_diff, 8),
                "gradcam_max_abs_diff": round(cam_diff, 8),
                "gradcam_pearson_r": round(corr, 8),
                "pt_ms": round(pt_ms, 2),
                "ort_cpu_ms": round(ort_ms, 2),
            }
        )

    # 4. Write shared manifest `models/offline_model_manifest.json`
    manifest = {
        "manifest_version": "1.0.0",
        "export_version": "2026.12.02-1",
        "project": "NetraRakshak AI",
        "disclaimer": "AI screening output only — NOT a medical diagnosis.",
        "class_mapping": {str(k): v for k, v in DR_CLASSES.items()},
        "binary_classification": {
            "formula_multiclass": "P(DR) = P(1) + P(2) + P(3) + P(4); P(No DR) = P(0)",
            "stage1_binary_enabled": True,
            "validated_thresholds": bin_cfg["thresholds"],
            "threshold_selection_source": bin_cfg["locked_on"],
        },
        "calibration": {
            "method": temp_data["calibration_method"],
            "temperature": temperature,
            "fitted_on": temp_data["fitted_on"],
        },
        "gradcam": {
            "target_layer": "features[-1]",
            "feature_shape": [1, 1280, 7, 7],
            "method": "gradient_weighted_cam",
        },
        "models": {
            "stage2_multiclass": {
                "architecture": s2_arch,
                "epoch": int(s2_ckpt.get("epoch", 17)),
                "pytorch_checkpoint": "models/best_model.pt",
                "pytorch_sha256": _sha256(s2_ckpt_path),
                "pytorch_bytes": int(s2_ckpt_path.stat().st_size),
                "onnx_path": "mobile/android/app/src/main/assets/models/netrarakshak_effb0_stage2.onnx",
                "onnx_sha256": _sha256(s2_onnx_path),
                "onnx_bytes": int(s2_onnx_path.stat().st_size),
                "head_weights_path": "mobile/android/app/src/main/assets/models/netrarakshak_effb0_head_weights.json",
                "head_weights_sha256": _sha256(head_weights_path),
                "preprocessing": s2_prep.to_dict(),
                "input_shape": [1, 3, int(s2_prep.image_size[0]), int(s2_prep.image_size[1])],
                "input_layout": "NCHW",
                "channel_order": "RGB",
                "resize_method": "cv2.INTER_AREA",
            },
            "stage1_binary": {
                "architecture": s1_arch,
                "epoch": int(s1_ckpt.get("epoch", 8)),
                "pytorch_checkpoint": bin_cfg["stage1_binary_checkpoint_rel"],
                "pytorch_sha256": _sha256(s1_ckpt_path),
                "pytorch_bytes": int(s1_ckpt_path.stat().st_size),
                "onnx_path": "mobile/android/app/src/main/assets/models/netrarakshak_effb2_stage1_binary.onnx",
                "onnx_sha256": _sha256(s1_onnx_path),
                "onnx_bytes": int(s1_onnx_path.stat().st_size),
                "preprocessing": s1_prep.to_dict(),
                "input_shape": [1, 3, int(s1_prep.image_size[0]), int(s1_prep.image_size[1])],
                "input_layout": "NCHW",
                "channel_order": "RGB",
                "resize_method": "cv2.INTER_AREA",
            },
        },
        "supported_runtimes": [
            "Windows Local PyTorch (CPU/CUDA)",
            "Android Local ONNX Runtime Mobile (CPU)",
        ],
    }
    manifest_output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save Android-bundled copy of manifest & quality/calibration configs into assets/models/
    (assets_dir / "offline_model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (assets_dir / "binary_screening_config.json").write_text(bin_cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (assets_dir / "baseline_temperature.json").write_text(json.dumps(temp_data, indent=2), encoding="utf-8")

    n_samples = len(sample_rows)
    parity_summary = {
        "samples_tested": n_samples,
        "dataset_split": "data/processed/val.csv (strictly non-test)",
        "max_abs_logit_diff": round(max_logit_diff, 8),
        "ts_max_abs_logit_diff": round(ts_max_logit_diff, 8),
        "max_abs_prob_diff": round(max_prob_diff, 8),
        "mean_abs_prob_diff": round(float(np.mean(prob_diffs)), 8),
        "max_abs_calibrated_prob_diff": round(max_cal_prob_diff, 8),
        "max_abs_binary_prob_diff": round(max_bin_diff, 8),
        "prediction_agreement_pct": round((agreements / max(1, n_samples)) * 100.0, 2),
        "per_class_agreement": {
            str(i): f"{per_class_agree[str(i)]}/{per_class_total[str(i)]}" for i in range(NUM_CLASSES)
        },
        "gradcam_max_abs_heatmap_diff": round(float(np.max(cam_max_diffs)), 8),
        "gradcam_min_pearson_r": round(float(np.min(cam_corrs)), 8),
        "s2_onnx_size_mb": round(s2_onnx_path.stat().st_size / (1024 * 1024), 2),
        "s1_onnx_size_mb": round(s1_onnx_path.stat().st_size / (1024 * 1024), 2),
        "s2_torchscript_size_mb": round(s2_ts_path.stat().st_size / (1024 * 1024), 2),
        "samples": per_sample_records,
    }
    parity_output_path.write_text(json.dumps(parity_summary, indent=2), encoding="utf-8")
    return parity_summary


if __name__ == "__main__":
    summary = export_and_validate_offline_models()
    print(json.dumps(summary, indent=2))
