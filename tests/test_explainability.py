"""Automated Phase 8 verification tests: Grad-CAM, calibration, confidence, reliability, and API."""

from __future__ import annotations

import base64
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from src.netrarakshak.calibration import (
    CALIBRATION_DIR,
    apply_temperature_scaling,
    compute_ece,
    load_calibration_params,
)
from src.netrarakshak.config import DATA_DIR, MODELS_DIR, PROJECT_ROOT
from src.netrarakshak.explainability import (
    compute_gradcam_for_tensor,
    get_efficientnet_target_layer,
    preprocess_bgr_for_gradcam,
    render_gradcam_visualizations,
)
from src.netrarakshak.model import build_efficientnet_b0
from src.netrarakshak.quality_assessment import STATUS_GOOD, STATUS_UNSUITABLE, STATUS_WARNING
from src.netrarakshak.reliability import (
    ReliabilityThresholds,
    analyze_prediction_confidence,
    assess_prediction_reliability,
)
from src.netrarakshak.web.app import create_app

BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"
EXP4_CHECKPOINT = (
    PROJECT_ROOT / "artifacts" / "experiments" / "exp4_res300_weighted_ce_adv_aug" / "checkpoint.pt"
)
NON_TEST_SAMPLE_IMAGE = DATA_DIR / "raw" / "aptos2019" / "test_images" / "0005cfc8afb6.png"
BASELINE_CALIBRATION_PATH = CALIBRATION_DIR / "baseline_temperature.json"


def _make_synthetic_fundus_bgr(width: int = 640, height: int = 480) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cx, cy = width // 2, height // 2
    radius = int(min(width, height) * 0.44)
    cv2.circle(img, (cx, cy), radius, (52, 92, 168), -1)
    cv2.circle(img, (cx - radius // 3, cy), max(8, radius // 8), (110, 175, 230), -1)
    cv2.line(img, (cx - radius // 2, cy - 20), (cx + radius // 2, cy + 35), (25, 40, 110), 3)
    return img


class Phase8ExplainabilityTests(unittest.TestCase):
    """Comprehensive unit and integration checks for Phase 8 modules and web endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if BEST_CHECKPOINT.exists():
            ckpt = torch.load(BEST_CHECKPOINT, map_location=cls.device, weights_only=False)
            cls.model = build_efficientnet_b0(num_classes=5, pretrained=False).to(cls.device)
            cls.model.load_state_dict(ckpt["model_state_dict"])
            cls.model.eval()
            for p in cls.model.parameters():
                p.requires_grad_(False)
        else:
            cls.model = None

    def test_01_gradcam_generation_baseline_224(self) -> None:
        if self.model is None:
            self.skipTest("models/best_model.pt not present")
        bgr = _make_synthetic_fundus_bgr(640, 480)
        tensor = preprocess_bgr_for_gradcam(bgr, (224, 224))
        res = compute_gradcam_for_tensor(self.model, tensor)
        self.assertTrue(res["cam_valid"])
        self.assertEqual(res["gradcam_shape"], [7, 7])
        cam = res["heatmap"]
        self.assertEqual(cam.shape, (7, 7))
        self.assertTrue(np.all(np.isfinite(cam)))
        self.assertGreaterEqual(float(np.min(cam)), 0.0)
        self.assertLessEqual(float(np.max(cam)), 1.0)
        self.assertGreater(float(np.max(cam)), 0.0)

    def test_02_rendered_heatmap_and_overlay_preserve_original_dimensions(self) -> None:
        if self.model is None:
            self.skipTest("models/best_model.pt not present")
        for width, height in ((640, 480), (411, 523)):
            bgr = _make_synthetic_fundus_bgr(width, height)
            tensor = preprocess_bgr_for_gradcam(bgr, (224, 224))
            res = compute_gradcam_for_tensor(self.model, tensor)
            rendered = render_gradcam_visualizations(bgr, res["heatmap"])
            self.assertEqual(rendered["width"], width)
            self.assertEqual(rendered["height"], height)

            for key in ("original_png_bytes", "heatmap_png_bytes", "overlay_png_bytes"):
                arr = np.frombuffer(rendered[key], dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                self.assertEqual(decoded.shape, (height, width, 3))

    def test_03_gradcam_hook_cleanup_and_no_param_grads(self) -> None:
        if self.model is None:
            self.skipTest("models/best_model.pt not present")
        bgr = _make_synthetic_fundus_bgr(320, 240)
        tensor = preprocess_bgr_for_gradcam(bgr, (224, 224))
        target_layer = get_efficientnet_target_layer(self.model)

        self.assertEqual(len(target_layer._forward_hooks), 0)
        compute_gradcam_for_tensor(self.model, tensor)
        self.assertEqual(len(target_layer._forward_hooks), 0)
        for mod in self.model.modules():
            self.assertEqual(len(mod._forward_hooks), 0)
            self.assertEqual(len(mod._backward_hooks), 0)
        for param in self.model.parameters():
            self.assertIsNone(param.grad)

    def test_04_invalid_nonfinite_and_constant_tensor_handling(self) -> None:
        if self.model is None:
            self.skipTest("models/best_model.pt not present")
        bad_tensor = torch.full((1, 3, 224, 224), float("nan"))
        res_bad = compute_gradcam_for_tensor(self.model, bad_tensor)
        self.assertFalse(res_bad["cam_valid"])

        with self.assertRaises(ValueError):
            compute_gradcam_for_tensor(self.model, torch.zeros((3, 224, 224)))

    def test_05_repeated_gradcam_cuda_memory_stability(self) -> None:
        if self.model is None or not torch.cuda.is_available():
            self.skipTest("CUDA GPU or baseline checkpoint unavailable")
        bgr = _make_synthetic_fundus_bgr(512, 512)
        tensor = preprocess_bgr_for_gradcam(bgr, (224, 224))
        compute_gradcam_for_tensor(self.model, tensor)
        alloc_after_first = torch.cuda.memory_allocated(0)
        for _ in range(5):
            compute_gradcam_for_tensor(self.model, tensor)
        alloc_after_five = torch.cuda.memory_allocated(0)
        self.assertEqual(alloc_after_five, alloc_after_first)

    def test_06_gradcam_works_with_res300_checkpoint(self) -> None:
        if not EXP4_CHECKPOINT.exists():
            self.skipTest("exp4_res300_weighted_ce_adv_aug checkpoint not present")
        ckpt = torch.load(EXP4_CHECKPOINT, map_location=self.device, weights_only=False)
        m300 = build_efficientnet_b0(num_classes=5, pretrained=False).to(self.device)
        m300.load_state_dict(ckpt["model_state_dict"])
        m300.eval()
        for p in m300.parameters():
            p.requires_grad_(False)
        bgr = _make_synthetic_fundus_bgr(600, 450)
        tensor = preprocess_bgr_for_gradcam(bgr, (300, 300))
        res = compute_gradcam_for_tensor(m300, tensor)
        self.assertTrue(res["cam_valid"])
        self.assertEqual(res["gradcam_shape"], [10, 10])
        del m300
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_07_confidence_entropy_and_margin_calculations(self) -> None:
        uniform = [0.2, 0.2, 0.2, 0.2, 0.2]
        res_uni = analyze_prediction_confidence(uniform)
        self.assertTrue(res_uni["scores_finite"])
        self.assertAlmostEqual(res_uni["max_score"], 0.2, places=5)
        self.assertAlmostEqual(res_uni["top_two_margin"], 0.0, places=5)
        self.assertAlmostEqual(res_uni["shannon_entropy"], math.log(5.0), places=4)
        self.assertAlmostEqual(res_uni["normalized_entropy"], 1.0, places=4)
        self.assertEqual(res_uni["confidence_category"], "Lower model confidence")
        self.assertEqual(res_uni["uncertainty_level"], "High uncertainty")

        confident = [0.95, 0.02, 0.01, 0.01, 0.01]
        res_high = analyze_prediction_confidence(confident)
        self.assertAlmostEqual(res_high["top_two_margin"], 0.93, places=5)
        self.assertLess(res_high["normalized_entropy"], 0.35)
        self.assertEqual(res_high["confidence_category"], "Higher model confidence")
        self.assertEqual(res_high["uncertainty_level"], "Low uncertainty")

        invalid = [0.5, float("nan"), 0.2, 0.2, 0.1]
        res_bad = analyze_prediction_confidence(invalid)
        self.assertFalse(res_bad["scores_finite"])

    def test_08_validation_only_temperature_scaling_artifacts(self) -> None:
        self.assertTrue(
            BASELINE_CALIBRATION_PATH.exists(),
            "artifacts/calibration/baseline_temperature.json must exist from validation calibration",
        )
        cal = load_calibration_params(BASELINE_CALIBRATION_PATH)
        self.assertIsNotNone(cal)
        self.assertGreater(float(cal["temperature"]), 0.0)
        self.assertEqual(cal["val_samples"], 505)
        metrics = cal["metrics"]
        self.assertLessEqual(float(metrics["val_nll_after"]), float(metrics["val_nll_before"]))
        self.assertLessEqual(float(metrics["val_ece_after"]), float(metrics["val_ece_before"]))

        logits = np.array([3.0, 1.0, 0.0, -1.0, -2.0], dtype=np.float64)
        scaled = apply_temperature_scaling(logits, temperature=cal["temperature"], is_logits=True)
        self.assertAlmostEqual(float(np.sum(scaled)), 1.0, places=5)
        self.assertEqual(int(np.argmax(scaled)), 0)
        ece = compute_ece(scaled[None, :], np.array([0]), n_bins=5)
        self.assertGreaterEqual(ece, 0.0)

    def test_09_reliability_classification_and_minority_class_protection(self) -> None:
        thresholds = ReliabilityThresholds()
        high_conf = analyze_prediction_confidence([0.92, 0.04, 0.02, 0.01, 0.01], thresholds=thresholds)
        rel_good = assess_prediction_reliability(
            {"status": STATUS_GOOD, "quality_score": 88},
            high_conf,
            gradcam_valid=True,
            thresholds=thresholds,
        )
        self.assertEqual(rel_good["status"], "Prediction available")
        self.assertFalse(rel_good["abstention_recommended"])

        # Moderate minority class score (e.g. Severe NPDR at 0.54) should caution, NOT blindly abstain.
        minority_conf = analyze_prediction_confidence([0.05, 0.08, 0.22, 0.54, 0.11], thresholds=thresholds)
        rel_minority = assess_prediction_reliability(
            {"status": STATUS_GOOD, "quality_score": 82},
            minority_conf,
            gradcam_valid=True,
            thresholds=thresholds,
        )
        self.assertEqual(rel_minority["status"], "Prediction available with caution")
        self.assertFalse(rel_minority["abstention_recommended"])

        # Quality WARNING also triggers caution
        rel_warn = assess_prediction_reliability(
            {"status": STATUS_WARNING, "quality_score": 55},
            high_conf,
            gradcam_valid=True,
            thresholds=thresholds,
        )
        self.assertEqual(rel_warn["status"], "Prediction available with caution")

        # Quality UNSUITABLE triggers insufficient reliability / abstention
        rel_unsuit = assess_prediction_reliability(
            {"status": STATUS_UNSUITABLE, "quality_score": 22},
            high_conf,
            gradcam_valid=True,
            thresholds=thresholds,
        )
        self.assertEqual(rel_unsuit["status"], "Insufficient prediction reliability")
        self.assertTrue(rel_unsuit["abstention_recommended"])

        # Near-uniform extreme ambiguity triggers insufficient reliability
        uni_conf = analyze_prediction_confidence([0.22, 0.20, 0.20, 0.19, 0.19], thresholds=thresholds)
        rel_uni = assess_prediction_reliability(
            {"status": STATUS_GOOD, "quality_score": 85},
            uni_conf,
            gradcam_valid=True,
            thresholds=thresholds,
        )
        self.assertEqual(rel_uni["status"], "Insufficient prediction reliability")
        self.assertTrue(rel_uni["abstention_recommended"])

    def test_10_api_predict_returns_gradcam_confidence_and_reliability(self) -> None:
        if not BEST_CHECKPOINT.exists() or not NON_TEST_SAMPLE_IMAGE.exists():
            self.skipTest("Baseline checkpoint or sample image missing")
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            self.assertTrue(health["calibration_available"])
            info = client.get("/api/model-info").json()
            self.assertIn("explainability_and_reliability", info)

            raw_bytes = NON_TEST_SAMPLE_IMAGE.read_bytes()
            orig_decoded = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            orig_h, orig_w = orig_decoded.shape[:2]

            res = client.post(
                "/api/predict",
                files={"file": ("0005cfc8afb6.png", raw_bytes, "image/png")},
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()

            # Explainability dimensions match uploaded original image
            xai = payload["explainability"]
            self.assertEqual(xai["method"], "Grad-CAM")
            self.assertTrue(xai["cam_valid"])
            self.assertEqual(xai["dimensions"], {"width": orig_w, "height": orig_h})
            for vis_key in ("original_image", "heatmap", "overlay"):
                data_url = xai["visualizations"][vis_key]
                self.assertTrue(data_url.startswith("data:image/png;base64,"))
                img_bytes = base64.b64decode(data_url.split(",", 1)[1])
                img_dec = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(img_dec.shape[:2], (orig_h, orig_w))

            # Confidence & reliability payloads
            conf = payload["confidence_analysis"]
            self.assertIn(
                conf["confidence_category"],
                ("Higher model confidence", "Moderate model confidence", "Lower model confidence"),
            )
            self.assertTrue(conf["calibration_info"]["calibrated"])
            rel = payload["reliability_assessment"]
            self.assertIn(
                rel["status"],
                (
                    "Prediction available",
                    "Prediction available with caution",
                    "Insufficient prediction reliability",
                ),
            )
            self.assertNotIn("C:\\", json.dumps(payload))

            # PDF report endpoint with full explainability payload succeeds
            pdf_res = client.post(
                "/api/report/pdf",
                data={"prediction_json": json.dumps(payload)},
                files={"file": ("0005cfc8afb6.png", raw_bytes, "image/png")},
            )
            self.assertEqual(pdf_res.status_code, 200)
            self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_res.content), 3500)


if __name__ == "__main__":
    unittest.main()
