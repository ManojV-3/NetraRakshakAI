"""Phase 9 verification tests: Binary DR detection, two-stage safety rules, CPU/GPU, and UI/API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from src.netrarakshak.binary_eval import (
    compute_binary_metrics,
    compute_dr_probability_mass,
    derive_binary_labels,
)
from src.netrarakshak.config import ARTIFACTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.netrarakshak.model import BinaryFocalWithLogitsLoss, build_model_by_name
from src.netrarakshak.preprocessing import PreprocessingConfig, preprocess_single_image
from src.netrarakshak.quality_assessment import STATUS_WARNING
from src.netrarakshak.web.app import create_app
from src.netrarakshak.web.inference_service import DRScreeningService

BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"
STAGE1_BINARY_CKPT = (
    ARTIFACTS_DIR / "experiments" / "phase9_bin_effb2_sqcrop_300" / "checkpoint.pt"
)
VAL_CSV = PROCESSED_DATA_DIR / "val.csv"


class Phase9BinaryDetectionTests(unittest.TestCase):
    """Verify binary DR metrics, preprocessing parity, safeguards, API, CPU/GPU, and PDF."""

    def test_01_binary_metric_helpers_and_focal_loss(self) -> None:
        y5 = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
        ybin = derive_binary_labels(y5)
        self.assertEqual(ybin.tolist(), [0, 0, 1, 1, 1, 1])

        probs5 = np.array(
            [
                [0.85, 0.05, 0.05, 0.03, 0.02],
                [0.34, 0.25, 0.25, 0.10, 0.06],  # argmax=0 yet P(DR)=0.66!
                [0.10, 0.70, 0.15, 0.03, 0.02],
                [0.05, 0.15, 0.65, 0.10, 0.05],
                [0.02, 0.05, 0.20, 0.60, 0.13],
                [0.01, 0.02, 0.10, 0.22, 0.65],
            ],
            dtype=np.float64,
        )
        p_dr = compute_dr_probability_mass(probs5)
        self.assertAlmostEqual(float(p_dr[1]), 0.66, places=6)
        m = compute_binary_metrics(ybin, p_dr, threshold=0.50)
        self.assertEqual(m["sensitivity"], 1.0)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["fp"], 1)

        loss_fn = BinaryFocalWithLogitsLoss(gamma=2.0, pos_weight=1.35)
        loss = loss_fn(torch.tensor([1.5, -1.2]), torch.tensor([1.0, 0.0]))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)

    def test_02_fundus_crop_and_ben_graham_preprocessing_determinism(self) -> None:
        val_df = pd.read_csv(VAL_CSV)
        sample_img = Path(str(val_df.iloc[0]["image_path"]))
        for mode in ("none", "square_crop", "ben_graham"):
            cfg = PreprocessingConfig(image_size=(300, 300), fundus_preprocess=mode)
            t1 = preprocess_single_image(sample_img, cfg)
            t2 = preprocess_single_image(sample_img, cfg)
            self.assertEqual(tuple(t1.shape), (1, 3, 300, 300))
            self.assertTrue(torch.equal(t1, t2))
            self.assertTrue(torch.isfinite(t1).all())

    def test_03_all_five_classes_known_validation_samples_and_no_dr_clear(self) -> None:
        if not BEST_CHECKPOINT.exists() or not STAGE1_BINARY_CKPT.exists() or not VAL_CSV.exists():
            self.skipTest("Checkpoints or val.csv missing")

        val_df = pd.read_csv(VAL_CSV)
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            self.assertTrue(health["binary_detector_loaded"])
            self.assertEqual(health["binary_detector_key"], "phase9_bin_effb2_sqcrop_300")

            # Verify one known clean image from each class 0..4 (picking median/typical file from val.csv)
            for cls_id in range(5):
                row = val_df[val_df["label"] == cls_id].iloc[0]
                img_bytes = Path(str(row["image_path"])).read_bytes()
                res = client.post(
                    "/api/predict",
                    files={"file": (f"val_cls{cls_id}.png", img_bytes, "image/png")},
                )
                self.assertEqual(res.status_code, 200)
                payload = res.json()
                self.assertIn("dr_screening", payload)
                dr = payload["dr_screening"]
                if cls_id >= 1:
                    # Known DR classes should NEVER be falsely cleared as "No DR detected"
                    self.assertNotEqual(dr["status"], "No DR detected", f"Class {cls_id} falsely cleared!")
                else:
                    self.assertEqual(dr["status"], "No DR detected")

    def test_04_low_quality_image_never_presented_as_no_dr(self) -> None:
        if not BEST_CHECKPOINT.exists():
            self.skipTest("Baseline checkpoint missing")
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            dark_img = np.full((256, 256, 3), 24, dtype=np.uint8)
            _, dark_png = cv2.imencode(".png", dark_img)
            res_dark = client.post(
                "/api/predict",
                files={"file": ("dark_low_quality.png", dark_png.tobytes(), "image/png")},
            )
            self.assertEqual(res_dark.status_code, 200)
            payload_dark = res_dark.json()
            self.assertEqual(payload_dark["quality_assessment"]["status"], STATUS_WARNING)
            self.assertNotEqual(payload_dark["dr_screening"]["status"], "No DR detected")

            flat_img = np.full((256, 256, 3), 125, dtype=np.uint8)
            _, flat_png = cv2.imencode(".png", flat_img)
            res_flat = client.post(
                "/api/predict",
                files={"file": ("flat_blurry_low_quality.png", flat_png.tobytes(), "image/png")},
            )
            self.assertEqual(res_flat.status_code, 200)
            payload_flat = res_flat.json()
            self.assertEqual(payload_flat["quality_assessment"]["status"], STATUS_WARNING)
            self.assertNotEqual(payload_flat["dr_screening"]["status"], "No DR detected")

    def test_05_repeated_inference_vram_stability_and_pdf_contains_binary_result(self) -> None:
        if not BEST_CHECKPOINT.exists() or not VAL_CSV.exists():
            self.skipTest("Baseline checkpoint or val.csv missing")
        val_df = pd.read_csv(VAL_CSV)
        sample_bytes = Path(str(val_df[val_df["label"] == 2].iloc[0]["image_path"])).read_bytes()

        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            after_first_vram = 0
            last_payload = None
            for idx in range(3):
                res = client.post(
                    "/api/predict",
                    files={"file": ("repeat_dr.png", sample_bytes, "image/png")},
                )
                self.assertEqual(res.status_code, 200)
                if idx == 0 and torch.cuda.is_available():
                    after_first_vram = torch.cuda.memory_allocated(0)
                last_payload = res.json()

            if torch.cuda.is_available():
                self.assertEqual(torch.cuda.memory_allocated(0), after_first_vram)
            self.assertEqual(list(Path(tempfile.gettempdir()).glob("netrarakshak_*")), [])

            pdf_res = client.post(
                "/api/report/pdf",
                data={"prediction_json": json.dumps(last_payload)},
                files={"file": ("repeat_dr.png", sample_bytes, "image/png")},
            )
            self.assertEqual(pdf_res.status_code, 200)
            self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_res.content), 4000)

    def test_06_cpu_fallback_inference_and_ui_routes(self) -> None:
        if not BEST_CHECKPOINT.exists() or not VAL_CSV.exists():
            self.skipTest("Baseline checkpoint or val.csv missing")
        val_df = pd.read_csv(VAL_CSV)
        sample_bytes = Path(str(val_df.iloc[0]["image_path"])).read_bytes()

        with mock.patch("torch.cuda.is_available", return_value=False):
            svc = DRScreeningService(checkpoint_path=BEST_CHECKPOINT, checkpoint_key="baseline")
            svc.load()
            self.assertEqual(svc.device.type, "cpu")
            res = svc.predict_upload("cpu_check.png", "image/png", sample_bytes)
            self.assertIn("dr_screening", res)
            self.assertEqual(len(res["class_scores"]), 5)

        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            html = client.get("/").text
            self.assertIn("dr-screening-panel", html)
            css = client.get("/static/styles.css").text
            self.assertIn("@media (max-width: 900px)", css)
            self.assertIn("@media (max-width: 600px)", css)
            mi = client.get("/api/model-info").json()
            self.assertIn("binary_detection_comparison", mi)

    def test_07_backbone_factory_supports_b2_b3_and_convnext(self) -> None:
        for arch in ("efficientnet_b0", "efficientnet_b2", "efficientnet_b3", "convnext_tiny"):
            m = build_model_by_name(arch=arch, num_classes=1, pretrained=False)
            y = m(torch.randn(1, 3, 224, 224))
            self.assertEqual(tuple(y.shape), (1, 1))


if __name__ == "__main__":
    unittest.main()
