"""Verification tests for the Phase 5 FastAPI application and live inference."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from src.netrarakshak.config import AI_SCREENING_DISCLAIMER, MODELS_DIR, PROJECT_ROOT
from src.netrarakshak.predict import predict_image
from src.netrarakshak.quality_assessment import STATUS_GOOD, STATUS_WARNING
from src.netrarakshak.web.app import create_app

NON_TEST_SAMPLE_IMAGE = (
    PROJECT_ROOT / "data" / "raw" / "aptos2019" / "test_images" / "0005cfc8afb6.png"
)
BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"


class TestWebApplication(unittest.TestCase):
    """End-to-end API, inference consistency, privacy, and PDF tests."""

    def test_health_model_info_and_frontend_routes(self) -> None:
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("NetraRakshak AI", home.text)

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            h_json = health.json()
            self.assertEqual(h_json["status"], "ok")
            self.assertTrue(h_json["model_loaded"])
            self.assertEqual(h_json["num_classes"], 5)

            info = client.get("/api/model-info")
            self.assertEqual(info.status_code, 200)
            i_json = info.json()
            self.assertEqual(len(i_json["classes"]), 5)
            self.assertEqual(i_json["disclaimer"], AI_SCREENING_DISCLAIMER)
            self.assertIsNotNone(i_json["held_out_test_metrics"]["accuracy"])

    def test_live_prediction_consistency_repeated_calls_and_pdf(self) -> None:
        self.assertTrue(BEST_CHECKPOINT.exists(), "models/best_model.pt missing")
        self.assertTrue(NON_TEST_SAMPLE_IMAGE.exists(), "Non-test APTOS sample missing")

        cli_pred = predict_image(NON_TEST_SAMPLE_IMAGE, checkpoint_path=BEST_CHECKPOINT)
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            raw_bytes = NON_TEST_SAMPLE_IMAGE.read_bytes()
            after_first_mem = 0

            responses = []
            for call_idx in range(3):
                res = client.post(
                    "/api/predict",
                    files={"file": ("0005cfc8afb6.png", raw_bytes, "image/png")},
                )
                self.assertEqual(res.status_code, 200)
                if call_idx == 0 and torch.cuda.is_available():
                    after_first_mem = torch.cuda.memory_allocated(0)
                payload = res.json()
                responses.append(payload)

                self.assertEqual(len(payload["class_scores"]), 5)
                self.assertIn("quality_assessment", payload)
                self.assertIn(payload["quality_assessment"]["status"], (STATUS_GOOD, STATUS_WARNING))
                self.assertIn("measurements", payload["quality_assessment"])
                scores = [s["score"] for s in payload["class_scores"]]
                self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))
                self.assertAlmostEqual(sum(scores), 1.0, places=4)
                self.assertEqual(payload["predicted_class"], cli_pred["predicted_class"])
                self.assertNotIn("C:\\", json.dumps(payload))

                for idx, item in enumerate(payload["class_scores"]):
                    cli_key = f"{idx}: {item['label']}"
                    self.assertAlmostEqual(
                        item["score"], cli_pred["class_probabilities"][cli_key], places=4
                    )

            after_mem = torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0
            if torch.cuda.is_available():
                self.assertEqual(after_mem, after_first_mem)

            leftover_temps = list(Path(tempfile.gettempdir()).glob("netrarakshak_*"))
            self.assertEqual(leftover_temps, [])

            pdf_res = client.post(
                "/api/report/pdf",
                data={"prediction_json": json.dumps(responses[0])},
                files={"file": ("0005cfc8afb6.png", raw_bytes, "image/png")},
            )
            self.assertEqual(pdf_res.status_code, 200)
            self.assertEqual(pdf_res.headers["content-type"], "application/pdf")
            self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_res.content), 2000)

    def test_invalid_and_corrupt_uploads_rejected(self) -> None:
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            bad_ext = client.post(
                "/api/predict",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 415)

            empty_png = client.post(
                "/api/predict",
                files={"file": ("empty.png", b"", "image/png")},
            )
            self.assertEqual(empty_png.status_code, 400)

            fake_sig = client.post(
                "/api/predict",
                files={"file": ("fake.png", b"NOT_A_PNG_FILE", "image/png")},
            )
            self.assertEqual(fake_sig.status_code, 422)

            corrupt_png = client.post(
                "/api/predict",
                files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupt_bytes", "image/png")},
            )
            self.assertEqual(corrupt_png.status_code, 422)

            tiny_img = np.full((16, 16, 3), 120, dtype=np.uint8)
            _, tiny_encoded = cv2.imencode(".png", tiny_img)
            tiny_res = client.post(
                "/api/predict",
                files={"file": ("tiny.png", tiny_encoded.tobytes(), "image/png")},
            )
            self.assertEqual(tiny_res.status_code, 422)

    def test_warning_quality_image_warns_without_blocking_screening(self) -> None:
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            dark_img = np.full((256, 256, 3), 25, dtype=np.uint8)
            _, dark_encoded = cv2.imencode(".png", dark_img)
            res = client.post(
                "/api/predict",
                files={"file": ("dark_fixture.png", dark_encoded.tobytes(), "image/png")},
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(payload["quality_assessment"]["status"], STATUS_WARNING)
            self.assertTrue(payload["quality_assessment"]["warnings"])
            self.assertEqual(len(payload["class_scores"]), 5)

    def test_configurable_checkpoint_selection_and_preprocessing_parity(self) -> None:
        exp4_ckpt = (
            PROJECT_ROOT
            / "artifacts"
            / "experiments"
            / "exp4_res300_weighted_ce_adv_aug"
            / "checkpoint.pt"
        )
        if not exp4_ckpt.exists():
            self.skipTest("exp4 checkpoint not present")

        cli_exp4 = predict_image(NON_TEST_SAMPLE_IMAGE, checkpoint_path=exp4_ckpt)
        app = create_app(checkpoint_path=BEST_CHECKPOINT)
        with TestClient(app) as client:
            list_res = client.get("/api/checkpoints")
            self.assertEqual(list_res.status_code, 200)
            self.assertEqual(list_res.json()["active_checkpoint_key"], "baseline")
            self.assertIn("exp4_res300_weighted_ce_adv_aug", list_res.json()["available_checkpoints"])

            sel_res = client.post(
                "/api/checkpoints/select",
                json={"checkpoint_key": "exp4_res300_weighted_ce_adv_aug"},
            )
            self.assertEqual(sel_res.status_code, 200)
            self.assertEqual(sel_res.json()["health"]["input_size"], [300, 300])

            raw_bytes = NON_TEST_SAMPLE_IMAGE.read_bytes()
            pred_res = client.post(
                "/api/predict",
                files={"file": ("0005cfc8afb6.png", raw_bytes, "image/png")},
            )
            self.assertEqual(pred_res.status_code, 200)
            payload = pred_res.json()
            self.assertEqual(payload["predicted_class"], cli_exp4["predicted_class"])
            for idx, item in enumerate(payload["class_scores"]):
                cli_key = f"{idx}: {item['label']}"
                self.assertAlmostEqual(
                    item["score"], cli_exp4["class_probabilities"][cli_key], places=4
                )

            reset_res = client.post(
                "/api/checkpoints/select",
                json={"checkpoint_key": "baseline"},
            )
            self.assertEqual(reset_res.status_code, 200)
            self.assertEqual(reset_res.json()["health"]["input_size"], [224, 224])


if __name__ == "__main__":
    unittest.main()
