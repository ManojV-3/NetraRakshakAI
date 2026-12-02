"""Verification tests for hard QA recapture gate, repeated failures, demo, stress test, camera stats, and external validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.netrarakshak.config import MODELS_DIR, PROJECT_ROOT
from src.netrarakshak.external_validation import (
    evaluate_external_dataset,
    get_external_validation_status,
)
from src.netrarakshak.quality_demo import build_quality_demonstration_payload
from src.netrarakshak.web.app import create_app

BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"
TEST_SAMPLE_IMAGE = PROJECT_ROOT / "data" / "raw" / "aptos2019" / "test_images" / "0005cfc8afb6.png"
VAL_GOOD_IMAGE = PROJECT_ROOT / "data" / "raw" / "aptos2019" / "train_images" / "2b2f5a0f880d.png"


def _make_tiny_png_bytes() -> bytes:
    tiny = np.full((16, 16, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", tiny)
    assert ok
    return buf.tobytes()


class TestAdditionalFeatures(unittest.TestCase):
    """Verify Sections 1-7 additions while confirming zero interference with existing checkpoints/splits."""

    def test_01_ui_includes_new_pages_recapture_and_camera_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                html = client.get("/").text
                for token in (
                    "left-recapture-screen",
                    "right-recapture-screen",
                    "left-human-review-box",
                    "right-human-review-box",
                    "operator-review-card",
                    "camera-model-input",
                    "dash-camera-stats-tbody",
                ):
                    self.assertIn(token, html)

                for removed in (
                    'data-nav="about"',
                    'data-nav="qa-demo"',
                    'data-nav="stress-test"',
                    'data-nav="settings"',
                    "Image Quality Demo",
                    "Stress Test Lab",
                    "Model Information",
                    "Recent Screening Activity",
                    "dash-recent-activity",
                ):
                    self.assertNotIn(removed, html)

                ext = client.get("/api/external-validation")
                self.assertEqual(ext.status_code, 200)
                self.assertIn("status", ext.json())

    def test_02_camera_quality_tracking_and_operator_review_handling(self) -> None:
        tiny_bytes = _make_tiny_png_bytes()
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                # Initially empty camera stats
                c0 = client.get("/api/camera-stats").json()
                self.assertEqual(c0["count"], 0)
                self.assertEqual(c0["cameras"], [])

                # Two UNSUITABLE captures tracked on Topcon TRC-NW8
                for attempt in (1, 2):
                    qa_res = client.post(
                        "/api/quality-assess",
                        data={
                            "camera_model": "Topcon TRC-NW8",
                            "eye_side": "OS",
                            "track_unsuitable": "true",
                        },
                        files={"file": (f"tiny_{attempt}.png", tiny_bytes, "image/png")},
                    )
                    self.assertEqual(qa_res.status_code, 200)
                    self.assertEqual(qa_res.json()["status"], "UNSUITABLE")

                # Operator review blocks assigning 'No DR' automatically
                bad_rev = client.post(
                    "/api/screenings/operator-review",
                    json={"outcome": "No DR", "operator_id": "OP-1"},
                )
                self.assertEqual(bad_rev.status_code, 400)

                # Valid operator review saved cleanly
                rev = client.post(
                    "/api/screenings/operator-review",
                    json={
                        "operator_id": "OP-104",
                        "outcome": "Human Assessment Required — Referred to Ophthalmologist",
                        "review_notes": "2 blurry/tiny OS captures",
                        "left_unsuitable_attempts": 2,
                        "right_unsuitable_attempts": 0,
                        "patient_info": {
                            "patient_id": "PT-CAM-01",
                            "patient_name": "Ramesh Iyer",
                            "camera_model": "Topcon TRC-NW8",
                        },
                    },
                )
                self.assertEqual(rev.status_code, 200)
                rev_json = rev.json()
                self.assertIn("Human Assessment Required", rev_json["overall_status"])

                # Valid screening on Kowa VX-10 alpha
                good_src = VAL_GOOD_IMAGE if VAL_GOOD_IMAGE.exists() else TEST_SAMPLE_IMAGE
                bi = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-KOWA-02", "camera_model": "Kowa VX-10 alpha"},
                    files={"left_file": (good_src.name, good_src.read_bytes(), "image/png")},
                )
                self.assertEqual(bi.status_code, 200)

                cam_stats = client.get("/api/camera-stats").json()["cameras"]
                cam_map = {c["camera_model"]: c for c in cam_stats}
                self.assertIn("Topcon TRC-NW8", cam_map)
                self.assertIn("Kowa VX-10 alpha", cam_map)
                self.assertGreaterEqual(cam_map["Topcon TRC-NW8"]["unsuitable_count"], 2)
                self.assertGreater(cam_map["Topcon TRC-NW8"]["recapture_rate"], 0.0)
                self.assertEqual(cam_map["Kowa VX-10 alpha"]["total_captured"], 1)

    def test_03_before_and_after_quality_demo_endpoint(self) -> None:
        payload = build_quality_demonstration_payload()
        self.assertGreaterEqual(len(payload["examples"]), 6)
        keys = [e["key"] for e in payload["examples"]]
        for expected in ("clear", "blur", "dark_exposure", "bright_exposure", "glare", "noise"):
            self.assertIn(expected, keys)
        clear_ex = next(e for e in payload["examples"] if e["key"] == "clear")
        self.assertEqual(clear_ex["quality_status"], "GOOD")
        blur_ex = next(e for e in payload["examples"] if e["key"] == "blur")
        self.assertEqual(blur_ex["quality_status"], "WARNING")

        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                res = client.get("/api/quality-demo")
                self.assertEqual(res.status_code, 200)
                self.assertEqual(len(res.json()["examples"]), 6)

    def test_04_stress_test_all_perturbations_non_destructive(self) -> None:
        src_path = VAL_GOOD_IMAGE if VAL_GOOD_IMAGE.exists() else TEST_SAMPLE_IMAGE
        raw_bytes = src_path.read_bytes()
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                for t_type in ("blur", "dark_exposure", "bright_exposure", "glare", "noise", "jpeg_compression"):
                    res = client.post(
                        "/api/stress-test",
                        data={"transform_type": t_type, "intensity": "moderate"},
                        files={"file": (src_path.name, raw_bytes, "image/png")},
                    )
                    self.assertEqual(res.status_code, 200, f"Stress test failed for {t_type}")
                    p = res.json()
                    self.assertIn("EXPERIMENTAL ROBUSTNESS DEMONSTRATION", p["experimental_notice"])
                    self.assertEqual(p["transform"]["transform_type"], t_type)
                    self.assertIsNotNone(p["original"]["predicted_class"])
                    self.assertIn("quality_assessment", p["transformed"])

        # Original reference file completely untouched
        self.assertEqual(src_path.read_bytes(), raw_bytes)

    def test_05_external_validation_status_and_isolated_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            empty_out = tmp / "ext_out"
            status_empty = get_external_validation_status(output_dir=empty_out)
            self.assertFalse(status_empty["evaluated"])
            self.assertEqual(status_empty["status"], "Not Yet Evaluated")

            # Build isolated synthetic external dataset directory (distinct SHA-256 hashes, not APTOS train/val)
            img_dir = tmp / "imgs"
            img_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            for idx in range(5):
                arr = np.full((256, 256, 3), 50 + idx * 35, dtype=np.uint8)
                cv2.circle(arr, (128, 128), 90, (30 + idx * 30, 80 + idx * 20, 140), -1)
                fname = f"EXT_{idx}.png"
                cv2.imwrite(str(img_dir / fname), arr)
                rows.append({"Image name": fname, "Retinopathy grade": idx})
            csv_path = tmp / "ext_labels.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            report = evaluate_external_dataset(
                csv_path=csv_path,
                images_dir=img_dir,
                dataset_name="Synthetic External Fixture",
                checkpoint_path=BEST_CHECKPOINT,
                output_dir=empty_out,
            )
            self.assertTrue(report["evaluated"])
            self.assertEqual(report["metrics"]["samples"], 5)
            for metric_key in ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "macro_f1"):
                self.assertIn(metric_key, report["metrics"])
            self.assertEqual(len(report["per_class"]), 5)

            status_done = get_external_validation_status(output_dir=empty_out)
            self.assertTrue(status_done["evaluated"])
            self.assertEqual(len(status_done["reports"]), 1)


if __name__ == "__main__":
    unittest.main()
