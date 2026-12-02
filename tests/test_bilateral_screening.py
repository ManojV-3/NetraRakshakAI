"""Verification tests for Phase 10 bilateral retinal screening, history DB, dashboard, and UI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.netrarakshak.config import AI_SCREENING_DISCLAIMER, MODELS_DIR, PROJECT_ROOT
from src.netrarakshak.quality_assessment import STATUS_GOOD, STATUS_WARNING
from src.netrarakshak.web.app import create_app

BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"
VAL_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "aptos2019" / "train_images"
NO_DR_SAMPLE = VAL_IMAGES_DIR / "014508ccb9cb.png"          # val Class 0 (No DR)
MODERATE_DR_SAMPLE = VAL_IMAGES_DIR / "00e4ddff966a.png"    # val Class 2 (Moderate NPDR)
PDR_SAMPLE = VAL_IMAGES_DIR / "02dda30d3acf.png"            # val Class 4 (Proliferative DR)
TEST_SAMPLE_IMAGE = PROJECT_ROOT / "data" / "raw" / "aptos2019" / "test_images" / "0005cfc8afb6.png"


def _encode_png(img: np.ndarray) -> bytes:
    """Encode an OpenCV BGR image array into PNG bytes."""
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_good_np(size: int = 448, radius: int = 190) -> np.ndarray:
    """Create a synthetic circular sharp fixture that passes all technical QA checks (GOOD)."""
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
        cv2.line(img, p1, p2, (max(0, bg_color[0] - 25), max(0, bg_color[1] - 40), max(0, bg_color[2] - 55)), 2)
    cv2.circle(
        img,
        (center[0] + 60, center[1] - 10),
        28,
        (min(255, bg_color[0] + 95), min(255, bg_color[1] + 95), min(255, bg_color[2] + 70)),
        -1,
    )
    return img


def _make_good_quality_png_bytes(size: int = 448, radius: int = 190) -> bytes:
    """Create a PNG byte payload from the deterministic GOOD quality synthetic fixture."""
    return _encode_png(_make_good_np(size=size, radius=radius))


def _make_dark_warning_png_bytes(width: int = 256, height: int = 256) -> bytes:
    """Create a dark circular fixture that triggers exposure WARNING without rejection."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.circle(canvas, (width // 2, height // 2), min(width, height) // 3, (12, 18, 28), -1)
    cv2.line(canvas, (90, 128), (166, 128), (20, 28, 42), 2)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return buf.tobytes()


def _make_tiny_png_bytes() -> bytes:
    """Create a 16x16 PNG that fails minimum dimension QA (HTTP 422 / FAILED eye)."""
    tiny = np.full((16, 16, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", tiny)
    assert ok
    return buf.tobytes()


class TestBilateralScreening(unittest.TestCase):
    """End-to-end verification of bilateral screening, history store, PDF reports, and UI."""

    def test_01_ui_routes_and_responsive_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("LEFT EYE (OS)", home.text)
                self.assertIn("RIGHT EYE (OD)", home.text)
                self.assertIn("left-drop-zone", home.text)
                self.assertIn("right-drop-zone", home.text)
                self.assertIn("bilateral-comparison-tbody", home.text)
                self.assertIn("dr-screening-panel", home.text)
                self.assertIn('data-nav="dashboard"', home.text)
                self.assertIn('data-nav="screening"', home.text)
                self.assertIn('data-nav="history"', home.text)
                self.assertIn('data-nav="reports"', home.text)
                self.assertIn('id="view-dashboard"', home.text)
                self.assertIn('id="view-screening"', home.text)
                self.assertIn("left-qa-assistant", home.text)
                self.assertIn("right-qa-assistant", home.text)
                self.assertIn("Retake Left Eye Image", home.text)
                self.assertIn("Retake Right Eye Image", home.text)
                self.assertIn("confirm-screening-modal", home.text)
                self.assertIn("image-lightbox-modal", home.text)
                self.assertIn("history-left-filter", home.text)
                self.assertIn("history-right-filter", home.text)
                self.assertIn("patient-timeline-card", home.text)
                self.assertNotIn('data-nav="about"', home.text)
                self.assertNotIn('data-nav="qa-demo"', home.text)
                self.assertNotIn('data-nav="stress-test"', home.text)
                self.assertNotIn('data-nav="settings"', home.text)
                self.assertNotIn("Recent Screening Activity", home.text)
                self.assertNotIn("dash-recent-activity", home.text)
                self.assertNotIn("safety-ribbon", home.text)
                self.assertNotIn("safety-pill", home.text)
                self.assertNotIn("model-status-pill", home.text)
                self.assertNotIn("sidebar-model-summary", home.text)
                self.assertIn("callout-danger", home.text)

                css = client.get("/static/styles.css")
                self.assertEqual(css.status_code, 200)
                self.assertNotIn(".safety-ribbon", css.text)
                self.assertNotIn(".safety-pill", css.text)
                self.assertNotIn(".status-pill", css.text)
                self.assertNotIn(".sidebar-footer", css.text)
                self.assertIn(".qa-assistant-card", css.text)
                self.assertIn(".modal-lightbox", css.text)
                self.assertIn("@media (max-width: 900px)", css.text)
                self.assertIn("@media (max-width: 600px)", css.text)

                js = client.get("/static/app.js")
                self.assertEqual(js.status_code, 200)
                self.assertNotIn("model-status-pill", js.text)
                self.assertNotIn("sidebar-model-summary", js.text)
                self.assertIn("/api/quality-assess", js.text)
                self.assertIn("/api/predict-bilateral", js.text)
                self.assertIn("/api/report/bilateral-pdf", js.text)

    def test_02_empty_dashboard_and_history_initially_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                summary = client.get("/api/dashboard/summary")
                self.assertEqual(summary.status_code, 200)
                s_json = summary.json()
                self.assertEqual(s_json["total_screenings"], 0)
                self.assertEqual(s_json["total_left_eye_analyses"], 0)
                self.assertEqual(s_json["total_right_eye_analyses"], 0)
                self.assertEqual(s_json["screenings_awaiting_review"], 0)
                self.assertEqual(s_json["image_quality_warnings"], 0)
                self.assertEqual(s_json["recent_activity"], [])

                hist = client.get("/api/screenings")
                self.assertEqual(hist.status_code, 200)
                self.assertEqual(hist.json()["count"], 0)

    def test_03_both_eyes_different_predictions_and_independent_gradcam(self) -> None:
        self.assertTrue(NO_DR_SAMPLE.exists(), "NO_DR_SAMPLE missing")
        self.assertTrue(PDR_SAMPLE.exists(), "PDR_SAMPLE missing")
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "history.db"
            app = create_app(checkpoint_path=BEST_CHECKPOINT, history_db_path=db_path)
            with TestClient(app) as client:
                res = client.post(
                    "/api/predict-bilateral",
                    data={
                        "patient_id": "PT-BI-001",
                        "patient_name": "Asha Rao",
                        "age": "58",
                        "gender": "Female",
                        "screening_date": "2026-12-01",
                        "notes": "Routine bilateral check",
                    },
                    files={
                        "left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png"),
                        "right_file": ("02dda30d3acf.png", PDR_SAMPLE.read_bytes(), "image/png"),
                    },
                )
                self.assertEqual(res.status_code, 200)
                payload = res.json()
                self.assertEqual(payload["disclaimer"], AI_SCREENING_DISCLAIMER)
                self.assertEqual(payload["patient_info"]["patient_id"], "PT-BI-001")
                self.assertEqual(payload["patient_info"]["patient_name"], "Asha Rao")

                left = payload["left_eye"]
                right = payload["right_eye"]
                self.assertTrue(left["provided"])
                self.assertTrue(right["provided"])
                self.assertEqual(left["status"], "COMPLETED")
                self.assertEqual(right["status"], "COMPLETED")

                l_res = left["result"]
                r_res = right["result"]
                self.assertEqual(l_res["predicted_class"], 0)
                self.assertGreater(r_res["predicted_class"], 0)
                self.assertNotEqual(l_res["prediction_id"], r_res["prediction_id"])
                self.assertEqual(len(l_res["class_scores"]), 5)
                self.assertEqual(len(r_res["class_scores"]), 5)
                self.assertIn("no_dr_probability", l_res)
                self.assertIn("no_dr_probability", r_res)

                l_cam = l_res["explainability"]["visualizations"]["overlay"]
                r_cam = r_res["explainability"]["visualizations"]["overlay"]
                self.assertTrue(l_cam.startswith("data:image/png;base64,"))
                self.assertTrue(r_cam.startswith("data:image/png;base64,"))
                self.assertNotEqual(l_cam, r_cam)

                self.assertGreaterEqual(len(payload["comparison"]), 6)

                # Dashboard and DB persistence checks (zero base64 PNG stored in DB)
                summary = client.get("/api/dashboard/summary").json()
                self.assertEqual(summary["total_screenings"], 1)
                self.assertEqual(summary["total_left_eye_analyses"], 1)
                self.assertEqual(summary["total_right_eye_analyses"], 1)
                self.assertEqual(summary["screenings_awaiting_review"], 1)

                detail = client.get(f"/api/screenings/{payload['screening_id']}")
                self.assertEqual(detail.status_code, 200)
                detail_json = detail.json()
                self.assertNotIn("visualizations", detail_json["left_eye"]["result"]["explainability"])
                self.assertNotIn("visualizations", detail_json["right_eye"]["result"]["explainability"])
                self.assertNotIn("data:image/", json.dumps(detail_json))
                self.assertNotIn("C:\\", json.dumps(detail_json))

                # Bilateral PDF export (both eyes)
                pdf_res = client.post(
                    "/api/report/bilateral-pdf",
                    data={"bilateral_json": json.dumps(payload)},
                    files={
                        "left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png"),
                        "right_file": ("02dda30d3acf.png", PDR_SAMPLE.read_bytes(), "image/png"),
                    },
                )
                self.assertEqual(pdf_res.status_code, 200)
                self.assertEqual(pdf_res.headers.get("content-type"), "application/pdf")
                self.assertTrue(pdf_res.content.startswith(b"%PDF"))

    def test_04_left_only_and_right_only_do_not_infer_fellow_eye(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                # Left eye only
                res_left = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-LEFT-ONLY", "patient_name": "Left Only"},
                    files={"left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png")},
                )
                self.assertEqual(res_left.status_code, 200)
                p_left = res_left.json()
                self.assertEqual(p_left["left_eye"]["status"], "COMPLETED")
                self.assertFalse(p_left["right_eye"]["provided"])
                self.assertEqual(p_left["right_eye"]["status"], "NOT_PROVIDED")
                self.assertEqual(p_left["right_eye"]["label"], "Not Provided")

                # Right eye only
                res_right = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-RIGHT-ONLY", "patient_name": "Right Only"},
                    files={"right_file": ("00e4ddff966a.png", MODERATE_DR_SAMPLE.read_bytes(), "image/png")},
                )
                self.assertEqual(res_right.status_code, 200)
                p_right = res_right.json()
                self.assertFalse(p_right["left_eye"]["provided"])
                self.assertEqual(p_right["left_eye"]["status"], "NOT_PROVIDED")
                self.assertEqual(p_right["left_eye"]["label"], "Not Provided")
                self.assertEqual(p_right["right_eye"]["status"], "COMPLETED")

                summary = client.get("/api/dashboard/summary").json()
                self.assertEqual(summary["total_screenings"], 2)
                self.assertEqual(summary["total_left_eye_analyses"], 1)
                self.assertEqual(summary["total_right_eye_analyses"], 1)

                # Single-eye bilateral PDF still succeeds
                pdf_res = client.post(
                    "/api/report/bilateral-pdf",
                    data={"bilateral_json": json.dumps(p_left)},
                    files={"left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png")},
                )
                self.assertEqual(pdf_res.status_code, 200)
                self.assertTrue(pdf_res.content.startswith(b"%PDF"))

    def test_05_different_image_quality_between_left_and_right(self) -> None:
        good_bytes = _make_good_quality_png_bytes()
        dark_bytes = _make_dark_warning_png_bytes()
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                res = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-QA-DIFF"},
                    files={
                        "left_file": ("good_synthetic.png", good_bytes, "image/png"),
                        "right_file": ("dark_fundus.png", dark_bytes, "image/png"),
                    },
                )
                self.assertEqual(res.status_code, 200)
                data = res.json()
                left_qa = data["left_eye"]["result"]["quality_assessment"]["status"]
                right_qa = data["right_eye"]["result"]["quality_assessment"]["status"]
                self.assertEqual(left_qa, STATUS_GOOD)
                self.assertEqual(right_qa, STATUS_WARNING)
                self.assertNotEqual(left_qa, right_qa)

    def test_06_partial_failure_preserves_valid_eye_and_error_cases(self) -> None:
        tiny_bytes = _make_tiny_png_bytes()
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                # Empty upload -> 400
                empty_res = client.post("/api/predict-bilateral", data={"patient_id": "PT-EMPTY"})
                self.assertEqual(empty_res.status_code, 400)

                # Invalid left-only (.txt -> 415)
                bad_left = client.post(
                    "/api/predict-bilateral",
                    files={"left_file": ("note.txt", b"not-an-image", "text/plain")},
                )
                self.assertEqual(bad_left.status_code, 415)

                # Invalid right-only (tiny 16x16 -> 422)
                bad_right = client.post(
                    "/api/predict-bilateral",
                    files={"right_file": ("tiny.png", tiny_bytes, "image/png")},
                )
                self.assertEqual(bad_right.status_code, 422)

                # Valid Left + Invalid Right -> 200 preserving Left analysis and marking Right FAILED
                partial = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-PARTIAL-FAIL", "patient_name": "Kiran Mehta"},
                    files={
                        "left_file": ("0005cfc8afb6.png", TEST_SAMPLE_IMAGE.read_bytes(), "image/png"),
                        "right_file": ("tiny.png", tiny_bytes, "image/png"),
                    },
                )
                self.assertEqual(partial.status_code, 200)
                p_json = partial.json()
                self.assertEqual(p_json["left_eye"]["status"], "COMPLETED")
                self.assertEqual(p_json["right_eye"]["status"], "FAILED")
                self.assertEqual(p_json["right_eye"]["error_code"], 422)
                self.assertIn("Partial Analysis", p_json["overall_status"])

                # History search & status filter
                search_res = client.get("/api/screenings", params={"q": "Kiran"}).json()
                self.assertEqual(search_res["count"], 1)
                self.assertEqual(search_res["screenings"][0]["record_id"], "PT-PARTIAL-FAIL")

                status_res = client.get("/api/screenings", params={"status": "Partial Analysis"}).json()
                self.assertEqual(status_res["count"], 1)

                # Existing single-eye endpoint continues working unchanged
                single_res = client.post(
                    "/api/predict",
                    files={"file": ("0005cfc8afb6.png", TEST_SAMPLE_IMAGE.read_bytes(), "image/png")},
                )
                self.assertEqual(single_res.status_code, 200)
                self.assertIn("predicted_class", single_res.json())

    def test_07_smart_image_quality_assistant_endpoint_and_retake_guidance(self) -> None:
        good_np = _make_good_np()
        blur_np = cv2.GaussianBlur(good_np, (29, 29), 8.0)
        bright_np = np.zeros_like(good_np)
        cv2.circle(bright_np, (224, 224), 190, (245, 248, 250), -1)
        low_contrast_np = np.clip((good_np.astype(np.float32) - 120.0) * 0.12 + 125.0, 0, 255).astype(np.uint8)
        small_fov_np = _make_good_np(size=448, radius=70)

        cases = [
            ("good.png", _encode_png(good_np), STATUS_GOOD, True, None, None),
            ("blur.png", _encode_png(blur_np), STATUS_WARNING, True, "Blur detected:", "Retake with the camera properly focused"),
            ("dark.png", _make_dark_warning_png_bytes(), STATUS_WARNING, True, "Low brightness:", "Improve illumination and retake"),
            ("bright.png", _encode_png(bright_np), STATUS_WARNING, True, "Overexposure:", "Reduce excessive lighting and retake"),
            ("contrast.png", _encode_png(low_contrast_np), STATUS_WARNING, True, "Low contrast:", "Check camera settings and image clarity"),
            ("fov.png", _encode_png(small_fov_np), STATUS_WARNING, True, "Incomplete field of view:", "Reposition the camera to capture a more complete retinal image"),
            ("tiny.png", _make_tiny_png_bytes(), "UNSUITABLE", False, "Invalid image:", "Upload a supported and valid retinal image"),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                for fname, raw, exp_status, exp_ready, exp_expl, exp_action in cases:
                    res = client.post(
                        "/api/quality-assess",
                        files={"file": (fname, raw, "image/png")},
                    )
                    self.assertEqual(res.status_code, 200, f"QA endpoint failed on {fname}")
                    q = res.json()
                    self.assertEqual(q["status"], exp_status, f"Unexpected status for {fname}: {q}")
                    asst = q["assistant"]
                    self.assertEqual(asst["ready_for_analysis"], exp_ready)
                    self.assertEqual(len(asst["parameters"]), 5)
                    if exp_expl:
                        self.assertTrue(any(exp_expl in x for x in asst["explanations"]), f"Missing {exp_expl} in {asst['explanations']}")
                    if exp_action:
                        self.assertTrue(any(exp_action in x for x in asst["retake_suggestions"]), f"Missing {exp_action} in {asst['retake_suggestions']}")

                # Invalid extension blocked with 415
                bad_ext = client.post(
                    "/api/quality-assess",
                    files={"file": ("doc.txt", b"hello", "text/plain")},
                )
                self.assertEqual(bad_ext.status_code, 415)

    def test_08_history_eye_filters_timeline_and_dashboard_completion_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                checkpoint_path=BEST_CHECKPOINT,
                history_db_path=Path(tmp_dir) / "history.db",
            )
            with TestClient(app) as client:
                # Visit 1: same patient bilateral
                r1 = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-TIMELINE-99", "patient_name": "Meera Nair", "screening_date": "2026-11-20"},
                    files={
                        "left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png"),
                        "right_file": ("02dda30d3acf.png", PDR_SAMPLE.read_bytes(), "image/png"),
                    },
                )
                self.assertEqual(r1.status_code, 200)

                # Visit 2: same patient left-only follow-up
                r2 = client.post(
                    "/api/predict-bilateral",
                    data={"patient_id": "PT-TIMELINE-99", "patient_name": "Meera Nair", "screening_date": "2026-12-01"},
                    files={"left_file": ("014508ccb9cb.png", NO_DR_SAMPLE.read_bytes(), "image/png")},
                )
                self.assertEqual(r2.status_code, 200)
                sid2 = r2.json()["screening_id"]

                summary = client.get("/api/dashboard/summary").json()
                self.assertEqual(summary["total_screenings"], 2)
                self.assertEqual(summary["bilateral_complete_count"], 1)
                self.assertEqual(summary["unilateral_count"], 1)
                self.assertEqual(summary["partial_failure_count"], 0)

                # Eye-wise filtering + left_qa_status presence
                od_dr = client.get("/api/screenings", params={"right_status": "DR detected"}).json()
                self.assertEqual(od_dr["count"], 1)
                self.assertIn("left_qa_status", od_dr["screenings"][0])
                self.assertIn("right_qa_status", od_dr["screenings"][0])

                detail = client.get(f"/api/screenings/{sid2}").json()
                self.assertEqual(len(detail["patient_timeline"]), 2)


if __name__ == "__main__":
    unittest.main()
