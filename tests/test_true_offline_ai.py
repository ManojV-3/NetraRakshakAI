"""Verification tests for shared offline manifest, Windows offline inference, ONNX parity, and genuine Grad-CAM."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient

from src.netrarakshak.calibration import CALIBRATION_DIR
from src.netrarakshak.config import MODELS_DIR, NUM_CLASSES, PROCESSED_DATA_DIR, PROJECT_ROOT
from src.netrarakshak.explainability import compute_gradcam_for_tensor
from src.netrarakshak.model import build_model_by_name
from src.netrarakshak.offline_export import ANDROID_MODEL_ASSETS_DIR, _compute_gradcam_from_features_and_weights
from src.netrarakshak.offline_manifest import DEFAULT_MANIFEST_PATH, compute_file_sha256, validate_offline_manifest
from src.netrarakshak.preprocessing import PreprocessingConfig, preprocess_single_image
from src.netrarakshak.web.app import STATIC_DIR, create_app
from src.netrarakshak.web.inference_service import DRScreeningService

import pandas as pd
import torch

VAL_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "aptos2019" / "train_images"
SAMPLE_OS = VAL_IMAGES_DIR / "014508ccb9cb.png"
SAMPLE_OD = VAL_IMAGES_DIR / "00e4ddff966a.png"


class TrueOfflineAiTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_shared_manifest_validation_and_tamper_refusal(self) -> None:
        res = validate_offline_manifest(DEFAULT_MANIFEST_PATH, MODELS_DIR / "best_model.pt", verify_hashes=True)
        self.assertTrue(res["valid"], res.get("errors"))

        # Tampered manifest must fail validation and cause DRScreeningService.load() to refuse inference
        tampered = self.tmp_dir / "bad_manifest.json"
        raw = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        raw["models"]["stage2_multiclass"]["pytorch_sha256"] = "0" * 64
        tampered.write_text(json.dumps(raw), encoding="utf-8")

        bad_check = validate_offline_manifest(tampered, MODELS_DIR / "best_model.pt", verify_hashes=True)
        self.assertFalse(bad_check["valid"])

        svc = DRScreeningService(checkpoint_path=MODELS_DIR / "best_model.pt", checkpoint_key="baseline")
        svc.manifest_path = tampered
        with self.assertRaises(RuntimeError):
            svc.load()
        self.assertFalse(svc.loaded)
        self.assertFalse(svc.manifest_valid)

    @unittest.skipUnless(
        (MODELS_DIR / "best_model.pt").exists() and SAMPLE_OS.exists() and SAMPLE_OD.exists(),
        "Trained checkpoint and APTOS validation samples required",
    )
    def test_windows_offline_bilateral_parity_pdf_and_sync_preservation(self) -> None:
        app = create_app(checkpoint_path=MODELS_DIR / "best_model.pt", history_db_path=self.tmp_dir / "win_off.db")
        with TestClient(app) as client:
            h = client.get("/api/health").json()
            self.assertTrue(h["service_running"])
            self.assertTrue(h["model_loaded"])
            self.assertTrue(h["manifest_valid"])
            self.assertTrue(h["local_inference_available"])
            self.assertTrue(h["gradcam_available"])
            self.assertEqual(h["runtime_environment"], "Windows Local")

            os_bytes = SAMPLE_OS.read_bytes()
            od_bytes = SAMPLE_OD.read_bytes()
            form_meta = {
                "patient_id": "NR-WIN-OFF-1",
                "patient_name": "Offline Test Patient",
                "screening_date": "2026-12-02",
                "local_screening_id": "LOC-WIN-001",
            }
            on_res = client.post(
                "/api/predict-bilateral",
                data=form_meta,
                files={
                    "left_file": ("os.png", os_bytes, "image/png"),
                    "right_file": ("od.png", od_bytes, "image/png"),
                },
            )
            self.assertEqual(on_res.status_code, 200)
            on_json = on_res.json()

            off_res = client.post(
                "/api/offline/predict-bilateral",
                data=form_meta,
                files={
                    "left_file": ("os.png", os_bytes, "image/png"),
                    "right_file": ("od.png", od_bytes, "image/png"),
                },
            )
            self.assertEqual(off_res.status_code, 200)
            off_json = off_res.json()

            self.assertTrue(off_json["runtime_info"]["offline_mode"])
            self.assertEqual(off_json["sync_status"], "OFFLINE_AI_COMPLETED")
            # Online and offline must produce identical predictions and Grad-CAM validity on identical input
            self.assertEqual(
                on_json["left_eye"]["result"]["predicted_class"],
                off_json["left_eye"]["result"]["predicted_class"],
            )
            self.assertEqual(
                on_json["right_eye"]["result"]["predicted_class"],
                off_json["right_eye"]["result"]["predicted_class"],
            )
            self.assertAlmostEqual(
                on_json["left_eye"]["result"]["dr_screening"]["binary_dr_percentage"],
                off_json["left_eye"]["result"]["dr_screening"]["binary_dr_percentage"],
                places=2,
            )
            self.assertTrue(off_json["left_eye"]["result"]["explainability"]["visualizations"]["overlay"].startswith("data:image/png;base64,"))
            self.assertTrue(off_json["right_eye"]["result"]["explainability"]["visualizations"]["heatmap"].startswith("data:image/png;base64,"))

            # Offline bilingual PDF generation works directly on Windows local result
            pdf_kn = client.post(
                "/api/report/bilateral-pdf",
                data={"bilateral_json": json.dumps(off_json), "language": "kn"},
            )
            self.assertEqual(pdf_kn.status_code, 200)
            self.assertTrue(pdf_kn.content.startswith(b"%PDF"))

            # Cloud sync preserves offline_ai_result and original offline_model_version cleanly
            android_stub = dict(off_json)
            android_stub["runtime_info"] = {"runtime": "Android Local", "model_version": "aptos2019-effb0-android-v1"}
            sync_res = client.post(
                "/api/sync/screenings",
                json={
                    "local_screening_id": "LOC-ANDROID-PRESERVE-1",
                    "idempotency_key": "AND-IDEMP-1",
                    "client_updated_at": "2026-12-02T04:00:00Z",
                    "consent_given": True,
                    "patient_info": {"patient_id": "NR-AND-01", "patient_name": "Android Patient"},
                    "offline_ai_result": android_stub,
                    "cloud_reanalysis_available": True,
                },
            )
            self.assertEqual(sync_res.status_code, 200)
            sb = sync_res.json()
            self.assertEqual(sb["sync_state"], "FULLY_SYNCED")
            self.assertEqual(sb["record"]["sync_meta"]["offline_runtime"], "Android Local")
            self.assertEqual(sb["record"]["sync_meta"]["offline_model_version"], "aptos2019-effb0-android-v1")
            self.assertTrue(sb["record"]["sync_meta"]["cloud_reanalysis_available"])

    @unittest.skipUnless(
        (ANDROID_MODEL_ASSETS_DIR / "netrarakshak_effb0_stage2.onnx").exists()
        and (ANDROID_MODEL_ASSETS_DIR / "netrarakshak_effb2_stage1_binary.onnx").exists(),
        "Exported Android ONNX models required",
    )
    def test_android_onnx_and_gradcam_parity_across_five_classes(self) -> None:
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        s2_meta = manifest["models"]["stage2_multiclass"]
        s1_meta = manifest["models"]["stage1_binary"]

        s2_onnx = ANDROID_MODEL_ASSETS_DIR / "netrarakshak_effb0_stage2.onnx"
        s1_onnx = ANDROID_MODEL_ASSETS_DIR / "netrarakshak_effb2_stage1_binary.onnx"
        head_json = json.loads((ANDROID_MODEL_ASSETS_DIR / "netrarakshak_effb0_head_weights.json").read_text(encoding="utf-8"))

        self.assertEqual(compute_file_sha256(s2_onnx), s2_meta["onnx_sha256"])
        self.assertEqual(compute_file_sha256(s1_onnx), s1_meta["onnx_sha256"])

        w_np = np.asarray(head_json["weights"], dtype=np.float32)
        s2_ckpt = torch.load(MODELS_DIR / "best_model.pt", map_location="cpu", weights_only=False)
        s2_prep = PreprocessingConfig.from_dict(s2_ckpt["preprocessing_config"])
        s2_pt = build_model_by_name(s2_ckpt["backbone"], num_classes=NUM_CLASSES, pretrained=False)
        s2_pt.load_state_dict(s2_ckpt["model_state_dict"])
        s2_pt.eval()

        s1_ckpt = torch.load(PROJECT_ROOT / s1_meta["pytorch_checkpoint"], map_location="cpu", weights_only=False)
        s1_prep = PreprocessingConfig.from_dict(s1_ckpt["preprocessing_config"])
        s1_pt = build_model_by_name(s1_ckpt["backbone"], num_classes=1, pretrained=False)
        s1_pt.load_state_dict(s1_ckpt["model_state_dict"])
        s1_pt.eval()

        ort_s2 = ort.InferenceSession(str(s2_onnx), providers=["CPUExecutionProvider"])
        ort_s1 = ort.InferenceSession(str(s1_onnx), providers=["CPUExecutionProvider"])

        val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
        for cls_id in range(NUM_CLASSES):
            row = val_df[val_df["label"] == cls_id].iloc[0]
            raw_p = Path(str(row["image_path"]))
            img_path = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p)

            x2 = preprocess_single_image(img_path, s2_prep)
            x1 = preprocess_single_image(img_path, s1_prep)

            pt_cam = compute_gradcam_for_tensor(s2_pt, x2)
            with torch.inference_mode():
                pt_bin = float(torch.sigmoid(s1_pt(x1).view(-1)).item())

            ort_logits_raw, ort_feat = ort_s2.run(["logits", "features_last"], {"input": x2.numpy()})
            ort_logits = ort_logits_raw[0].astype(np.float64)
            ex = np.exp(ort_logits - np.max(ort_logits))
            ort_probs = ex / np.sum(ex)
            ort_pred = int(np.argmax(ort_probs))
            ort_cam = _compute_gradcam_from_features_and_weights(ort_feat, w_np, ort_pred)

            ort_bin_logit = float(ort_s1.run(["logit"], {"input": x1.numpy()})[0][0, 0])
            ort_bin = float(1.0 / (1.0 + np.exp(-ort_bin_logit)))

            self.assertEqual(ort_pred, int(np.argmax(pt_cam["probabilities"])))
            self.assertLess(float(np.max(np.abs(pt_cam["logits"] - ort_logits))), 5e-4)
            self.assertLess(float(np.max(np.abs(pt_cam["probabilities"] - ort_probs))), 1e-4)
            self.assertLess(abs(pt_bin - ort_bin), 1e-4)
            self.assertTrue(np.all(np.isfinite(ort_cam)))
            self.assertGreater(float(np.max(ort_cam)), 0.0)
            self.assertLess(float(np.max(np.abs(pt_cam["heatmap"] - ort_cam))), 5e-4)
            corr = float(np.corrcoef(pt_cam["heatmap"].ravel(), ort_cam.ravel())[0, 1])
            self.assertGreaterEqual(corr, 0.9999)

    def test_startup_scripts_and_android_project_files_present(self) -> None:
        required_files = [
            PROJECT_ROOT / "start_netrarakshak_offline.bat",
            PROJECT_ROOT / "start_netrarakshak_offline.ps1",
            STATIC_DIR / "js" / "native_bridge.js",
            PROJECT_ROOT / "mobile" / "capacitor.config.json",
            PROJECT_ROOT / "mobile" / "android" / "app" / "build.gradle",
            PROJECT_ROOT / "mobile" / "android" / "app" / "src" / "main" / "java" / "ai" / "netrarakshak" / "offline" / "bridge" / "NetraRakshakOfflinePlugin.kt",
            PROJECT_ROOT / "mobile" / "android" / "app" / "src" / "main" / "java" / "ai" / "netrarakshak" / "offline" / "gradcam" / "EfficientNetGradCam.kt",
        ]
        for fp in required_files:
            self.assertTrue(fp.exists(), f"Missing required offline asset/source: {fp}")


if __name__ == "__main__":
    unittest.main()
