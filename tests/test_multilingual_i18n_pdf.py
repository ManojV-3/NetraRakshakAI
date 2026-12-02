"""Verification tests for EN/KN i18n locale parity, UI hooks, and shaped Kannada/English PDF generation."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

import fitz
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader

from src.netrarakshak.web.app import STATIC_DIR, create_app
from src.netrarakshak.web.pdf_report import build_bilateral_screening_pdf, build_screening_pdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _flatten_keys(obj: dict, prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for k, v in obj.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_keys(v, path))
        else:
            flat[path] = str(v)
    return flat


def _make_sample_fundus_data_url(color: tuple[int, int, int] = (140, 62, 40)) -> tuple[bytes, str]:
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :] = color
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _extract_pymupdf_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc).replace("\ufeff", "")
    finally:
        doc.close()


def _extract_pypdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages).replace("\ufeff", "")


class MultilingualAndPdfTests(unittest.TestCase):
    def test_en_and_kn_locale_key_parity_and_natural_kannada_script(self) -> None:
        en_path = STATIC_DIR / "i18n" / "locales" / "en.json"
        kn_path = STATIC_DIR / "i18n" / "locales" / "kn.json"
        self.assertTrue(en_path.exists())
        self.assertTrue(kn_path.exists())

        en_flat = _flatten_keys(json.loads(en_path.read_text(encoding="utf-8")))
        kn_flat = _flatten_keys(json.loads(kn_path.read_text(encoding="utf-8")))

        self.assertEqual(set(en_flat.keys()), set(kn_flat.keys()), "EN and KN locale files must match 100% of keys")
        for key, val in kn_flat.items():
            self.assertTrue(val.strip(), f"Empty Kannada translation for key '{key}'")

        # Check key Kannada UI translations include natural clinical Kannada and no awkward literal transliterations
        kn_raw = kn_path.read_text(encoding="utf-8")
        for forbidden_translit in ("ಡ್ಯಾಶ್‌ಬೋರ್ಡ್", "ಹಿಸ್ಟರಿ", "ರಿಪೋರ್ಟ್ಸ್", "ಪ್ರೋಟೋಟೈಪ್", "ಸ್ಕ್ರೀನಿಂಗ್"):
            self.assertNotIn(forbidden_translit, kn_raw, f"Literal transliteration '{forbidden_translit}' found in kn.json")

        for sample_key in ("nav.dashboard", "nav.screening", "nav.history", "nav.reports", "screening.saveOfflineBtn"):
            has_kn_char = any(0x0C80 <= ord(ch) <= 0x0CFF for ch in kn_flat[sample_key])
            self.assertTrue(has_kn_char, f"Expected Kannada characters in {sample_key}: {kn_flat[sample_key]}")

    def test_bundled_kannada_fonts_exist_for_web_and_pdf(self) -> None:
        for font_path in (
            PROJECT_ROOT / "assets" / "fonts" / "NotoSansKannada-Regular.ttf",
            PROJECT_ROOT / "assets" / "fonts" / "NotoSansKannada-Bold.ttf",
            PROJECT_ROOT / "assets" / "fonts" / "NotoSans-Regular.ttf",
            PROJECT_ROOT / "assets" / "fonts" / "NotoSans-Bold.ttf",
            STATIC_DIR / "fonts" / "NotoSansKannada-Regular.ttf",
            STATIC_DIR / "fonts" / "NotoSansKannada-Bold.ttf",
        ):
            self.assertTrue(font_path.exists(), f"Missing bundled font: {font_path}")
            self.assertGreater(font_path.stat().st_size, 50_000)

    def test_index_html_exposes_multilingual_offline_and_consent_hooks(self) -> None:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        for required_hook in [
            'data-lang-switch="en"',
            'data-lang-switch="kn"',
            'id="connectivity-status-pill"',
            'id="save-offline-btn"',
            'id="patient-consent-input"',
            'id="off-pending-total"',
            'id="offline-history-tbody"',
            'id="vault-unlock-btn"',
            'id="retention-days-input"',
            'id="report-language-select"',
            '/static/i18n/index.js',
            '/static/js/offline_db.js',
            '/static/js/sync_manager.js',
        ]:
            self.assertIn(required_hook, html)

        for forbidden in ["Image Quality Demo", "Stress Test Lab", "Model Information", "Recent Screening Activity"]:
            self.assertNotIn(forbidden, html)

    def test_single_and_bilateral_pdf_english_and_shaped_kannada(self) -> None:
        raw_img, orig_url = _make_sample_fundus_data_url()
        _, overlay_url = _make_sample_fundus_data_url((190, 95, 50))

        single_payload = {
            "prediction_id": "NR-TEST-1",
            "timestamp_utc": "2026-12-02T04:00:00Z",
            "predicted_class": 2,
            "predicted_label": "Moderate",
            "confidence": 0.84,
            "confidence_percentage": 84.0,
            "no_dr_probability": 0.05,
            "no_dr_percentage": 5.0,
            "dr_screening": {
                "status": "DR Detected",
                "status_code": "DR_DETECTED",
                "binary_dr_percentage": 91.2,
                "multiclass_dr_percentage": 95.0,
            },
            "confidence_analysis": {
                "confidence_category": "Moderate confidence",
                "uncertainty_level": "Low uncertainty",
                "max_score": 0.84,
                "top_two_margin": 0.72,
                "shannon_entropy": 0.52,
                "normalized_entropy": 0.32,
                "calibration_info": {"calibrated": True, "temperature": 1.15},
            },
            "reliability_assessment": {
                "status": "Use with Caution",
                "reasons": ["Prototype validation notice"],
                "recommended_action": "Refer for dilated eye exam.",
            },
            "quality_assessment": {
                "status": "GOOD",
                "processing_time_ms": 18,
                "detected_issues": [],
                "recommendations": [],
                "summary_note": "Technical image quality checks passed within baseline heuristics.",
                "measurements": {
                    "blur": {"label": "Good", "laplacian_variance": 240.5},
                    "brightness": {"label": "Good", "mean_brightness": 112.4},
                    "contrast": {"label": "Good", "grayscale_std": 41.2},
                    "field_of_view": {"label": "Good", "black_border_pct": 12.0},
                    "dimensions": {"width": 128, "height": 128, "channels": 3},
                },
            },
            "explainability": {
                "target_layer": "features[-1]",
                "visualizations": {"original_image": orig_url, "overlay": overlay_url},
            },
            "class_scores": [
                {"class_id": i, "label": lbl, "percentage": pct, "calibrated_percentage": pct}
                for i, (lbl, pct) in enumerate(
                    [("No DR", 5.0), ("Mild", 6.0), ("Moderate", 84.0), ("Severe", 4.0), ("Proliferative DR", 1.0)]
                )
            ],
            "model_info": {"architecture": "EfficientNet-B0", "checkpoint_key": "baseline", "input_size": [224, 224], "device": "cpu"},
        }

        en_single = build_screening_pdf(single_payload, image_bytes=raw_img, language="en")
        kn_single = build_screening_pdf(single_payload, image_bytes=raw_img, language="kn")
        self.assertTrue(en_single.startswith(b"%PDF"))
        self.assertTrue(kn_single.startswith(b"%PDF"))

        kn_single_fitz = _extract_pymupdf_text(kn_single)
        kn_single_pypdf = _extract_pypdf_text(kn_single)
        for phrase in ("ನೇತ್ರರಕ್ಷಕ್ AI", "ವೈದ್ಯಕೀಯ ಸೂಚನೆ", "Grad-CAM ಚಿತ್ರ ವಿಶ್ಲೇಷಣೆ", "ವಿಶ್ವಾಸಾರ್ಹತೆ ಮತ್ತು ಅನಿಶ್ಚಿತತೆ"):
            self.assertIn(phrase, kn_single_fitz)
        self.assertTrue(any(0x0C80 <= ord(ch) <= 0x0CFF for ch in kn_single_pypdf))
        for extractor_text in (kn_single_fitz, kn_single_pypdf):
            self.assertNotIn("\ufffd", extractor_text)
            self.assertNotIn("\x02", extractor_text)
            self.assertNotIn("\x00", extractor_text)
            for num in ("91.20%", "84.00%", "5.00%", "1.1500"):
                self.assertIn(num, extractor_text)

        bilateral_payload = {
            "screening_id": "NRS-KN-TEST",
            "offline_mode": True,
            "patient_info": {
                "patient_id": "PAT-99",
                "patient_name": "ರಮೇಶ್ ಕುಮಾರ್ <Test>",
                "age": "54",
                "gender": "Male",
                "screening_date": "2026-12-02",
                "camera_model": "Forus 3nethra",
                "notes": "ಮಧುಮೇಹ ತಪಾಸಣೆ <ok>",
            },
            "overall_status": "Review Required — DR Suspected",
            "comparison": [
                {"parameter": "Binary DR Outcome", "left_eye": "DR Detected", "right_eye": "Not Provided"}
            ],
            "left_eye": {"provided": True, "status": "COMPLETED", "result": single_payload},
            "right_eye": {"provided": False, "status": "NOT_PROVIDED"},
        }

        en_bi = build_bilateral_screening_pdf(bilateral_payload, left_image_bytes=raw_img, language="en")
        kn_bi = build_bilateral_screening_pdf(bilateral_payload, left_image_bytes=raw_img, language="kn")
        self.assertTrue(en_bi.startswith(b"%PDF"))
        self.assertTrue(kn_bi.startswith(b"%PDF"))

        # Check embedded font table via PyMuPDF
        doc = fitz.open(stream=kn_bi, filetype="pdf")
        try:
            font_names = {f[3] for page in doc for f in page.get_fonts()}
        finally:
            doc.close()
        self.assertTrue(any("NotoSansKannada" in fn for fn in font_names), f"Missing NotoSansKannada in PDF fonts: {font_names}")

        kn_bi_fitz = _extract_pymupdf_text(kn_bi)
        kn_bi_pypdf = _extract_pypdf_text(kn_bi)
        en_bi_fitz = _extract_pymupdf_text(en_bi)
        for expected_kn in (
            "ರೋಗಿಯ ವಿವರಗಳು",
            "ಎಡ ಕಣ್ಣಿನ ಫಲಿತಾಂಶ (OS)",
            "ಬಲ ಕಣ್ಣಿನ ಫಲಿತಾಂಶ (OD)",
            "ಚಿತ್ರದ ಗುಣಮಟ್ಟದ ಮೌಲ್ಯಮಾಪನ",
            "ವೈದ್ಯಕೀಯ ಸೂಚನೆ",
            "ಆಫ್‌ಲೈನ್ ಮೋಡ್",
        ):
            self.assertIn(expected_kn, kn_bi_fitz)
        self.assertTrue(any(0x0C80 <= ord(ch) <= 0x0CFF for ch in kn_bi_pypdf))
        for text_out in (kn_bi_fitz, kn_bi_pypdf):
            self.assertNotIn("\ufffd", text_out)
            self.assertNotIn("\x02", text_out)
            self.assertNotIn("\x00", text_out)

        # Identical numeric scores & IDs between English and Kannada PDFs
        for invariant in ("NRS-KN-TEST", "PAT-99", "91.20%", "95.00%", "84.00%", "5.00%", "6.00%", "4.00%", "1.00%"):
            self.assertIn(invariant, en_bi_fitz)
            self.assertIn(invariant, kn_bi_fitz)

        # Verify HTTP endpoint honors language="kn" & "en"
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(checkpoint_path=Path(tmp) / "missing.pt", history_db_path=Path(tmp) / "h.db")
            with TestClient(app) as client:
                r_kn = client.post(
                    "/api/report/bilateral-pdf",
                    data={"bilateral_json": json.dumps(bilateral_payload), "language": "kn"},
                )
                self.assertEqual(r_kn.status_code, 200)
                self.assertEqual(r_kn.headers["content-type"], "application/pdf")
                self.assertIn("_kn.pdf", r_kn.headers.get("content-disposition", ""))
                self.assertIn("ರೋಗಿಯ ವಿವರಗಳು", _extract_pymupdf_text(r_kn.content))

                r_single_kn = client.post(
                    "/api/report/pdf",
                    data={"prediction_json": json.dumps(single_payload), "language": "kn"},
                )
                self.assertEqual(r_single_kn.status_code, 200)
                self.assertIn("ನೇತ್ರರಕ್ಷಕ್ AI", _extract_pymupdf_text(r_single_kn.content))


if __name__ == "__main__":
    unittest.main()
