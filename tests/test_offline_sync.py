"""Verification tests for PWA endpoints, offline-first metadata sync, idempotency, conflict handling, and partial eye sync."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.netrarakshak.config import MODELS_DIR
from src.netrarakshak.web.app import STATIC_DIR, create_app

BEST_CHECKPOINT = MODELS_DIR / "best_model.pt"


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_good_fundus_png(size: int = 448, radius: int = 190) -> bytes:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    mask = dist <= radius
    bg_color = (45, 95, 165)
    falloff = np.clip(1.45 - 0.85 * (dist / max(1.0, float(radius))), 0.40, 1.45)
    for ch in range(3):
        vals = np.clip(bg_color[ch] * falloff, 0, 255).astype(np.uint8)
        img[mask, ch] = vals[mask]

    rng = np.random.default_rng(7)
    for _ in range(45):
        angle = float(rng.uniform(0, 2 * np.pi))
        r1 = int(rng.uniform(15, radius * 0.4))
        r2 = int(rng.uniform(radius * 0.45, radius * 0.9))
        p1 = (int(center[0] + r1 * np.cos(angle)), int(center[1] + r1 * np.sin(angle)))
        p2 = (int(center[0] + r2 * np.cos(angle + 0.2)), int(center[1] + r2 * np.sin(angle + 0.2)))
        cv2.line(img, p1, p2, (25, 45, 110), 2, lineType=cv2.LINE_AA)
    cv2.circle(img, (center[0] + 45, center[1] - 10), 24, (95, 185, 235), -1)
    return _encode_png(img)


def _make_corrupt_image_bytes() -> bytes:
    return b"CORRUPT_NOT_A_VALID_PNG_FILE"


class OfflineSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "sync_test.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pwa_shell_routes_and_sw_security_rules(self) -> None:
        app = create_app(checkpoint_path=Path(self._tmp.name) / "missing.pt", history_db_path=self.db_path)
        with TestClient(app) as client:
            m_res = client.get("/manifest.webmanifest")
            self.assertEqual(m_res.status_code, 200)
            manifest = m_res.json()
            self.assertEqual(manifest["start_url"], "/")
            self.assertEqual(manifest["display"], "standalone")
            self.assertGreaterEqual(len(manifest["icons"]), 2)

            sw_res = client.get("/sw.js")
            self.assertEqual(sw_res.status_code, 200)
            self.assertEqual(sw_res.headers.get("service-worker-allowed"), "/")
            self.assertIn("STATIC_ASSETS", sw_res.text)
            self.assertIn('/api/', sw_res.text)
            self.assertNotIn("indexedDB.deleteDatabase", sw_res.text)

            off_res = client.get("/offline.html")
            self.assertEqual(off_res.status_code, 200)
            self.assertIn("Offline", off_res.text)

            for static_path in [
                "/static/icons/icon-192.png",
                "/static/icons/icon-512.png",
                "/static/js/offline_db.js",
                "/static/js/sync_manager.js",
                "/static/i18n/index.js",
            ]:
                r = client.get(static_path)
                self.assertEqual(r.status_code, 200, f"Missing static route {static_path}")

        offline_db_src = (STATIC_DIR / "js" / "offline_db.js").read_text(encoding="utf-8")
        # Ensure patient PII/images are never stored in localStorage
        self.assertNotIn("localStorage", offline_db_src)

    def test_idempotent_upsert_and_conflict_handling(self) -> None:
        app = create_app(checkpoint_path=Path(self._tmp.name) / "missing.pt", history_db_path=self.db_path)
        with TestClient(app) as client:
            payload = {
                "local_screening_id": "LOC-1111-AAAA",
                "idempotency_key": "IDEMP-1",
                "client_updated_at": "2026-12-02T03:00:00Z",
                "consent_given": True,
                "patient_info": {
                    "patient_id": "NR-SYNC-001",
                    "patient_name": "Kiran Rao",
                    "age": "48",
                    "gender": "Male",
                    "screening_date": "2026-12-02",
                    "camera_model": "Forus 3nethra",
                    "notes": "Offline rural camp capture",
                },
            }
            r1 = client.post("/api/sync/screenings", json=payload)
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            self.assertEqual(b1["status"], "created")
            self.assertEqual(b1["server_version"], 1)
            self.assertFalse(b1["idempotent_replay"])

            # Exact retry should return duplicate replay with same version and no second DB row
            r2 = client.post("/api/sync/screenings", json=payload)
            self.assertEqual(r2.status_code, 200)
            b2 = r2.json()
            self.assertTrue(b2["idempotent_replay"])
            self.assertEqual(b2["screening_id"], b1["screening_id"])
            self.assertEqual(b2["server_version"], 1)

            list_res = client.get("/api/screenings").json()
            self.assertEqual(list_res["count"], 1)

            # Update record normally -> server_version increments to 2
            update_payload = dict(payload)
            update_payload["idempotency_key"] = "IDEMP-2"
            update_payload["client_updated_at"] = "2026-12-02T03:05:00Z"
            update_payload["expected_server_version"] = 1
            r3 = client.post("/api/sync/screenings", json=update_payload)
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.json()["server_version"], 2)

            # Stale version conflict must return 409 and NOT overwrite v2
            stale_payload = dict(payload)
            stale_payload["idempotency_key"] = "IDEMP-3"
            stale_payload["client_updated_at"] = "2026-12-02T03:02:00Z"
            stale_payload["expected_server_version"] = 1
            stale_payload["patient_info"] = {**payload["patient_info"], "patient_name": "Stale Overwrite"}
            r4 = client.post("/api/sync/screenings", json=stale_payload)
            self.assertEqual(r4.status_code, 409)
            self.assertTrue(r4.json()["conflict"])

            # Confirm original name was preserved
            detail = client.get(f"/api/screenings/{b1['screening_id']}").json()
            self.assertEqual(detail["patient_info"]["patient_name"], "Kiran Rao")

            # Eye inference returns 503 when model is not loaded (never fakes predictions)
            eye_res = client.post(
                "/api/sync/screenings/LOC-1111-AAAA/eye",
                data={"eye": "OS", "eye_idempotency_key": "EYE-OS-1"},
                files={"file": ("left.png", _make_good_fundus_png(), "image/png")},
            )
            self.assertEqual(eye_res.status_code, 503)

    @unittest.skipUnless(BEST_CHECKPOINT.exists(), "models/best_model.pt required for full AI sync test")
    def test_full_bilateral_sync_and_partial_eye_failure(self) -> None:
        app = create_app(checkpoint_path=BEST_CHECKPOINT, history_db_path=self.db_path)
        good_png = _make_good_fundus_png()
        bad_bytes = _make_corrupt_image_bytes()

        with TestClient(app) as client:
            # 1. Full happy path: both eyes synced independently + eye replay + finalize
            up = client.post(
                "/api/sync/screenings",
                json={
                    "local_screening_id": "LOC-FULL-01",
                    "idempotency_key": "FULL-META-1",
                    "client_updated_at": "2026-12-02T04:00:00Z",
                    "consent_given": True,
                    "patient_info": {"patient_id": "NR-FULL-1", "patient_name": "Asha"},
                },
            )
            self.assertEqual(up.status_code, 200)

            os_res = client.post(
                "/api/sync/screenings/LOC-FULL-01/eye",
                data={"eye": "OS", "eye_idempotency_key": "OS-KEY-1"},
                files={"file": ("os.png", good_png, "image/png")},
            )
            self.assertEqual(os_res.status_code, 200)
            self.assertEqual(os_res.json()["eye"]["status"], "COMPLETED")

            # Retry same OS eye upload -> returns cached replay without failing or duplicating
            os_replay = client.post(
                "/api/sync/screenings/LOC-FULL-01/eye",
                data={"eye": "OS", "eye_idempotency_key": "OS-KEY-1"},
                files={"file": ("os.png", good_png, "image/png")},
            )
            self.assertEqual(os_replay.status_code, 200)
            self.assertTrue(os_replay.json()["idempotent_replay"])

            od_res = client.post(
                "/api/sync/screenings/LOC-FULL-01/eye",
                data={"eye": "OD", "eye_idempotency_key": "OD-KEY-1"},
                files={"file": ("od.png", good_png, "image/png")},
            )
            self.assertEqual(od_res.status_code, 200)
            self.assertEqual(od_res.json()["eye"]["status"], "COMPLETED")

            fin_res = client.post(
                "/api/sync/screenings/LOC-FULL-01/finalize",
                json={"left_expected": True, "right_expected": True},
            )
            self.assertEqual(fin_res.status_code, 200)
            fin_body = fin_res.json()
            self.assertEqual(fin_body["sync_state"], "FULLY_SYNCED")
            self.assertEqual(fin_body["left_status"], "COMPLETED")
            self.assertEqual(fin_body["right_status"], "COMPLETED")

            # Check GET /api/sync/status/{local_id}
            st_res = client.get("/api/sync/status/LOC-FULL-01")
            self.assertEqual(st_res.status_code, 200)
            self.assertEqual(st_res.json()["sync_state"], "FULLY_SYNCED")

            # 2. Partial failure path: valid OS + unsuitable OD
            client.post(
                "/api/sync/screenings",
                json={
                    "local_screening_id": "LOC-PARTIAL-02",
                    "idempotency_key": "PARTIAL-META-1",
                    "client_updated_at": "2026-12-02T04:10:00Z",
                    "consent_given": True,
                    "patient_info": {"patient_id": "NR-PARTIAL-2"},
                },
            )
            p_os = client.post(
                "/api/sync/screenings/LOC-PARTIAL-02/eye",
                data={"eye": "OS", "eye_idempotency_key": "P-OS-1"},
                files={"file": ("os.png", good_png, "image/png")},
            )
            self.assertEqual(p_os.status_code, 200)
            self.assertEqual(p_os.json()["eye"]["status"], "COMPLETED")

            p_od = client.post(
                "/api/sync/screenings/LOC-PARTIAL-02/eye",
                data={"eye": "OD", "eye_idempotency_key": "P-OD-1"},
                files={"file": ("od_bad.png", bad_bytes, "image/png")},
            )
            self.assertEqual(p_od.status_code, 200)
            self.assertEqual(p_od.json()["eye"]["status"], "FAILED")
            self.assertEqual(p_od.json()["sync_state"], "PARTIALLY_COMPLETED")

            fin_partial = client.post(
                "/api/sync/screenings/LOC-PARTIAL-02/finalize",
                json={"left_expected": True, "right_expected": True},
            )
            self.assertEqual(fin_partial.status_code, 200)
            self.assertEqual(fin_partial.json()["sync_state"], "PARTIALLY_COMPLETED")

            dash = client.get("/api/dashboard/summary").json()
            self.assertEqual(dash["sync_counts"]["fully_synced"], 1)
            self.assertEqual(dash["sync_counts"]["partially_completed"], 1)


if __name__ == "__main__":
    unittest.main()
