"""SQLite persistence for NetraRakshak AI bilateral screening history (metadata only, zero raw images)."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.netrarakshak.config import ARTIFACTS_DIR

DEFAULT_HISTORY_DB_PATH: Path = ARTIFACTS_DIR / "screening_history.db"


def _compact_eye_summary(eye_payload: dict[str, Any]) -> dict[str, Any]:
    """Strip large base64 images before persisting lightweight audit/history metadata."""
    if not isinstance(eye_payload, dict):
        return {"provided": False, "status": "NOT_PROVIDED", "label": "Not Provided"}
    status = str(eye_payload.get("status", "NOT_PROVIDED"))
    if not eye_payload.get("provided", False) or status == "NOT_PROVIDED":
        return {"provided": False, "status": "NOT_PROVIDED", "label": "Not Provided"}
    if status == "FAILED":
        return {
            "provided": True,
            "status": "FAILED",
            "label": "Analysis Failed",
            "error": str(eye_payload.get("error", "Analysis failed.")),
            "error_code": int(eye_payload.get("error_code", 422)),
        }

    pred = eye_payload.get("result") or {}
    xai = dict(pred.get("explainability") or {})
    # Never persist base64 PNG blobs into SQLite history
    xai.pop("visualizations", None)

    return {
        "provided": True,
        "status": "COMPLETED",
        "filename": str(eye_payload.get("filename", "")),
        "result": {
            "prediction_id": pred.get("prediction_id"),
            "timestamp_utc": pred.get("timestamp_utc"),
            "image_dimensions": pred.get("image_dimensions"),
            "quality_assessment": pred.get("quality_assessment"),
            "predicted_class": pred.get("predicted_class"),
            "predicted_label": pred.get("predicted_label"),
            "confidence": pred.get("confidence"),
            "confidence_percentage": pred.get("confidence_percentage"),
            "no_dr_probability": pred.get("no_dr_probability"),
            "no_dr_percentage": pred.get("no_dr_percentage"),
            "dr_screening": pred.get("dr_screening"),
            "class_scores": pred.get("class_scores"),
            "confidence_analysis": pred.get("confidence_analysis"),
            "reliability_assessment": pred.get("reliability_assessment"),
            "explainability": xai,
            "model_info": pred.get("model_info"),
            "disclaimer": pred.get("disclaimer"),
        },
    }


class ScreeningHistoryStore:
    """Thread-safe SQLite storage for patient/record metadata and screening summaries."""

    def __init__(self, db_path: Path = DEFAULT_HISTORY_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _db(self):
        with self._lock:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @staticmethod
    def _extract_eye_qa_status(eye_payload: dict[str, Any]) -> str:
        if not isinstance(eye_payload, dict) or not eye_payload.get("provided"):
            return "NOT_PROVIDED"
        if eye_payload.get("status") == "FAILED":
            return "UNSUITABLE"
        qa = ((eye_payload.get("result") or {}).get("quality_assessment")) or {}
        return str(qa.get("status") or "UNKNOWN").upper()

    def _init_db(self) -> None:
        with self._db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS screenings (
                    screening_id TEXT PRIMARY KEY,
                    record_id TEXT NOT NULL,
                    patient_name TEXT NOT NULL DEFAULT '',
                    age TEXT NOT NULL DEFAULT '',
                    gender TEXT NOT NULL DEFAULT '',
                    screening_date TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    left_status TEXT NOT NULL,
                    right_status TEXT NOT NULL,
                    left_outcome TEXT NOT NULL,
                    right_outcome TEXT NOT NULL,
                    left_qa_status TEXT NOT NULL DEFAULT 'NOT_PROVIDED',
                    right_qa_status TEXT NOT NULL DEFAULT 'NOT_PROVIDED',
                    camera_model TEXT NOT NULL DEFAULT '',
                    left_grade INTEGER,
                    right_grade INTEGER,
                    overall_status TEXT NOT NULL,
                    has_quality_warning INTEGER NOT NULL DEFAULT 0,
                    awaiting_review INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS capture_events (
                    event_id TEXT PRIMARY KEY,
                    camera_model TEXT NOT NULL DEFAULT '',
                    eye_side TEXT NOT NULL DEFAULT '',
                    qa_status TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'quality_gate',
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(screenings)").fetchall()
            }
            if "left_qa_status" not in existing_cols:
                conn.execute(
                    "ALTER TABLE screenings ADD COLUMN left_qa_status TEXT NOT NULL DEFAULT 'NOT_PROVIDED'"
                )
            if "right_qa_status" not in existing_cols:
                conn.execute(
                    "ALTER TABLE screenings ADD COLUMN right_qa_status TEXT NOT NULL DEFAULT 'NOT_PROVIDED'"
                )
            if "camera_model" not in existing_cols:
                conn.execute(
                    "ALTER TABLE screenings ADD COLUMN camera_model TEXT NOT NULL DEFAULT ''"
                )
            sync_col_defs = {
                "local_screening_id": "TEXT",
                "idempotency_key": "TEXT NOT NULL DEFAULT ''",
                "server_version": "INTEGER NOT NULL DEFAULT 1",
                "sync_state": "TEXT NOT NULL DEFAULT 'FULLY_SYNCED'",
                "client_updated_at": "TEXT NOT NULL DEFAULT ''",
                "consent_given": "INTEGER NOT NULL DEFAULT 1",
                "synced_at_utc": "TEXT NOT NULL DEFAULT ''",
            }
            for col_name, col_ddl in sync_col_defs.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE screenings ADD COLUMN {col_name} {col_ddl}")
            stale_rows = conn.execute(
                """
                SELECT screening_id, payload_json
                FROM screenings
                WHERE (left_status != 'NOT_PROVIDED' AND left_qa_status = 'NOT_PROVIDED')
                   OR (right_status != 'NOT_PROVIDED' AND right_qa_status = 'NOT_PROVIDED')
                """
            ).fetchall()
            for r in stale_rows:
                try:
                    p = json.loads(r["payload_json"])
                    l_qa = self._extract_eye_qa_status(p.get("left_eye") or {})
                    r_qa = self._extract_eye_qa_status(p.get("right_eye") or {})
                    conn.execute(
                        "UPDATE screenings SET left_qa_status = ?, right_qa_status = ? WHERE screening_id = ?",
                        (l_qa, r_qa, r["screening_id"]),
                    )
                except Exception:
                    pass
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_screenings_created ON screenings(created_at_utc DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_screenings_record ON screenings(record_id)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_screenings_local_id ON screenings(local_screening_id) WHERE local_screening_id IS NOT NULL"
            )

    def save_bilateral_screening(self, bilateral_payload: dict[str, Any]) -> dict[str, Any]:
        """Persist a compact metadata record for a completed bilateral/unilateral screening."""
        screening_id = str(
            bilateral_payload.get("screening_id")
            or f"NRS-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        )
        pinfo = bilateral_payload.get("patient_info") or {}
        record_id = str(pinfo.get("patient_id") or screening_id).strip() or screening_id
        patient_name = str(pinfo.get("patient_name") or "").strip()
        age = str(pinfo.get("age") or "").strip()
        gender = str(pinfo.get("gender") or "").strip()
        screening_date = str(
            pinfo.get("screening_date")
            or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ).strip()
        camera_model = str(pinfo.get("camera_model") or "").strip()
        notes = str(pinfo.get("notes") or "").strip()

        left_compact = _compact_eye_summary(bilateral_payload.get("left_eye") or {})
        right_compact = _compact_eye_summary(bilateral_payload.get("right_eye") or {})

        left_res = left_compact.get("result") or {}
        right_res = right_compact.get("result") or {}

        def _eye_outcome(eye_c: dict[str, Any], res: dict[str, Any]) -> str:
            if not eye_c.get("provided"):
                return "Not Provided"
            if eye_c.get("status") == "FAILED":
                return "Image Unsuitable / Failed"
            return str((res.get("dr_screening") or {}).get("status") or "Uncertain")

        left_outcome = _eye_outcome(left_compact, left_res)
        right_outcome = _eye_outcome(right_compact, right_res)
        left_qa_status = self._extract_eye_qa_status(left_compact)
        right_qa_status = self._extract_eye_qa_status(right_compact)
        left_grade = left_res.get("predicted_class") if left_compact.get("status") == "COMPLETED" else None
        right_grade = right_res.get("predicted_class") if right_compact.get("status") == "COMPLETED" else None

        has_warn = 0
        for r in (left_res, right_res):
            qa = (r or {}).get("quality_assessment") or {}
            if str(qa.get("status", "")).upper() in ("WARNING", "UNSUITABLE"):
                has_warn = 1
        if left_compact.get("status") == "FAILED" or right_compact.get("status") == "FAILED":
            has_warn = 1

        overall_status = str(bilateral_payload.get("overall_status") or "Completed")
        awaiting = 1 if (
            "Review" in overall_status
            or "Uncertain" in overall_status
            or "Incomplete" in overall_status
            or "Human Assessment" in overall_status
        ) else 0
        created_at = str(
            bilateral_payload.get("timestamp_utc")
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )

        stored_payload = {
            "screening_id": screening_id,
            "timestamp_utc": created_at,
            "patient_info": {
                "patient_id": record_id,
                "patient_name": patient_name,
                "age": age,
                "gender": gender,
                "screening_date": screening_date,
                "camera_model": camera_model,
                "notes": notes,
            },
            "left_eye": left_compact,
            "right_eye": right_compact,
            "comparison": bilateral_payload.get("comparison") or [],
            "overall_status": overall_status,
            "summary_note": bilateral_payload.get("summary_note", ""),
        }
        if bilateral_payload.get("operator_review"):
            stored_payload["operator_review"] = bilateral_payload["operator_review"]

        with self._db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO screenings (
                    screening_id, record_id, patient_name, age, gender, screening_date, notes,
                    left_status, right_status, left_outcome, right_outcome,
                    left_qa_status, right_qa_status, camera_model, left_grade, right_grade,
                    overall_status, has_quality_warning, awaiting_review, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    screening_id,
                    record_id,
                    patient_name,
                    age,
                    gender,
                    screening_date,
                    notes,
                    str(left_compact.get("status", "NOT_PROVIDED")),
                    str(right_compact.get("status", "NOT_PROVIDED")),
                    left_outcome,
                    right_outcome,
                    left_qa_status,
                    right_qa_status,
                    camera_model,
                    int(left_grade) if left_grade is not None else None,
                    int(right_grade) if right_grade is not None else None,
                    overall_status,
                    has_warn,
                    awaiting,
                    json.dumps(stored_payload),
                    created_at,
                ),
            )
        return stored_payload

    def record_capture_event(
        self,
        camera_model: str | None,
        eye_side: str | None,
        qa_status: str,
        source: str = "quality_gate",
    ) -> dict[str, Any]:
        """Log a standalone technical capture quality event (e.g., hard-gated UNSUITABLE recapture)."""
        event_id = f"CAP-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cam = str(camera_model or "").strip()
        side = str(eye_side or "").strip().upper()
        qa = str(qa_status or "UNKNOWN").strip().upper()
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO capture_events (event_id, camera_model, eye_side, qa_status, source, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event_id, cam, side, qa, source, created_at),
            )
        return {
            "event_id": event_id,
            "camera_model": cam or "Unspecified Camera",
            "eye_side": side,
            "qa_status": qa,
            "created_at_utc": created_at,
        }

    def save_operator_review(self, review_payload: dict[str, Any]) -> dict[str, Any]:
        """Persist an authorised operator review record after repeated unsuitable captures (never marks No DR)."""
        screening_id = f"NRO-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pinfo = review_payload.get("patient_info") or {}
        record_id = str(pinfo.get("patient_id") or screening_id).strip() or screening_id
        patient_name = str(pinfo.get("patient_name") or "").strip()
        age = str(pinfo.get("age") or "").strip()
        gender = str(pinfo.get("gender") or "").strip()
        screening_date = str(
            pinfo.get("screening_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ).strip()
        camera_model = str(pinfo.get("camera_model") or "").strip()
        notes = str(pinfo.get("notes") or "").strip()

        operator_id = str(review_payload.get("operator_id") or "").strip()
        outcome = str(review_payload.get("outcome") or "Human Assessment Required — Referred to Specialist").strip()
        review_notes = str(review_payload.get("review_notes") or "").strip()
        left_attempts = int(review_payload.get("left_unsuitable_attempts") or 0)
        right_attempts = int(review_payload.get("right_unsuitable_attempts") or 0)

        left_eye = {
            "eye": "OS",
            "eye_label": "Left Eye (OS)",
            "provided": left_attempts > 0,
            "status": "FAILED" if left_attempts >= 2 else "NOT_PROVIDED",
            "label": f"Human Assessment Required ({left_attempts} unsuitable captures)" if left_attempts >= 2 else "Not Provided",
            "error": f"Blocked after {left_attempts} unsuitable captures. Operator outcome: {outcome}" if left_attempts >= 2 else "",
        }
        right_eye = {
            "eye": "OD",
            "eye_label": "Right Eye (OD)",
            "provided": right_attempts > 0,
            "status": "FAILED" if right_attempts >= 2 else "NOT_PROVIDED",
            "label": f"Human Assessment Required ({right_attempts} unsuitable captures)" if right_attempts >= 2 else "Not Provided",
            "error": f"Blocked after {right_attempts} unsuitable captures. Operator outcome: {outcome}" if right_attempts >= 2 else "",
        }
        left_outcome = "Human Assessment Required" if left_attempts >= 2 else "Not Provided"
        right_outcome = "Human Assessment Required" if right_attempts >= 2 else "Not Provided"
        left_qa = "UNSUITABLE" if left_attempts >= 2 else "NOT_PROVIDED"
        right_qa = "UNSUITABLE" if right_attempts >= 2 else "NOT_PROVIDED"
        overall_status = "Human Assessment Required — Repeated Capture Failure"

        stored_payload = {
            "screening_id": screening_id,
            "timestamp_utc": created_at,
            "patient_info": {
                "patient_id": record_id,
                "patient_name": patient_name,
                "age": age,
                "gender": gender,
                "screening_date": screening_date,
                "camera_model": camera_model,
                "notes": notes,
            },
            "left_eye": left_eye,
            "right_eye": right_eye,
            "comparison": [
                {
                    "key": "image_status",
                    "parameter": "Image status",
                    "left_eye": left_eye["label"],
                    "right_eye": right_eye["label"],
                },
                {
                    "key": "dr_outcome",
                    "parameter": "Review disposition",
                    "left_eye": left_outcome,
                    "right_eye": right_outcome,
                },
            ],
            "overall_status": overall_status,
            "operator_review": {
                "operator_id": operator_id,
                "outcome": outcome,
                "review_notes": review_notes,
                "left_unsuitable_attempts": left_attempts,
                "right_unsuitable_attempts": right_attempts,
                "recorded_at_utc": created_at,
            },
            "summary_note": "Repeated unsuitable captures stopped automatically; authorised operator review recorded (never auto-cleared as No DR).",
        }

        with self._db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO screenings (
                    screening_id, record_id, patient_name, age, gender, screening_date, notes,
                    left_status, right_status, left_outcome, right_outcome,
                    left_qa_status, right_qa_status, camera_model, left_grade, right_grade,
                    overall_status, has_quality_warning, awaiting_review, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    screening_id,
                    record_id,
                    patient_name,
                    age,
                    gender,
                    screening_date,
                    notes,
                    left_eye["status"],
                    right_eye["status"],
                    left_outcome,
                    right_outcome,
                    left_qa,
                    right_qa,
                    camera_model,
                    None,
                    None,
                    overall_status,
                    1,
                    1,
                    json.dumps(stored_payload),
                    created_at,
                ),
            )
        return stored_payload

    def get_camera_quality_stats(self) -> list[dict[str, Any]]:
        """Aggregate real per-camera image-quality counts and recapture rates strictly from persisted records."""
        counts: dict[str, dict[str, int]] = {}

        def _bump(cam_raw: str | None, qa_raw: str | None) -> None:
            qa = str(qa_raw or "").strip().upper()
            if qa not in ("GOOD", "WARNING", "UNSUITABLE"):
                return
            cam = str(cam_raw or "").strip() or "Unspecified Camera"
            bucket = counts.setdefault(
                cam, {"total": 0, "GOOD": 0, "WARNING": 0, "UNSUITABLE": 0}
            )
            bucket["total"] += 1
            bucket[qa] += 1

        with self._db() as conn:
            s_rows = conn.execute(
                """
                SELECT camera_model, left_status, right_status, left_qa_status, right_qa_status
                FROM screenings
                """
            ).fetchall()
            e_rows = conn.execute(
                """
                SELECT camera_model, qa_status
                FROM capture_events
                """
            ).fetchall()

        for r in s_rows:
            if r["left_status"] in ("COMPLETED", "FAILED"):
                _bump(r["camera_model"], r["left_qa_status"])
            if r["right_status"] in ("COMPLETED", "FAILED"):
                _bump(r["camera_model"], r["right_qa_status"])

        for er in e_rows:
            _bump(er["camera_model"], er["qa_status"])

        results: list[dict[str, Any]] = []
        for cam, c in counts.items():
            total = c["total"]
            uns = c["UNSUITABLE"]
            results.append(
                {
                    "camera_model": cam,
                    "total_captured": total,
                    "good_count": c["GOOD"],
                    "warning_count": c["WARNING"],
                    "unsuitable_count": uns,
                    "recapture_rate": round((uns / total) * 100.0, 2) if total > 0 else 0.0,
                }
            )
        results.sort(key=lambda x: (-x["total_captured"], x["camera_model"]))
        return results

    def list_screenings(
        self,
        query: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        status: str | None = None,
        left_status: str | None = None,
        right_status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query stored screening rows with optional search, date, overall, and eye-wise status filtering."""
        clauses: list[str] = []
        params: list[Any] = []
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(record_id LIKE ? OR screening_id LIKE ? OR patient_name LIKE ?)")
            params.extend([like, like, like])
        if date_from and date_from.strip():
            clauses.append("screening_date >= ?")
            params.append(date_from.strip())
        if date_to and date_to.strip():
            clauses.append("screening_date <= ?")
            params.append(date_to.strip())
        if status and status.strip() and status.strip().lower() != "all":
            clauses.append("overall_status LIKE ?")
            params.append(f"%{status.strip()}%")
        if left_status and left_status.strip() and left_status.strip().lower() != "all":
            clauses.append("(left_outcome LIKE ? OR left_status LIKE ?)")
            params.extend([f"%{left_status.strip()}%", f"%{left_status.strip()}%"])
        if right_status and right_status.strip() and right_status.strip().lower() != "all":
            clauses.append("(right_outcome LIKE ? OR right_status LIKE ?)")
            params.extend([f"%{right_status.strip()}%", f"%{right_status.strip()}%"])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT screening_id, record_id, patient_name, age, gender, screening_date,
                   left_status, right_status, left_outcome, right_outcome,
                   left_qa_status, right_qa_status, camera_model,
                   left_grade, right_grade, overall_status, has_quality_warning,
                   awaiting_review, local_screening_id, server_version, sync_state,
                   synced_at_utc, created_at_utc
            FROM screenings
            {where_sql}
            ORDER BY created_at_utc DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._db() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_screening(self, screening_id: str) -> dict[str, Any] | None:
        """Fetch full stored payload for one screening ID plus authentic matching patient timeline rows."""
        with self._db() as conn:
            row = conn.execute(
                "SELECT record_id, payload_json FROM screenings WHERE screening_id = ?",
                (screening_id,),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            timeline_rows = conn.execute(
                """
                SELECT screening_id, record_id, screening_date, left_outcome, right_outcome,
                       left_qa_status, right_qa_status, overall_status, created_at_utc
                FROM screenings
                WHERE record_id = ?
                ORDER BY created_at_utc ASC
                """,
                (row["record_id"],),
            ).fetchall()
        payload["patient_timeline"] = [dict(r) for r in timeline_rows]
        return payload

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Compute authentic aggregate statistics strictly from persisted screenings (never fake data)."""
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT screening_id, record_id, patient_name, screening_date,
                       left_status, right_status, left_outcome, right_outcome,
                       left_qa_status, right_qa_status,
                       left_grade, right_grade, overall_status, has_quality_warning,
                       awaiting_review, sync_state, created_at_utc
                FROM screenings
                ORDER BY created_at_utc DESC
                """
            ).fetchall()

        total_screenings = len(rows)
        left_count = sum(1 for r in rows if r["left_status"] == "COMPLETED")
        right_count = sum(1 for r in rows if r["right_status"] == "COMPLETED")
        bilateral_complete = sum(
            1 for r in rows if r["left_status"] == "COMPLETED" and r["right_status"] == "COMPLETED"
        )
        partial_failure = sum(
            1 for r in rows if r["left_status"] == "FAILED" or r["right_status"] == "FAILED"
        )
        unilateral_count = sum(
            1
            for r in rows
            if (r["left_status"] == "COMPLETED") ^ (r["right_status"] == "COMPLETED")
        )
        awaiting_review = sum(1 for r in rows if int(r["awaiting_review"] or 0) == 1)
        qa_warnings = sum(1 for r in rows if int(r["has_quality_warning"] or 0) == 1)
        synced_count = sum(1 for r in rows if str(r["sync_state"] or "FULLY_SYNCED") == "FULLY_SYNCED")
        pending_ai_count = sum(1 for r in rows if str(r["sync_state"] or "") == "PENDING_AI_ANALYSIS")
        partial_sync_count = sum(1 for r in rows if str(r["sync_state"] or "") == "PARTIALLY_COMPLETED")
        failed_sync_count = sum(1 for r in rows if str(r["sync_state"] or "") == "SYNC_FAILED")

        grade_counts = {str(i): 0 for i in range(5)}
        for r in rows:
            for col in ("left_grade", "right_grade"):
                val = r[col]
                if val is not None and str(val) in grade_counts:
                    grade_counts[str(val)] += 1

        return {
            "total_screenings": total_screenings,
            "total_left_eye_analyses": left_count,
            "total_right_eye_analyses": right_count,
            "bilateral_complete_count": bilateral_complete,
            "unilateral_count": unilateral_count,
            "partial_failure_count": partial_failure,
            "screenings_awaiting_review": awaiting_review,
            "image_quality_warnings": qa_warnings,
            "prediction_distribution": grade_counts,
            "camera_stats": self.get_camera_quality_stats(),
            "recent_activity": [dict(r) for r in rows[:8]],
            "sync_counts": {
                "fully_synced": synced_count,
                "pending_ai_analysis": pending_ai_count,
                "partially_completed": partial_sync_count,
                "sync_failed": failed_sync_count,
            },
        }

    def _derive_summary_columns(
        self,
        left_compact: dict[str, Any],
        right_compact: dict[str, Any],
        overall_status: str,
    ) -> dict[str, Any]:
        """Extract normalized SQLite index columns from left/right eye payloads."""
        left_res = left_compact.get("result") or {}
        right_res = right_compact.get("result") or {}

        def _eye_outcome(eye_c: dict[str, Any], res: dict[str, Any]) -> str:
            if not eye_c.get("provided"):
                return "Not Provided"
            if eye_c.get("status") == "FAILED":
                return "Image Unsuitable / Failed"
            if eye_c.get("status") == "PENDING_AI_ANALYSIS":
                return "Pending AI Analysis"
            return str((res.get("dr_screening") or {}).get("status") or "Uncertain")

        has_warn = 0
        for r in (left_res, right_res):
            qa = (r or {}).get("quality_assessment") or {}
            if str(qa.get("status", "")).upper() in ("WARNING", "UNSUITABLE"):
                has_warn = 1
        if left_compact.get("status") == "FAILED" or right_compact.get("status") == "FAILED":
            has_warn = 1

        awaiting = 1 if (
            "Review" in overall_status
            or "Uncertain" in overall_status
            or "Incomplete" in overall_status
            or "Human Assessment" in overall_status
        ) else 0

        return {
            "left_status": str(left_compact.get("status", "NOT_PROVIDED")),
            "right_status": str(right_compact.get("status", "NOT_PROVIDED")),
            "left_outcome": _eye_outcome(left_compact, left_res),
            "right_outcome": _eye_outcome(right_compact, right_res),
            "left_qa_status": self._extract_eye_qa_status(left_compact),
            "right_qa_status": self._extract_eye_qa_status(right_compact),
            "left_grade": left_res.get("predicted_class") if left_compact.get("status") == "COMPLETED" else None,
            "right_grade": right_res.get("predicted_class") if right_compact.get("status") == "COMPLETED" else None,
            "has_quality_warning": has_warn,
            "awaiting_review": awaiting,
        }

    def upsert_sync_screening(
        self,
        local_screening_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Idempotently create or update an offline-captured screening record with optimistic conflict checking."""
        local_id = str(local_screening_id or "").strip()
        if not local_id:
            raise ValueError("local_screening_id is required.")

        pinfo = payload.get("patient_info") or {}
        idempotency_key = str(payload.get("idempotency_key") or "").strip()
        client_updated_at = str(payload.get("client_updated_at") or "").strip()
        expected_version = payload.get("expected_server_version")
        force_overwrite = bool(payload.get("force_overwrite", False))
        consent_given = 1 if payload.get("consent_given", True) else 0
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._db() as conn:
            existing = conn.execute(
                """
                SELECT screening_id, idempotency_key, server_version, client_updated_at,
                       sync_state, payload_json, created_at_utc, synced_at_utc
                FROM screenings
                WHERE local_screening_id = ?
                """,
                (local_id,),
            ).fetchone()

            if existing is not None:
                existing_payload = json.loads(existing["payload_json"])
                # Exact duplicate retry (same idempotency key and client timestamp)
                if (
                    idempotency_key
                    and existing["idempotency_key"] == idempotency_key
                    and (not client_updated_at or existing["client_updated_at"] == client_updated_at)
                ):
                    return {
                        "status": "duplicate",
                        "idempotent_replay": True,
                        "conflict": False,
                        "local_screening_id": local_id,
                        "screening_id": existing["screening_id"],
                        "server_version": int(existing["server_version"] or 1),
                        "sync_state": existing["sync_state"],
                        "record": existing_payload,
                    }

                # Optimistic concurrency / newer server record check
                if not force_overwrite:
                    version_mismatch = (
                        expected_version is not None
                        and int(expected_version) != int(existing["server_version"] or 1)
                    )
                    stale_client_ts = (
                        bool(client_updated_at)
                        and bool(existing["client_updated_at"])
                        and client_updated_at < existing["client_updated_at"]
                    )
                    if version_mismatch or stale_client_ts:
                        return {
                            "status": "conflict",
                            "idempotent_replay": False,
                            "conflict": True,
                            "local_screening_id": local_id,
                            "screening_id": existing["screening_id"],
                            "server_version": int(existing["server_version"] or 1),
                            "server_client_updated_at": existing["client_updated_at"],
                            "sync_state": existing["sync_state"],
                            "record": existing_payload,
                        }

                screening_id = existing["screening_id"]
                created_at = existing["created_at_utc"]
                next_version = int(existing["server_version"] or 1) + 1
                left_compact = existing_payload.get("left_eye") or {"provided": False, "status": "NOT_PROVIDED"}
                right_compact = existing_payload.get("right_eye") or {"provided": False, "status": "NOT_PROVIDED"}
                sync_meta = existing_payload.get("sync_meta") or {}
                comparison = existing_payload.get("comparison") or []
                overall_status = existing_payload.get("overall_status") or "Pending AI Analysis"
                sync_state = str(existing["sync_state"] or "PENDING_AI_ANALYSIS")
            else:
                screening_id = str(
                    payload.get("screening_id")
                    or f"NRS-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
                )
                created_at = str(payload.get("created_at_utc") or now_utc)
                next_version = 1
                offline_res = payload.get("offline_ai_result")
                if isinstance(offline_res, dict) and (
                    "left_eye" in offline_res or "right_eye" in offline_res
                ):
                    left_compact = _compact_eye_summary(offline_res.get("left_eye") or {})
                    right_compact = _compact_eye_summary(offline_res.get("right_eye") or {})
                    comparison = offline_res.get("comparison") or []
                    overall_status = str(offline_res.get("overall_status") or "Offline AI Completed")
                    sync_meta = {
                        "offline_runtime": (offline_res.get("runtime_info") or {}).get("runtime", "Offline Local"),
                        "offline_model_version": (offline_res.get("runtime_info") or {}).get("model_version", ""),
                        "cloud_reanalysis_available": bool(payload.get("cloud_reanalysis_available", False)),
                    }
                    sync_state = "FULLY_SYNCED"
                else:
                    left_compact = {"provided": False, "status": "NOT_PROVIDED"}
                    right_compact = {"provided": False, "status": "NOT_PROVIDED"}
                    sync_meta = {}
                    comparison = []
                    overall_status = "Pending AI Analysis"
                    sync_state = "PENDING_AI_ANALYSIS"

            record_id = str(pinfo.get("patient_id") or screening_id).strip() or screening_id
            patient_name = str(pinfo.get("patient_name") or "").strip()
            age = str(pinfo.get("age") or "").strip()
            gender = str(pinfo.get("gender") or "").strip()
            screening_date = str(
                pinfo.get("screening_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
            ).strip()
            camera_model = str(pinfo.get("camera_model") or "").strip()
            notes = str(pinfo.get("notes") or "").strip()

            stored_payload = {
                "screening_id": screening_id,
                "local_screening_id": local_id,
                "server_version": next_version,
                "sync_state": sync_state,
                "consent_given": bool(consent_given),
                "timestamp_utc": created_at,
                "synced_at_utc": now_utc,
                "patient_info": {
                    "patient_id": record_id,
                    "patient_name": patient_name,
                    "age": age,
                    "gender": gender,
                    "screening_date": screening_date,
                    "camera_model": camera_model,
                    "notes": notes,
                },
                "left_eye": left_compact,
                "right_eye": right_compact,
                "comparison": comparison,
                "overall_status": overall_status,
                "sync_meta": sync_meta,
            }
            cols = self._derive_summary_columns(left_compact, right_compact, overall_status)

            conn.execute(
                """
                INSERT OR REPLACE INTO screenings (
                    screening_id, record_id, patient_name, age, gender, screening_date, notes,
                    left_status, right_status, left_outcome, right_outcome,
                    left_qa_status, right_qa_status, camera_model, left_grade, right_grade,
                    overall_status, has_quality_warning, awaiting_review,
                    local_screening_id, idempotency_key, server_version, sync_state,
                    client_updated_at, consent_given, synced_at_utc, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    screening_id,
                    record_id,
                    patient_name,
                    age,
                    gender,
                    screening_date,
                    notes,
                    cols["left_status"],
                    cols["right_status"],
                    cols["left_outcome"],
                    cols["right_outcome"],
                    cols["left_qa_status"],
                    cols["right_qa_status"],
                    camera_model,
                    cols["left_grade"],
                    cols["right_grade"],
                    overall_status,
                    cols["has_quality_warning"],
                    cols["awaiting_review"],
                    local_id,
                    idempotency_key,
                    next_version,
                    sync_state,
                    client_updated_at,
                    consent_given,
                    now_utc,
                    json.dumps(stored_payload),
                    created_at,
                ),
            )

        return {
            "status": "updated" if existing is not None else "created",
            "idempotent_replay": False,
            "conflict": False,
            "local_screening_id": local_id,
            "screening_id": screening_id,
            "server_version": next_version,
            "sync_state": sync_state,
            "record": stored_payload,
        }

    def get_sync_eye_replay(
        self,
        local_screening_id: str,
        eye_code: str,
        eye_idempotency_key: str,
    ) -> dict[str, Any] | None:
        """Return previously stored eye result if the exact same eye_idempotency_key already synced."""
        norm_code = str(eye_code).strip().upper()
        key = str(eye_idempotency_key or "").strip()
        if not key:
            return None
        with self._db() as conn:
            row = conn.execute(
                "SELECT screening_id, server_version, sync_state, payload_json FROM screenings WHERE local_screening_id = ?",
                (str(local_screening_id).strip(),),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            sync_meta = payload.get("sync_meta") or {}
            if sync_meta.get(f"{norm_code}_key") == key:
                eye_field = "left_eye" if norm_code == "OS" else "right_eye"
                return {
                    "idempotent_replay": True,
                    "local_screening_id": local_screening_id,
                    "screening_id": row["screening_id"],
                    "server_version": int(row["server_version"] or 1),
                    "sync_state": row["sync_state"],
                    "eye": payload.get(eye_field),
                    "record": payload,
                }
        return None

    def update_sync_eye(
        self,
        local_screening_id: str,
        eye_code: str,
        eye_payload: dict[str, Any],
        overall_status: str,
        comparison: list[dict[str, str]],
        eye_idempotency_key: str = "",
    ) -> dict[str, Any]:
        """Merge a single analyzed/failed eye into a synced screening record without altering the fellow eye."""
        local_id = str(local_screening_id).strip()
        norm_code = str(eye_code).strip().upper()
        eye_field = "left_eye" if norm_code == "OS" else "right_eye"
        compact_eye = _compact_eye_summary(eye_payload)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._db() as conn:
            row = conn.execute(
                "SELECT screening_id, server_version, payload_json FROM screenings WHERE local_screening_id = ?",
                (local_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown local_screening_id '{local_id}'.")
            payload = json.loads(row["payload_json"])
            payload[eye_field] = compact_eye
            payload["comparison"] = comparison
            payload["overall_status"] = overall_status
            payload["synced_at_utc"] = now_utc
            sync_meta = dict(payload.get("sync_meta") or {})
            if eye_idempotency_key:
                sync_meta[f"{norm_code}_key"] = eye_idempotency_key
            payload["sync_meta"] = sync_meta

            next_version = int(row["server_version"] or 1) + 1
            payload["server_version"] = next_version

            left_compact = payload.get("left_eye") or {"provided": False, "status": "NOT_PROVIDED"}
            right_compact = payload.get("right_eye") or {"provided": False, "status": "NOT_PROVIDED"}
            provided = [e for e in (left_compact, right_compact) if e.get("provided")]
            failed = [e for e in provided if e.get("status") == "FAILED"]
            completed = [e for e in provided if e.get("status") == "COMPLETED"]
            if failed and completed:
                sync_state = "PARTIALLY_COMPLETED"
            elif failed and not completed:
                sync_state = "SYNC_FAILED"
            elif completed:
                sync_state = "AI_ANALYSIS_COMPLETED"
            else:
                sync_state = "PENDING_AI_ANALYSIS"
            payload["sync_state"] = sync_state

            cols = self._derive_summary_columns(left_compact, right_compact, overall_status)
            conn.execute(
                """
                UPDATE screenings SET
                    left_status = ?, right_status = ?, left_outcome = ?, right_outcome = ?,
                    left_qa_status = ?, right_qa_status = ?, left_grade = ?, right_grade = ?,
                    overall_status = ?, has_quality_warning = ?, awaiting_review = ?,
                    server_version = ?, sync_state = ?, synced_at_utc = ?, payload_json = ?
                WHERE local_screening_id = ?
                """,
                (
                    cols["left_status"],
                    cols["right_status"],
                    cols["left_outcome"],
                    cols["right_outcome"],
                    cols["left_qa_status"],
                    cols["right_qa_status"],
                    cols["left_grade"],
                    cols["right_grade"],
                    overall_status,
                    cols["has_quality_warning"],
                    cols["awaiting_review"],
                    next_version,
                    sync_state,
                    now_utc,
                    json.dumps(payload),
                    local_id,
                ),
            )
        return {
            "idempotent_replay": False,
            "local_screening_id": local_id,
            "screening_id": row["screening_id"],
            "server_version": next_version,
            "sync_state": sync_state,
            "eye": eye_payload,
            "record": payload,
        }

    def finalize_sync_screening(
        self,
        local_screening_id: str,
        left_expected: bool = True,
        right_expected: bool = True,
        operator_review: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Finalize sync state after eye uploads finish or partially complete."""
        local_id = str(local_screening_id).strip()
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._db() as conn:
            row = conn.execute(
                "SELECT screening_id, server_version, payload_json FROM screenings WHERE local_screening_id = ?",
                (local_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown local_screening_id '{local_id}'.")
            payload = json.loads(row["payload_json"])
            left_status = str((payload.get("left_eye") or {}).get("status", "NOT_PROVIDED"))
            right_status = str((payload.get("right_eye") or {}).get("status", "NOT_PROVIDED"))

            missing_expected = (left_expected and left_status == "NOT_PROVIDED") or (
                right_expected and right_status == "NOT_PROVIDED"
            )
            any_failed = left_status == "FAILED" or right_status == "FAILED"
            any_completed = left_status == "COMPLETED" or right_status == "COMPLETED"

            if operator_review:
                payload["operator_review"] = operator_review
                payload["overall_status"] = "Human Assessment Required — Referred / Operator Reviewed"
                sync_state = "FULLY_SYNCED"
            elif any_failed and any_completed:
                sync_state = "PARTIALLY_COMPLETED"
            elif any_failed and not any_completed:
                sync_state = "SYNC_FAILED"
            elif missing_expected and any_completed:
                sync_state = "PARTIALLY_COMPLETED"
            elif not left_expected and not right_expected:
                sync_state = "PENDING_AI_ANALYSIS"
            elif any_completed:
                sync_state = "FULLY_SYNCED"
            else:
                sync_state = "PENDING_AI_ANALYSIS"

            next_version = int(row["server_version"] or 1) + 1
            payload["server_version"] = next_version
            payload["sync_state"] = sync_state
            payload["synced_at_utc"] = now_utc

            conn.execute(
                """
                UPDATE screenings SET
                    overall_status = ?, server_version = ?, sync_state = ?,
                    synced_at_utc = ?, payload_json = ?
                WHERE local_screening_id = ?
                """,
                (
                    payload["overall_status"],
                    next_version,
                    sync_state,
                    now_utc,
                    json.dumps(payload),
                    local_id,
                ),
            )
        return {
            "local_screening_id": local_id,
            "screening_id": row["screening_id"],
            "server_version": next_version,
            "sync_state": sync_state,
            "overall_status": payload["overall_status"],
            "left_status": left_status,
            "right_status": right_status,
            "synced_at_utc": now_utc,
            "record": payload,
        }

    def get_sync_status(self, local_screening_id: str) -> dict[str, Any] | None:
        """Return server sync metadata and current version for an offline local_screening_id."""
        with self._db() as conn:
            row = conn.execute(
                """
                SELECT screening_id, local_screening_id, server_version, sync_state,
                       left_status, right_status, overall_status, synced_at_utc,
                       client_updated_at, created_at_utc
                FROM screenings
                WHERE local_screening_id = ?
                """,
                (str(local_screening_id).strip(),),
            ).fetchone()
        return dict(row) if row is not None else None
