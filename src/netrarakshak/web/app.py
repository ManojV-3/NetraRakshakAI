"""FastAPI server for NetraRakshak AI Phase 5 Live DR Screening Web Application."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.netrarakshak.config import AI_SCREENING_DISCLAIMER, ARTIFACTS_DIR, DR_CLASSES, MODELS_DIR
from src.netrarakshak.explainability import GRADCAM_LIMITATIONS_NOTE
from src.netrarakshak.external_validation import get_external_validation_status
from src.netrarakshak.quality_assessment import QUALITY_DISCLAIMER, QualityThresholds
from src.netrarakshak.quality_demo import build_quality_demonstration_payload
from src.netrarakshak.reliability import SCORE_INTERPRETATION_NOTE, ReliabilityThresholds
from src.netrarakshak.web.history_store import DEFAULT_HISTORY_DB_PATH, ScreeningHistoryStore
from src.netrarakshak.web.inference_service import (
    ALLOWED_EXTENSIONS,
    DRScreeningService,
    MAX_UPLOAD_BYTES,
    UploadValidationError,
)
from src.netrarakshak.web.pdf_report import build_bilateral_screening_pdf, build_screening_pdf

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"


def _load_verified_project_metrics() -> dict[str, Any]:
    """Read actual observed training and held-out evaluation JSON metrics (never fabricated)."""
    training_summary: dict[str, Any] | None = None
    eval_summary: dict[str, Any] | None = None
    binary_test_comparison: dict[str, Any] | None = None
    binary_val_comparison: dict[str, Any] | None = None

    train_path = ARTIFACTS_DIR / "training_summary.json"
    if train_path.exists():
        with open(train_path, "r", encoding="utf-8") as f:
            training_summary = json.load(f)

    eval_path = ARTIFACTS_DIR / "evaluation" / "evaluation_summary.json"
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_summary = json.load(f)

    bin_test_path = ARTIFACTS_DIR / "evaluation_binary" / "final_test_comparison.json"
    if bin_test_path.exists():
        with open(bin_test_path, "r", encoding="utf-8") as f:
            binary_test_comparison = json.load(f)

    bin_val_path = ARTIFACTS_DIR / "experiments" / "phase9_val_comparison.json"
    if bin_val_path.exists():
        with open(bin_val_path, "r", encoding="utf-8") as f:
            binary_val_comparison = json.load(f)

    return {
        "training_summary": training_summary,
        "evaluation_summary": eval_summary,
        "binary_test_comparison": binary_test_comparison,
        "binary_val_comparison": binary_val_comparison,
    }


def _discover_checkpoint_registry() -> dict[str, Path]:
    """Return safe logical keys mapped to available 5-class trained checkpoints (no OS path exposure)."""
    registry: dict[str, Path] = {}
    default_ckpt = MODELS_DIR / "best_model.pt"
    if default_ckpt.exists():
        registry["baseline"] = default_ckpt
    exp_root = ARTIFACTS_DIR / "experiments"
    if exp_root.exists():
        for ckpt in sorted(exp_root.glob("*/checkpoint.pt")):
            # Keep dedicated binary detectors as Stage-1 screening models rather than 5-class grading endpoints
            if ckpt.parent.name.startswith("phase9_bin_"):
                continue
            registry[ckpt.parent.name] = ckpt
    return registry


def create_app(
    checkpoint_path: Path | None = None,
    history_db_path: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    env_ckpt = os.environ.get("NETRARAKSHAK_CHECKPOINT")
    resolved_ckpt = (
        checkpoint_path
        if checkpoint_path is not None
        else (Path(env_ckpt) if env_ckpt else MODELS_DIR / "best_model.pt")
    )
    registry = _discover_checkpoint_registry()
    initial_key = next(
        (k for k, p in registry.items() if p.resolve() == resolved_ckpt.resolve()),
        "custom" if checkpoint_path is not None or env_ckpt else "baseline",
    )
    service = DRScreeningService(checkpoint_path=resolved_ckpt, checkpoint_key=initial_key)

    env_db = os.environ.get("NETRARAKSHAK_HISTORY_DB")
    resolved_db = (
        history_db_path
        if history_db_path is not None
        else (Path(env_db) if env_db else DEFAULT_HISTORY_DB_PATH)
    )
    history_store = ScreeningHistoryStore(db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            service.load()
        except Exception as exc:
            service.loaded = False
            service.load_error = str(exc)
        yield

    app = FastAPI(
        title="NetraRakshak AI",
        description="Bilateral Five-Class Diabetic Retinopathy AI Screening Research Prototype",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.screening_service = service
    app.state.history_store = history_store

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @app.get("/manifest.webmanifest", include_in_schema=False)
    async def manifest_webmanifest() -> FileResponse:
        path = STATIC_DIR / "manifest.webmanifest"
        if not path.exists():
            raise HTTPException(status_code=404, detail="manifest.webmanifest not found.")
        return FileResponse(path, media_type="application/manifest+json")

    @app.get("/sw.js", include_in_schema=False)
    async def service_worker() -> FileResponse:
        path = STATIC_DIR / "sw.js"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Service worker sw.js not found.")
        return FileResponse(
            path,
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    @app.get("/offline.html", include_in_schema=False)
    async def offline_fallback() -> FileResponse:
        path = STATIC_DIR / "offline.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="offline.html not found.")
        return FileResponse(path, media_type="text/html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return service.get_health()

    @app.get("/api/checkpoints")
    async def list_checkpoints() -> dict[str, Any]:
        reg = _discover_checkpoint_registry()
        return {
            "active_checkpoint_key": service.checkpoint_key,
            "available_checkpoints": list(reg.keys()),
        }

    @app.post("/api/checkpoints/select")
    async def select_checkpoint(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        key = str(payload.get("checkpoint_key", "")).strip()
        reg = _discover_checkpoint_registry()
        if key not in reg:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown checkpoint_key '{key}'. Available: {list(reg.keys())}",
            )
        try:
            health_state = service.reload_checkpoint(reg[key], checkpoint_key=key)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="Failed to switch model checkpoint."
            ) from exc
        return {"selected_checkpoint_key": key, "health": health_state}

    @app.get("/api/model-info")
    async def model_info() -> dict[str, Any]:
        metrics = _load_verified_project_metrics()
        train_sum = metrics["training_summary"] or {}
        eval_sum = metrics["evaluation_summary"] or {}
        return {
            "project": "NetraRakshak AI",
            "phase": "Phase 8 — Explainable AI, Prediction Confidence & Reliability Assessment",
            "model_status": service.get_health(),
            "classes": [{"id": k, "name": v} for k, v in DR_CLASSES.items()],
            "disclaimer": AI_SCREENING_DISCLAIMER,
            "validation_metrics": {
                "best_epoch": train_sum.get("best_epoch"),
                "val_samples": train_sum.get("val_samples"),
                "accuracy": train_sum.get("best_val_accuracy"),
                "macro_f1": train_sum.get("best_val_macro_f1"),
            },
            "held_out_test_metrics": {
                "test_samples": eval_sum.get("test_samples"),
                "accuracy": eval_sum.get("accuracy"),
                "balanced_accuracy": eval_sum.get("balanced_accuracy"),
                "macro_precision": eval_sum.get("macro_precision"),
                "macro_recall": eval_sum.get("macro_recall"),
                "macro_f1": eval_sum.get("macro_f1"),
                "weighted_f1": eval_sum.get("weighted_f1"),
                "quadratic_weighted_kappa": eval_sum.get("quadratic_weighted_kappa"),
                "per_class": eval_sum.get("per_class"),
            },
            "limitations": [
                "Research prototype only — has not undergone clinical validation.",
                "Softmax and temperature-scaled scores are model confidence indicators, not calibrated clinical probabilities.",
                "Limited sensitivity on severe minority stages on held-out APTOS test (Severe NPDR recall: 50.0%, Proliferative DR recall: 25.0%).",
                "APTOS 2019 images were resized to 224x224; fine micro-lesions may be attenuated.",
                GRADCAM_LIMITATIONS_NOTE,
                "Always seek a professional ophthalmologist evaluation regardless of predicted class.",
            ],
            "quality_assessment": {
                "disclaimer": QUALITY_DISCLAIMER,
                "thresholds": QualityThresholds().to_dict(),
            },
            "explainability_and_reliability": {
                "gradcam_method": "Grad-CAM (EfficientNet-B0 features[-1])",
                "limitations": GRADCAM_LIMITATIONS_NOTE,
                "confidence_disclaimer": SCORE_INTERPRETATION_NOTE,
                "calibration_summary": service.get_calibration_summary(),
                "reliability_thresholds": ReliabilityThresholds().to_dict(),
            },
            "binary_detection_comparison": metrics.get("binary_test_comparison"),
            "binary_validation_experiments": metrics.get("binary_val_comparison"),
            "offline_manifest": {
                "manifest_valid": service.manifest_valid,
                "manifest_version": service.manifest_version,
                "manifest_errors": service.manifest_errors,
                "runtime_environment": service.runtime_environment,
                "gradcam_target_layer": "features[-1]",
            },
        }

    @app.post("/api/predict")
    async def predict_endpoint(file: UploadFile = File(...)) -> dict[str, Any]:
        if not service.loaded:
            raise HTTPException(
                status_code=503,
                detail="Trained model is not loaded. Verify models/best_model.pt is available.",
            )

        data = await file.read()
        try:
            return service.predict_upload(
                filename=file.filename,
                content_type=file.content_type,
                data=data,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Inference failed while processing the uploaded image.",
            ) from exc

    @app.post("/api/report/pdf")
    async def generate_pdf_report(request: Request) -> Response:
        try:
            async with request.form(max_part_size=32 * 1024 * 1024) as form:
                raw_lang = form.get("language") or "en"
                report_lang = "kn" if str(raw_lang).strip().lower().startswith("kn") else "en"
                raw_json = form.get("prediction_json")
                if not isinstance(raw_json, str):
                    raise ValueError("prediction_json field missing.")
                prediction = json.loads(raw_json)
                if not isinstance(prediction, dict) or "class_scores" not in prediction:
                    raise ValueError("Invalid prediction payload.")

                image_bytes: bytes | None = None
                upload_item = form.get("file")
                if upload_item is not None and hasattr(upload_item, "read"):
                    raw = await upload_item.read()
                    if raw:
                        if len(raw) > MAX_UPLOAD_BYTES:
                            raise HTTPException(
                                status_code=413, detail="Uploaded image exceeds 15 MB limit."
                            )
                        ext = Path(getattr(upload_item, "filename", None) or "preview.png").suffix.lower()
                        if ext not in ALLOWED_EXTENSIONS:
                            raise HTTPException(
                                status_code=415, detail="Unsupported image format for report."
                            )
                        tmp_path: Path | None = None
                        try:
                            with tempfile.NamedTemporaryFile(
                                prefix="netrarakshak_pdf_", suffix=ext, delete=False
                            ) as tf:
                                tf.write(raw)
                                tmp_path = Path(tf.name)
                            image_bytes = tmp_path.read_bytes()
                        finally:
                            if tmp_path is not None and tmp_path.exists():
                                try:
                                    os.remove(tmp_path)
                                except OSError:
                                    pass
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid prediction metadata.") from exc

        pdf_bytes = (
            build_bilateral_screening_pdf(bilateral=prediction, language=report_lang)
            if ("left_eye" in prediction and "right_eye" in prediction)
            else build_screening_pdf(prediction=prediction, image_bytes=image_bytes, language=report_lang)
        )
        pred_id = str(prediction.get("screening_id") or prediction.get("prediction_id") or "screening").replace(" ", "_")
        safe_id = "".join(ch for ch in pred_id if ch.isalnum() or ch in ("-", "_")) or "screening"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="NetraRakshak_Report_{safe_id}_{report_lang}.pdf"'},
        )

    @app.post("/api/quality-assess")
    async def quality_assess_endpoint(
        file: UploadFile = File(...),
        camera_model: str = Form(default=""),
        eye_side: str = Form(default=""),
        track_unsuitable: bool = Form(default=False),
    ) -> dict[str, Any]:
        """Evaluate single retinal image technical quality on CPU immediately upon upload."""
        data = await file.read()
        try:
            qa = service.assess_upload_quality(
                filename=file.filename,
                content_type=file.content_type,
                data=data,
            )
        except UploadValidationError as exc:
            if track_unsuitable:
                history_store.record_capture_event(
                    camera_model=camera_model,
                    eye_side=eye_side,
                    qa_status="UNSUITABLE",
                    source="quality_gate_validation",
                )
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Quality assessment failed while inspecting the uploaded image.",
            ) from exc

        if track_unsuitable and str(qa.get("status", "")).upper() == "UNSUITABLE":
            history_store.record_capture_event(
                camera_model=camera_model,
                eye_side=eye_side,
                qa_status="UNSUITABLE",
                source="quality_gate",
            )
        return qa

    async def _run_bilateral_form(request: Request, offline_mode: bool = False) -> dict[str, Any]:
        if not service.loaded:
            raise HTTPException(
                status_code=503,
                detail="Trained model is not loaded. Verify models/best_model.pt and models/offline_model_manifest.json are available.",
            )

        async with request.form(max_part_size=32 * 1024 * 1024) as form:
            async def _read_upload_tuple(field_name: str) -> tuple[str | None, str | None, bytes] | None:
                item = form.get(field_name)
                if item is None or not hasattr(item, "read"):
                    return None
                raw = await item.read()
                fname = getattr(item, "filename", None)
                ctype = getattr(item, "content_type", None)
                if not fname and not raw:
                    return None
                return (fname, ctype, raw)

            left_upload = await _read_upload_tuple("left_file")
            right_upload = await _read_upload_tuple("right_file")
            patient_info = {
                "patient_id": str(form.get("patient_id") or "").strip(),
                "patient_name": str(form.get("patient_name") or "").strip(),
                "age": str(form.get("age") or "").strip(),
                "gender": str(form.get("gender") or "").strip(),
                "screening_date": str(form.get("screening_date") or "").strip(),
                "camera_model": str(form.get("camera_model") or "").strip(),
                "notes": str(form.get("notes") or "").strip(),
            }
            local_screening_id = str(form.get("local_screening_id") or "").strip()

        try:
            result = service.predict_bilateral(
                left_upload=left_upload,
                right_upload=right_upload,
                patient_info=patient_info,
            )
            if offline_mode:
                result.setdefault("runtime_info", {})["offline_mode"] = True
                if local_screening_id:
                    result["local_screening_id"] = local_screening_id
                result["sync_status"] = "OFFLINE_AI_COMPLETED"
            history_store.save_bilateral_screening(result)
            return result
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Bilateral inference failed while processing the uploaded images.",
            ) from exc

    @app.post("/api/predict-bilateral")
    async def predict_bilateral_endpoint(request: Request) -> dict[str, Any]:
        return await _run_bilateral_form(request, offline_mode=False)

    @app.post("/api/offline/predict-bilateral")
    async def offline_predict_bilateral_endpoint(request: Request) -> dict[str, Any]:
        """Execute genuine local bilateral inference (no external internet required) with runtime metadata."""
        return await _run_bilateral_form(request, offline_mode=True)

    @app.post("/api/screenings/operator-review")
    async def record_operator_review(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Persist an authorised operator's manual assessment after repeated unsuitable captures (never marks No DR)."""
        outcome = str(payload.get("outcome") or "").strip()
        if not outcome:
            raise HTTPException(status_code=400, detail="Operator review outcome is required.")
        if "no dr" in outcome.lower():
            raise HTTPException(
                status_code=400,
                detail="Repeated capture failure records cannot automatically assign 'No DR'.",
            )
        return history_store.save_operator_review(payload)

    @app.get("/api/camera-stats")
    async def camera_stats_endpoint() -> dict[str, Any]:
        stats = history_store.get_camera_quality_stats()
        return {"count": len(stats), "cameras": stats}

    _demo_cache: dict[str, Any] = {}

    @app.get("/api/quality-demo")
    async def quality_demo_endpoint() -> dict[str, Any]:
        if "payload" not in _demo_cache:
            _demo_cache["payload"] = build_quality_demonstration_payload()
        return _demo_cache["payload"]

    @app.post("/api/stress-test")
    async def stress_test_endpoint(
        file: UploadFile = File(...),
        transform_type: str = Form(default="blur"),
        intensity: str = Form(default="moderate"),
    ) -> dict[str, Any]:
        """Experimental robustness stress test comparing original vs perturbed image without altering saved assets."""
        if not service.loaded:
            raise HTTPException(status_code=503, detail="Trained model is not loaded.")
        data = await file.read()
        try:
            return service.run_stress_test_upload(
                filename=file.filename,
                content_type=file.content_type,
                data=data,
                transform_type=transform_type,
                intensity=intensity,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail="Stress test failed while processing the uploaded image.",
            ) from exc

    @app.get("/api/external-validation")
    async def external_validation_endpoint() -> dict[str, Any]:
        return get_external_validation_status()

    @app.get("/api/dashboard/summary")
    async def dashboard_summary() -> dict[str, Any]:
        return history_store.get_dashboard_summary()

    @app.get("/api/screenings")
    async def list_screenings(
        q: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        status: str | None = None,
        left_status: str | None = None,
        right_status: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        items = history_store.list_screenings(
            query=q,
            date_from=date_from,
            date_to=date_to,
            status=status,
            left_status=left_status,
            right_status=right_status,
            limit=limit,
        )
        return {"count": len(items), "screenings": items}

    @app.get("/api/screenings/{screening_id}")
    async def get_screening_detail(screening_id: str) -> dict[str, Any]:
        rec = history_store.get_screening(screening_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Screening record not found.")
        return rec

    @app.post("/api/sync/screenings")
    async def sync_upsert_screening(payload: dict[str, Any] = Body(...)) -> Response:
        """Idempotently register or update an offline-captured screening record on the server."""
        local_id = str(payload.get("local_screening_id") or "").strip()
        if not local_id:
            raise HTTPException(status_code=400, detail="local_screening_id is required.")
        try:
            res = history_store.upsert_sync_screening(local_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if res.get("conflict"):
            return JSONResponse(status_code=409, content=res)
        return JSONResponse(status_code=200, content=res)

    @app.post("/api/sync/screenings/{local_id}/eye")
    async def sync_upload_eye(
        local_id: str,
        eye: str = Form(...),
        file: UploadFile = File(...),
        eye_idempotency_key: str = Form(default=""),
    ) -> dict[str, Any]:
        """Upload Left (OS) or Right (OD) eye independently for an offline record and run AI analysis."""
        norm_eye = str(eye or "").strip().upper()
        if norm_eye not in ("OS", "OD"):
            raise HTTPException(status_code=400, detail="eye must be 'OS' or 'OD'.")

        status_row = history_store.get_sync_status(local_id)
        if status_row is None:
            raise HTTPException(status_code=404, detail=f"No synced screening for local_screening_id '{local_id}'.")

        replay = history_store.get_sync_eye_replay(local_id, norm_eye, eye_idempotency_key)
        if replay is not None:
            return replay

        if not service.loaded:
            raise HTTPException(
                status_code=503,
                detail="Trained model is not loaded. Record metadata saved as Pending AI Analysis.",
            )

        data = await file.read()
        eye_result = service.analyze_single_eye_upload(
            eye_code=norm_eye,
            filename=file.filename,
            content_type=file.content_type,
            data=data,
        )
        existing_rec = history_store.get_screening(status_row["screening_id"]) or {}
        if norm_eye == "OS":
            left_eye = eye_result
            right_eye = existing_rec.get("right_eye") or {"provided": False, "status": "NOT_PROVIDED"}
        else:
            left_eye = existing_rec.get("left_eye") or {"provided": False, "status": "NOT_PROVIDED"}
            right_eye = eye_result

        overall_status = service.compute_bilateral_outcome(left_eye, right_eye)
        comparison = service._format_eye_comparison(left_eye, right_eye)
        updated = history_store.update_sync_eye(
            local_screening_id=local_id,
            eye_code=norm_eye,
            eye_payload=eye_result,
            overall_status=overall_status,
            comparison=comparison,
            eye_idempotency_key=eye_idempotency_key,
        )
        return updated

    @app.post("/api/sync/screenings/{local_id}/finalize")
    async def sync_finalize_screening(
        local_id: str,
        payload: dict[str, Any] = Body(default={}),
    ) -> dict[str, Any]:
        """Finalize sync status for a bilateral/unilateral offline screening after eye transfers."""
        try:
            return history_store.finalize_sync_screening(
                local_screening_id=local_id,
                left_expected=bool(payload.get("left_expected", True)),
                right_expected=bool(payload.get("right_expected", True)),
                operator_review=payload.get("operator_review"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/sync/status/{local_id}")
    async def sync_status_endpoint(local_id: str) -> dict[str, Any]:
        rec = history_store.get_sync_status(local_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Sync record not found.")
        return rec

    @app.post("/api/report/bilateral-pdf")
    async def generate_bilateral_pdf_report(request: Request) -> Response:
        try:
            async with request.form(max_part_size=48 * 1024 * 1024) as form:
                raw_lang = form.get("language") or "en"
                report_lang = "kn" if str(raw_lang).strip().lower().startswith("kn") else "en"
                raw_json = form.get("bilateral_json") or form.get("prediction_json")
                if not isinstance(raw_json, str):
                    raise ValueError("bilateral_json field missing.")
                bilateral = json.loads(raw_json)
                if not isinstance(bilateral, dict) or ("left_eye" not in bilateral and "right_eye" not in bilateral):
                    raise ValueError("Invalid bilateral screening payload.")

                async def _read_img_bytes(field_name: str) -> bytes | None:
                    item = form.get(field_name)
                    if item is None or not hasattr(item, "read"):
                        return None
                    raw = await item.read()
                    if not raw:
                        return None
                    if len(raw) > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB limit.")
                    ext = Path(getattr(item, "filename", None) or "preview.png").suffix.lower()
                    if ext not in ALLOWED_EXTENSIONS:
                        raise HTTPException(status_code=415, detail="Unsupported image format for report.")
                    return raw

                left_bytes = await _read_img_bytes("left_file")
                right_bytes = await _read_img_bytes("right_file")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid bilateral report metadata.") from exc

        pdf_bytes = build_bilateral_screening_pdf(
            bilateral=bilateral,
            left_image_bytes=left_bytes,
            right_image_bytes=right_bytes,
            language=report_lang,
        )
        sid = str(bilateral.get("screening_id") or "bilateral_screening").replace(" ", "_")
        safe_id = "".join(ch for ch in sid if ch.isalnum() or ch in ("-", "_")) or "bilateral"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="NetraRakshak_Bilateral_Report_{safe_id}_{report_lang}.pdf"'},
        )

    return app


app = create_app()
