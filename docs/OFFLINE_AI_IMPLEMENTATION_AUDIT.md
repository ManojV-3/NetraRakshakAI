# NetraRakshak AI — Offline AI Implementation Audit (Phase 0)

Generated strictly from direct source inspection of the existing workspace prior to implementing Windows + Android Offline AI inference extensions.

## 1. Existing Architecture Overview
- **Frontend:** Vanilla HTML5, CSS3, and modular JavaScript (`src/netrarakshak/web/static/index.html`, `styles.css`, `app.js`) with Service Worker PWA (`sw.js`, `manifest.webmanifest`, `offline.html`), local IndexedDB blob queue (`js/offline_db.js`), backend sync manager (`js/sync_manager.js`), and central English/Kannada i18n (`i18n/index.js`, `i18n/locales/{en,kn}.json`).
  - **Sidebar Navigation (strictly 4 items):** `Dashboard`, `New Screening`, `Screening History`, `Reports`.
- **Backend:** FastAPI (`src/netrarakshak/web/app.py` via `create_app()`), launched by `app.py` on Uvicorn (`127.0.0.1:8000` default).
- **Persistence:** SQLite (`artifacts/screening_history.db`, class `ScreeningHistoryStore` in `src/netrarakshak/web/history_store.py`) storing metadata, structured outcomes, quality statuses, camera tracking, and idempotent sync tracking (`local_screening_id`, `idempotency_key`, `server_version`, `sync_state`). No raw retinal images or base64 Grad-CAM overlays are persisted to SQLite.
- **PDF Reporting:** ReportLab generator (`src/netrarakshak/web/pdf_report.py` + `pdf_translations.py`) supporting English (`Helvetica`) and Kannada (`C:\Windows\Fonts\Nirmala.ttc` / bundled `NotoSansKannada` TTF fallback).

## 2. Model and Checkpoint Details
- **Stage-2 Five-Class Grading Model (Default Production Checkpoint):**
  - Path: `models/best_model.pt` (`25,460,015` bytes)
  - SHA-256: `1332ec2b9ec3ba524eef9c87887cb38d6f9b2f821bbb9dd85b05bd6ece5aadeb`
  - Architecture: `torchvision.models.efficientnet_b0` (`backbone: "efficientnet_b0"`, `num_classes: 5`, head `Sequential(Dropout(p=0.25), Linear(1280, 5))`), Epoch 17 (`phase: "finetune"`).
  - Class mapping (`DR_CLASSES`): `0: No DR`, `1: Mild NPDR`, `2: Moderate NPDR`, `3: Severe NPDR`, `4: Proliferative DR`.
- **Stage-1 Dedicated Binary DR Detector:**
  - Configured by `artifacts/calibration/binary_screening_config.json`.
  - Path: `artifacts/experiments/phase9_bin_effb2_sqcrop_300/checkpoint.pt` (`31,266,957` bytes)
  - SHA-256: `84783ce9c551270a542a2465f76aa7eb73a3daeb5f85c5b225e9a6b1eab75a2f`
  - Architecture: `torchvision.models.efficientnet_b2` (`num_classes: 1` binary logit), Epoch 8 (`phase: "finetune"`).
  - Validated three-zone thresholds locked on `data/processed/val.csv` (`n=505`):
    - `no_dr_upper = 0.25`
    - `dr_detected_lower = 0.48`
    - `uncertain_band = [0.25, 0.48]`
    - `multiclass_dr_mass_caution_threshold = 0.60`

## 3. Preprocessing Configuration
From `src/netrarakshak/preprocessing.py` and checkpoint `preprocessing_config`:
- **Stage-2 (`models/best_model.pt`):**
  - `image_size`: `[224, 224]`
  - `color_space`: `RGB` (OpenCV `cv2.imread(..., IMREAD_COLOR)` -> `BGR2RGB`)
  - `resize_interpolation`: `cv2.INTER_AREA`
  - `fundus_preprocess`: `"none"`
  - Normalization: divide by `255.0`, `(x - mean) / std` with `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`, tensor layout `NCHW` `(1, 3, 224, 224)`.
- **Stage-1 Binary (`phase9_bin_effb2_sqcrop_300`):**
  - `image_size`: `[300, 300]`
  - `fundus_preprocess`: `"square_crop"` (`_crop_fundus_square_rgb`, `tol=10`, symmetric zero-padding to square before `cv2.INTER_AREA` resize)
  - Normalization: ImageNet `mean` / `std`, layout `NCHW` `(1, 3, 300, 300)`.

## 4. Grad-CAM, Calibration, Quality & Reliability
- **Grad-CAM (`src/netrarakshak/explainability.py`):**
  - Target layer: `model.features[-1]` via `get_efficientnet_target_layer(model)` (`(1, 1280, 7, 7)` activation shape on `224x224` EfficientNet-B0).
  - Computes gradient of selected `logits[0, pred_idx]` with respect to `features[-1]` activation tensor (`target_logit.backward()`), global-average-pools gradients over `(H, W)`, weights activation channels, applies ReLU, min-max normalizes `[0, 1]`, resizes with `INTER_LINEAR`, and blends JET colormap overlay (`alpha = 0.40`).
- **Temperature Calibration (`artifacts/calibration/baseline_temperature.json`):**
  - Validation-fitted scalar `T = 0.686791` (`val.csv`, `n=505`, `val_ece_after = 0.035642`).
- **Reliability (`src/netrarakshak/reliability.py` & `artifacts/calibration/reliability_thresholds.json`):**
  - Evaluates finite scores, quality status (`GOOD`/`WARNING`/`UNSUITABLE`), `max_score`, `normalized_entropy`, `top_two_margin`, and `gradcam_valid` into `Prediction available`, `Prediction available with caution`, or `Insufficient prediction reliability`.
- **Technical Image Quality (`src/netrarakshak/quality_assessment.py`):**
  - CPU OpenCV checks for resolution/validity, focus sharpness (Laplacian variance & Tenengrad), brightness/exposure, contrast, and circular retinal field of view, yielding `GOOD`, `WARNING`, or `UNSUITABLE` plus Smart Image-Quality Assistant guidance.

## 5. Existing API Endpoints (`src/netrarakshak/web/app.py`)
- Web/PWA: `GET /`, `/manifest.webmanifest`, `/sw.js`, `/offline.html`
- Diagnostics & Config: `GET /api/health`, `GET /api/checkpoints`, `POST /api/checkpoints/select`, `GET /api/model-info`, `GET /api/external-validation`, `GET /api/quality-demo`, `POST /api/stress-test`
- Quality & Inference: `POST /api/quality-assess`, `POST /api/predict`, `POST /api/predict-bilateral`
- History & Operator Review: `POST /api/screenings/operator-review`, `GET /api/dashboard/summary`, `GET /api/screenings`, `GET /api/screenings/{screening_id}`, `GET /api/camera-stats`
- Sync: `POST /api/sync/screenings`, `POST /api/sync/screenings/{local_id}/eye`, `POST /api/sync/screenings/{local_id}/finalize`, `GET /api/sync/status/{local_id}`
- PDF Reports: `POST /api/report/pdf`, `POST /api/report/bilateral-pdf`

## 6. Current Offline Implementation Status & Gaps
- Currently, browser offline capture queues patient details and retinal Blobs in IndexedDB (`PENDING_AI_ANALYSIS`) and waits for `/api/sync/...` to reach the backend.
- **Windows Offline Gap:** When running locally on Windows without internet, the FastAPI backend + PyTorch actually run locally on `127.0.0.1:8000`, so local AI inference IS possible offline—provided startup scripts, manifest validation, independent internet vs local-engine status reporting, `/api/offline/predict-bilateral`, and local result/PDF caching are cleanly wired.
- **Android Compatibility Gaps Identified:**
  1. PWA + IndexedDB alone cannot execute PyTorch `.pt` or Python `cv2` on Android devices without a cloud server.
  2. Host machine currently lacks Android SDK, Gradle (`gradle`), ADB (`adb`), `ANDROID_HOME`, and any connected physical Android device (Java 25 and Node/npm are present). Therefore Android native/Capacitor Kotlin modules and exported ONNX models can be built, verified for PyTorch parity, and unit-tested in Python, while Gradle APK compilation and physical Android phone benchmarking remain blocked until executed on an Android SDK + hardware device environment.

## 7. Proposed Changes
1. Add `models/offline_model_manifest.json` and `src/netrarakshak/offline_manifest.py` to enforce SHA-256 + configuration validation across Windows and Android.
2. Extend `src/netrarakshak/web/inference_service.py`, `history_store.py`, and `app.py` with manifest verification, inference state visibility, `/api/offline/predict-bilateral`, and offline-completed sync semantics (`OFFLINE_AI_COMPLETED`, `PENDING_CLOUD_SYNC`, `CLOUD_SYNC_COMPLETED`, `CLOUD_REANALYSIS_AVAILABLE`).
3. Add `start_netrarakshak_offline.bat` and `start_netrarakshak_offline.ps1` with offline dependency, venv, and checkpoint checks.
4. Export verified ONNX models (`mobile/android/app/src/main/assets/models/`) for EfficientNet-B0 (dual-output logits + `features[-1]` + exact classifier weights for mathematically exact Grad-CAM) and EfficientNet-B2 Stage-1 binary detector, plus PyTorch vs ONNX parity & Grad-CAM verification scripts/tests.
5. Implement complete native Android / Capacitor bridge Kotlin sources under `mobile/android/` (manifest validation, preprocessor, ONNX Runtime classifier, exact head-gradient Grad-CAM, OpenCV-equivalent/native quality heuristics, Keystore-backed storage, Android `PdfDocument` bilingual reports, WorkManager cloud sync).
6. Update frontend UX (`index.html`, `styles.css`, `app.js`, `js/offline_db.js`, `js/sync_manager.js`, `i18n/locales/{en,kn}.json`) to show independent Internet vs Local AI vs Cloud Sync statuses and support immediate offline screening + local PDF when a local inference runtime is ready.

## 8. Untouched / Preserved Assets
- `models/best_model.pt` (original checkpoint bytes must NEVER be modified or overwritten)
- `artifacts/experiments/phase9_bin_effb2_sqcrop_300/checkpoint.pt`
- `data/processed/train.csv`, `data/processed/val.csv`, `data/processed/test.csv`
- `artifacts/calibration/baseline_temperature.json`, `binary_screening_config.json`, `reliability_thresholds.json`
- All existing 4-link sidebar navigation and Phase 1–13 backend capabilities.
