# NetraRakshak AI — Cross-Platform Offline AI Architecture

## 1. Unified Architecture Principle
NetraRakshak AI preserves a single shared frontend (`src/netrarakshak/web/static/`) and a single canonical trained model specification (`models/offline_model_manifest.json`) across **Windows Laptop/Desktop** and **Android Mobile** targets:

| Layer | Windows Local Offline | Android Native + Capacitor Bridge | Cloud / Sync Backend |
| --- | --- | --- | --- |
| **UI & i18n Shell** | Vanilla HTML5/CSS3/JS + PWA Service Worker (`sw.js`, `en.json` / `kn.json`) | Same static web bundle hosted inside Capacitor WebView (`mobile/capacitor.config.json`) | FastAPI static serving |
| **Native Bridge** | `NRNativeBridge` (`static/js/native_bridge.js`) -> loopback `/api/*` | `NRNativeBridge` -> `NetraRakshakOfflinePlugin.kt` (`@CapacitorPlugin`) | Standard HTTPS `/api/*` |
| **Model Manifest Check** | `src/netrarakshak/offline_manifest.py` validates SHA-256 on startup | `ModelManifestValidator.kt` verifies bundled asset SHA-256 before loading | `DRScreeningService.load()` |
| **Stage-1 Binary DR Detector** | `phase9_bin_effb2_sqcrop_300/checkpoint.pt` (PyTorch CPU/CUDA, 300x300 `square_crop`) | `netrarakshak_effb2_stage1_binary.onnx` (ONNX Runtime CPU, 300x300 `square_crop`) | Same PyTorch checkpoint |
| **Stage-2 5-Class Classifier** | `models/best_model.pt` (EfficientNet-B0, 224x224, `T=0.686791`) | `netrarakshak_effb0_stage2.onnx` (ONNX Runtime CPU, dual outputs `logits` + `features_last`) | Same PyTorch checkpoint |
| **Grad-CAM Engine** | `explainability.py` (`torch.autograd` on `features[-1]`) | `EfficientNetGradCam.kt` (live `features[-1]` + exact classifier weight `W[k, c] / 49`) | `explainability.py` |
| **Quality Assessment** | `quality_assessment.py` (CPU OpenCV heuristics) | `RetinalQualityAssessor.kt` (native Bitmap Laplacian/exposure/contrast/FOV heuristics) | `quality_assessment.py` |
| **Offline Storage** | Browser IndexedDB binary Blobs (`offline_db.js`, optional Web Crypto AES-GCM) + SQLite history (`history_store.py`) | Android app-private `context.filesDir/offline_vault/` encrypted with Android KeyStore AES-256-GCM (`OfflineScreeningStore.kt`) + IndexedDB | SQLite `screenings` table |
| **Offline PDF Reports** | Local ReportLab (`pdf_report.py`, English + Kannada `Nirmala.ttc`) | Native Android `BilateralPdfGenerator.kt` (`PdfDocument` + `StaticLayout` EN/KN) | ReportLab `/api/report/bilateral-pdf` |
| **Sync Engine** | `sync_manager.js` -> `POST /api/sync/screenings` (idempotent + conflict check) | `CloudSyncWorker.kt` (WorkManager) + `sync_manager.js` | `history_store.py` |

## 2. Independent Connectivity vs Inference Readiness States
`NRSyncManager` evaluates network connectivity and AI runtime availability separately:
- **Internet Online / Offline:** `navigator.onLine`
- **Local AI Engine:** `service_running` + `model_loaded` + `manifest_valid` + `gradcam_available`
- **Cloud Sync State:** `OFFLINE_AI_COMPLETED` -> `PENDING_SYNC` -> `FULLY_SYNCED` (or `CONFLICT` / `SYNC_FAILED`)

When internet is disconnected on Windows (`NETRARAKSHAK_OFFLINE=1` or Wi-Fi off) with a running local server, or inside Android Capacitor with ONNX loaded, the header reports **`Offline AI Ready`** and keeps bilateral screening, Grad-CAM, and PDF export enabled without internet.

## 3. Cloud Sync Preservation Rules
When pre-computed offline screenings (`OFFLINE_AI_COMPLETED` + `offline_ai_result`) sync back online via `POST /api/sync/screenings`:
1. Existing offline predictions, model version (`sync_meta.offline_model_version`), and runtime (`sync_meta.offline_runtime`) are preserved as recorded.
2. Stale/mismatched client edits trigger `HTTP 409 Conflict` rather than silently overwriting newer server records.
3. If the server model version differs, `cloud_reanalysis_available: true` is flagged explicitly as an optional separate operation.
