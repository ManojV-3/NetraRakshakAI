# NetraRakshak AI — Offline AI Validation Report

## 1. Automated Verification Summary
All Windows, backend, PWA, i18n, bilingual PDF, manifest validation, Windows local offline inference, ONNX export, and analytical Grad-CAM parity tests passed after final code edits:
- **Command:** `.venv\Scripts\python.exe -m unittest discover -s tests -v`
- **Outcome:** **`Ran 59 tests in 89.704s — OK (0 failures, 0 errors, 0 skipped)`**
- **Cross-Runtime Model & Grad-CAM Parity (`n = 25` APTOS validation samples, 5/class across `0..4`):**
  - Top-1 5-Class Prediction Agreement: **`100.0%` (`25/25`, `5/5` per class)**
  - Max Absolute Logit Diff (ONNX vs PyTorch): **`0.00016999`**
  - Max Absolute Probability Diff: **`0.0000153`** (`mean = 1.22e-6`)
  - Stage-1 Binary DR Prob Diff: **`0.00000758`**
  - Grad-CAM Min Pearson $r$: **`0.99999997`** | Max Heatmap Diff: **`0.00012961`**

## 2. Verification Matrix Across Acceptance Criteria

| Requirement | Status | Verification Evidence |
| --- | --- | --- |
| Windows Genuine Offline AI Inference | **Verified & Passed** | `POST /api/offline/predict-bilateral`, `/api/health`, `start_netrarakshak_offline.{bat,ps1}`, `tests/test_true_offline_ai.py` |
| Shared Manifest & SHA-256 Tamper Rejection | **Verified & Passed** | `models/offline_model_manifest.json`, `offline_manifest.py`, tamper test in `test_true_offline_ai.py` |
| Bilateral Independent OS/OD + Partial Failure | **Verified & Passed** | `tests/test_bilateral_screening.py`, `tests/test_offline_sync.py`, `tests/test_true_offline_ai.py` |
| Genuine Grad-CAM (PyTorch + Exported ONNX) | **Verified & Passed** | `tests/test_explainability.py`, `tests/test_true_offline_ai.py`, `artifacts/offline_eval/parity_metrics.json` |
| Offline Technical Image-Quality Assessment | **Verified & Passed** | `quality_assessment.py`, `tests/test_quality_assessment.py` |
| Offline Bilingual PDF Reports (EN + ಕನ್ನಡ) | **Verified & Passed** | `pdf_report.py`, `tests/test_multilingual_i18n_pdf.py`, `tests/test_true_offline_ai.py` |
| Idempotent Cloud Sync & Version Preservation | **Verified & Passed** | `tests/test_offline_sync.py`, `tests/test_true_offline_ai.py` |
| Android Runtime Evaluation & ONNX Export | **Verified & Passed** | `docs/ANDROID_INFERENCE_RUNTIME_EVALUATION.md`, `mobile/android/app/src/main/assets/models/*.onnx` |
| Android APK Build & Physical Device Testing | **Incomplete (Blocked by Missing Host SDK/Device)** | Kotlin & Capacitor implementation complete under `mobile/android/`, but Android SDK, Gradle, ADB, and physical Android hardware are not present on this host; live APK compilation, ART execution, and physical device latency/battery benchmarks remain to be executed on an Android SDK host + physical Android device. |
| Interactive Browser Screenshots (DevTools) | **Incomplete (Blocked by Host DevTools Port)** | Chrome DevTools MCP unavailable (`DevToolsActivePort` missing on host); HTTP `200 OK` route & asset serving verified directly against running FastAPI server on `127.0.0.1:8000`. |

## 3. Clinical & Research Scope Disclaimer
All Windows and Android screening outputs, five-class ICDR scores, binary DR decisions, Grad-CAM visualizations, and PDF reports remain research screening indicators only and are **not** clinically validated medical diagnoses.
