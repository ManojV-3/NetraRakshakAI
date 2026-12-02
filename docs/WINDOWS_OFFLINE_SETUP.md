# Windows Offline Screening Setup & Startup Guide

## 1. Prerequisites (Initial Setup While Connected)
1. Virtual environment at `.venv\Scripts\python.exe` with dependencies installed from `requirements.txt` (plus `onnx`, `onnxscript`, `onnxruntime` for Android ONNX export/verification).
2. Preserved trained model files:
   - `models/best_model.pt` (`EfficientNet-B0`, 5-class grading)
   - `artifacts/experiments/phase9_bin_effb2_sqcrop_300/checkpoint.pt` (`EfficientNet-B2`, Stage-1 binary detector)
   - `models/offline_model_manifest.json` (shared SHA-256 manifest)

*(If regenerating the manifest and Android ONNX exports while online/local:)*
```powershell
.venv\Scripts\python.exe -m src.netrarakshak.offline_export
```

## 2. Running Completely Offline on Windows
Disconnect Wi-Fi / Ethernet, then launch via either provided offline startup script:
- **Batch launcher:** Double-click `start_netrarakshak_offline.bat` or run from Command Prompt:
  ```bat
  start_netrarakshak_offline.bat
  ```
- **PowerShell launcher:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\start_netrarakshak_offline.ps1
  ```

Both launchers perform **zero network calls** and **never invoke pip**:
1. Detect `.venv\Scripts\python.exe`.
2. Verify `torch`, `torchvision`, `cv2`, `fastapi`, `uvicorn`, and `reportlab` are already installed.
3. Verify `models/best_model.pt` and run `validate_offline_manifest()` against `models/offline_model_manifest.json`.
4. Set `NETRARAKSHAK_OFFLINE=1`, launch FastAPI on `http://127.0.0.1:8000`, poll `/api/health`, and open the workspace in the default browser.

## 3. Verifying Offline Readiness in UI
- The header status badge automatically reads **`Offline AI Ready`** when internet is off and the local PyTorch model has passed manifest verification.
- Upload Left Eye (`OS`) and/or Right Eye (`OD`), confirm patient consent, and click **Run Bilateral AI Screening** (calls local `/api/offline/predict-bilateral` with PyTorch CUDA/CPU, Grad-CAM, quality checks, calibration, and reliability).
- Generate downloadable English or Kannada PDF reports immediately via local ReportLab (`/api/report/bilateral-pdf`).
- Screened records persist in local SQLite (`artifacts/screening_history.db`) and browser IndexedDB across restarts.
