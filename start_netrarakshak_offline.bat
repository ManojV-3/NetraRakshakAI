@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ====================================================================
echo   NetraRakshak AI - Windows Local Offline Screening Launcher
echo ====================================================================

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%~dp0.venv".
    echo Please complete initial Python setup first while connected:
    echo   uv venv .venv ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

if not exist "models\best_model.pt" (
    echo [ERROR] Trained model checkpoint missing: models\best_model.pt
    echo Local offline inference requires the preserved APTOS EfficientNet-B0 checkpoint.
    pause
    exit /b 1
)

if not exist "models\offline_model_manifest.json" (
    echo [ERROR] Shared model manifest missing: models\offline_model_manifest.json
    echo Regenerate manifest with: %PYTHON_EXE% -m src.netrarakshak.offline_export
    pause
    exit /b 1
)

echo [1/3] Verifying offline Python dependencies and model manifest...
"%PYTHON_EXE%" -c "import torch, torchvision, cv2, fastapi, uvicorn, reportlab; from src.netrarakshak.offline_manifest import validate_offline_manifest; r = validate_offline_manifest(); assert r['valid'], r['errors']; print('Manifest valid:', r['manifest_version'], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
if errorlevel 1 (
    echo [ERROR] Offline verification failed. Check dependencies or model manifest integrity.
    pause
    exit /b 1
)

set "NETRARAKSHAK_OFFLINE=1"
if "%NETRARAKSHAK_HOST%"=="" set "NETRARAKSHAK_HOST=127.0.0.1"
if "%NETRARAKSHAK_PORT%"=="" set "NETRARAKSHAK_PORT=8000"

echo [2/3] Launching local FastAPI inference server at http://%NETRARAKSHAK_HOST%:%NETRARAKSHAK_PORT% ...
start "" /b "%PYTHON_EXE%" app.py

echo [3/3] Waiting for local AI engine readiness...
"%PYTHON_EXE%" -c "import time, urllib.request, json, sys; url='http://%NETRARAKSHAK_HOST%:%NETRARAKSHAK_PORT%/api/health'; ok=False
for _ in range(30):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            d = json.loads(r.read())
            if d.get('service_running'):
                print('Local AI Engine Ready | Model Loaded:', d.get('model_loaded'), '| Device:', d.get('device_name'))
                ok=True; break
    except Exception:
        time.sleep(0.5)
sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo [ERROR] Local server did not respond on http://%NETRARAKSHAK_HOST%:%NETRARAKSHAK_PORT%/api/health
    pause
    exit /b 1
)

start "" "http://%NETRARAKSHAK_HOST%:%NETRARAKSHAK_PORT%"
echo NetraRakshak AI Offline Workspace opened in default browser.
echo Keep this console window open while screening; press Ctrl+C or close to stop server.
pause >nul
