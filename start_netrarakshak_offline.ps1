$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "=== NetraRakshak AI - Windows Offline Launcher (PowerShell) ===" -ForegroundColor Cyan

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Error "Virtual environment missing at $pythonExe. Install dependencies while online first."
    exit 1
}
if (-not (Test-Path (Join-Path $PSScriptRoot "models\best_model.pt"))) {
    Write-Error "Trained checkpoint models\best_model.pt is missing."
    exit 1
}
if (-not (Test-Path (Join-Path $PSScriptRoot "models\offline_model_manifest.json"))) {
    Write-Error "Shared model manifest models\offline_model_manifest.json is missing."
    exit 1
}

& $pythonExe -c "import torch, torchvision, cv2, fastapi, uvicorn, reportlab; from src.netrarakshak.offline_manifest import validate_offline_manifest; r = validate_offline_manifest(); assert r['valid'], r['errors']; print('Manifest:', r['manifest_version'], '| CUDA:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency or model manifest check failed."
    exit 1
}

$env:NETRARAKSHAK_OFFLINE = "1"
if (-not $env:NETRARAKSHAK_HOST) { $env:NETRARAKSHAK_HOST = "127.0.0.1" }
if (-not $env:NETRARAKSHAK_PORT) { $env:NETRARAKSHAK_PORT = "8000" }
$baseUrl = "http://$($env:NETRARAKSHAK_HOST):$($env:NETRARAKSHAK_PORT)"

$proc = Start-Process -FilePath $pythonExe -ArgumentList "app.py" -WorkingDirectory $PSScriptRoot -PassThru -NoNewWindow
Write-Host "Started local inference service (PID $($proc.Id)) at $baseUrl"

$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "$baseUrl/api/health" -TimeoutSec 2
        if ($resp.service_running) {
            Write-Host "Ready | model_loaded=$($resp.model_loaded) | device=$($resp.device_name)" -ForegroundColor Green
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $ready) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Write-Error "Server failed to become healthy at $baseUrl/api/health"
    exit 1
}

Start-Process $baseUrl
Wait-Process -Id $proc.Id
