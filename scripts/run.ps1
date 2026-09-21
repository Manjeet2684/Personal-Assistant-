# Start Personal Assistant on http://127.0.0.1:8000
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "No virtualenv found. Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
}

if (-not (Test-Path (Join-Path $root "app\static\index.html"))) {
    Write-Host "UI not built yet. Building web/ ..." -ForegroundColor Yellow
    Push-Location (Join-Path $root "web")
    npm install
    npm run build
    Pop-Location
}

& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
