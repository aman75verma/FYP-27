$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Bootstrapping project environment and models..."
    python (Join-Path $Root "setup.py")
} else {
    & $Py (Join-Path $Root "setup.py") --check-only
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Completing missing setup steps..."
        & $Py (Join-Path $Root "setup.py")
    }
}

$env:OLLAMA_MODELS = Join-Path $Root "pipeline\models\ollama"
Write-Host "Launching MediTOD Streamlit Dashboard on http://localhost:8501 ..."
& $Py -m streamlit run (Join-Path $Root "pipeline\app.py") --server.port 8501
