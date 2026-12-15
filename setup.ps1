$ErrorActionPreference = "Stop"

Write-Host "=== COVTRIS-RAG Local Setup (Windows) ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating Python virtual environment..."
    python -m venv .venv
}

Write-Host "[2/4] Installing dependencies from requirements.txt..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[3/4] Created default .env from .env.example."
} else {
    Write-Host "[3/4] Using existing .env configuration."
}

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "[4/4] Checking local Ollama models..."
    $models = ollama list 2>$null
    if ($models -notmatch "qwen3:4b") { ollama pull qwen3:4b }
    if ($models -notmatch "nomic-embed-text") { ollama pull nomic-embed-text }
} else {
    Write-Warning "Ollama not found in PATH. Install from https://ollama.com/download and pull qwen3:4b & nomic-embed-text."
}

Write-Host "Running unit tests..." -ForegroundColor Green
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

Write-Host "`nSetup complete! Start with: .\.venv\Scripts\python.exe run.py" -ForegroundColor Green
