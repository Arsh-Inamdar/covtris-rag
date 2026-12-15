#!/usr/bin/env bash
set -euo pipefail

echo "=== COVTRIS-RAG Local Setup (macOS / Linux) ==="

if [ ! -d ".venv" ]; then
  echo "[1/4] Creating Python virtual environment..."
  python3 -m venv .venv
fi

echo "[2/4] Installing dependencies from requirements.txt..."
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "[3/4] Created default .env from .env.example."
fi

if command -v ollama >/dev/null 2>&1; then
  echo "[4/4] Pulling required Ollama models..."
  ollama pull qwen3:4b
  ollama pull nomic-embed-text
else
  echo "Warning: Ollama not found. Install from https://ollama.com/download before running live mode."
fi

./.venv/bin/python -m unittest discover -s tests -v
echo "Setup complete! Start with: ./.venv/bin/python run.py"
