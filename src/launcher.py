"""Local setup and supervised launcher for a source checkout or extracted release."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RESTART = 75


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], cwd=ROOT, check=True, **kwargs)


def install_dependencies():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required.")
    if not PYTHON.exists():
        print("Creating the local Python environment…", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    requirements = ROOT / "requirements.txt"
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = VENV / ".covtris-dependencies"
    if not marker.exists() or marker.read_text(encoding="utf-8") != digest:
        print("Installing COVTRIS dependencies…", flush=True)
        run([PYTHON, "-m", "pip", "install", "-r", requirements])
        marker.write_text(digest, encoding="utf-8")


def prepare_models(skip: bool, yes: bool):
    if skip:
        return
    ollama = shutil.which("ollama")
    if not ollama:
        raise RuntimeError("Install Ollama from https://ollama.com/download, then run this launcher again.")
    try:
        result = run([ollama, "list"], capture_output=True, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("Open Ollama and try again. The local model service is unavailable.") from exc
    missing = [model for model in ("qwen3:4b", "nomic-embed-text")
               if model not in result.stdout]
    if missing:
        print("Missing local models: " + ", ".join(missing), flush=True)
        if not yes and input("Download these models now? [y/N] ").strip().lower() != "y":
            raise RuntimeError("Download the models before starting live mode, or use --mock for a preview.")
        for model in missing:
            run([ollama, "pull", model])


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up and launch the local COVTRIS workspace.")
    parser.add_argument("--no-launch", action="store_true", help="Install dependencies without starting the workspace")
    parser.add_argument("--mock", action="store_true", help="Preview the interface without a live model")
    parser.add_argument("--skip-models", action="store_true", help="Use models already installed")
    parser.add_argument("--yes", action="store_true", help="Approve downloading missing models")
    args = parser.parse_args()
    try:
        install_dependencies()
        if not args.mock:
            prepare_models(args.skip_models, args.yes)
        if args.no_launch:
            print("Setup complete.")
            return 0
        command = [str(PYTHON), "-m", "src.web_ui", "--managed", "--open-browser"]
        if args.mock:
            command.extend(["--mode", "mock"])
        while True:
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode != RESTART:
                return result.returncode
            command = [item for item in command if item != "--open-browser"]
    except (RuntimeError, subprocess.SubprocessError, OSError, EOFError) as exc:
        print("Setup could not finish: " + str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
