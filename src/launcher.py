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
DEFAULT_MODELS = ("qwen3:4b", "nomic-embed-text")
RUNTIME_MODULES = ("pypdf", "qdrant_client", "docx", "reportlab")


def run(command, **kwargs):
    return subprocess.run([str(x) for x in command], cwd=ROOT, check=True, **kwargs)


def dependency_digest() -> str:
    return hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()


def install_dependencies():
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required.")
    if not PYTHON.exists():
        print("Creating the local Python environment…", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    requirements = ROOT / "requirements.txt"
    digest = dependency_digest()
    marker = VENV / ".covtris-dependencies"
    if not marker.exists() or marker.read_text(encoding="utf-8") != digest:
        print("Installing COVTRIS dependencies…", flush=True)
        run([PYTHON, "-m", "pip", "install", "-r", requirements])
        marker.write_text(digest, encoding="utf-8")


def installed_models() -> set[str]:
    ollama = shutil.which("ollama")
    if not ollama:
        raise RuntimeError(
            "Install Ollama from https://ollama.com/download, then run this launcher again."
        )
    try:
        result = run([ollama, "list"], capture_output=True, text=True, timeout=30)
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(
            "Open Ollama and try again. The local model service is unavailable."
        ) from exc
    names = {line.split()[0] for line in result.stdout.splitlines()[1:] if line.split()}
    return names | {
        name.removesuffix(":latest") for name in names if name.endswith(":latest")
    }


def prepare_models(skip: bool, yes: bool):
    if skip:
        return
    models = installed_models()
    missing = [model for model in DEFAULT_MODELS if model not in models]
    if missing:
        print("Missing local models: " + ", ".join(missing), flush=True)
        if (
            not yes
            and input("Download these models now? [y/N] ").strip().lower() != "y"
        ):
            raise RuntimeError(
                "Download the models before starting live mode, or use --mock for a preview."
            )
        for model in missing:
            run([shutil.which("ollama"), "pull", model])


def doctor(model_check: bool) -> int:
    """Inspect the local installation without installing or starting anything."""
    problems = []
    print(f"Launcher Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        problems.append("Install Python 3.10 or newer.")
    if not PYTHON.is_file():
        problems.append("Create the local environment with the setup command.")
    else:
        marker = VENV / ".covtris-dependencies"
        if (
            not marker.is_file()
            or marker.read_text(encoding="utf-8") != dependency_digest()
        ):
            problems.append(
                "The dependency record is missing or outdated. Run setup again."
            )
        probe = (
            "import importlib.util,json,sys; "
            f"print(json.dumps([sys.version.split()[0],sys.version_info >= (3,10),"
            f"[m for m in {RUNTIME_MODULES!r} if importlib.util.find_spec(m) is None]]))"
        )
        try:
            import json

            result = run(
                [PYTHON, "-c", probe], capture_output=True, text=True, timeout=30
            )
            version, supported, missing = json.loads(result.stdout)
            print(f"Environment Python: {version}")
            if not supported:
                problems.append("Recreate the environment with Python 3.10 or newer.")
            if missing:
                problems.append("Run setup to install: " + ", ".join(missing))
            else:
                print("Runtime modules: present")
            check = subprocess.run(
                [str(PYTHON), "-m", "pip", "check"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if check.returncode:
                problems.append(
                    "Dependency consistency check failed. Run setup or inspect pip check."
                )
            else:
                print("Dependency consistency: OK")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            problems.append(f"Could not inspect the local environment: {exc}")
    if model_check:
        try:
            models = installed_models()
            missing = [model for model in DEFAULT_MODELS if model not in models]
            if missing:
                problems.append("Download models with setup: " + ", ".join(missing))
            else:
                print("Ollama and default models: available")
        except RuntimeError as exc:
            problems.append(str(exc))
    else:
        print("Model check: skipped")
    for problem in problems:
        print("Action needed: " + problem)
    print("Installation check: " + ("needs attention" if problems else "passed"))
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Set up and launch the local COVTRIS workspace."
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Install dependencies without starting the workspace",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Preview the interface without a live model"
    )
    parser.add_argument(
        "--skip-models", action="store_true", help="Use models already installed"
    )
    parser.add_argument(
        "--yes", action="store_true", help="Approve downloading missing models"
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Inspect the installation without making changes",
    )
    args = parser.parse_args()
    if args.doctor:
        return doctor(model_check=not (args.mock or args.skip_models))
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
