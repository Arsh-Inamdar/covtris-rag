"""Check the workspace in an isolated copy of the source checkout."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Use the installed Ollama models"
    )
    args = parser.parse_args()
    mode = "ollama" if args.live else "mock"
    with tempfile.TemporaryDirectory(prefix="covtris-install-") as temp:
        root = Path(temp)
        for name in ("src", "eval", "benchmarks", "web"):
            shutil.copytree(
                ROOT / name,
                root / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        (root / "data").mkdir()
        for name in ("multidomain_corpus.json", "sample_gdpr.json"):
            shutil.copy2(ROOT / "data" / name, root / "data" / name)
        env = os.environ.copy()
        env.update(
            {
                "PYTHONUTF8": "1",
                "PDF_DB_PATH": str(root / "data/vector_store.db"),
                "CHAT_DB_PATH": str(root / "data/chat_history.db"),
                "QDRANT_PATH": str(root / "data/qdrant_db"),
            }
        )
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "src.web_ui",
                "--mode",
                mode,
                "--vector-db",
                "sqlite",
                "--port",
                "0",
            ],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        lines: queue.Queue[str] = queue.Queue()

        def read_output():
            for line in process.stdout:
                lines.put(line)

        threading.Thread(target=read_output, daemon=True).start()
        output = []
        try:
            deadline = time.monotonic() + (600 if args.live else 90)
            address = None
            while time.monotonic() < deadline:
                try:
                    line = lines.get(timeout=1)
                    output.append(line)
                    match = re.search(
                        r"Console & API live at: (http://127\.0\.0\.1:\d+)", line
                    )
                    if match:
                        address = match.group(1)
                        break
                except queue.Empty:
                    if process.poll() is not None:
                        break
            if not address:
                raise RuntimeError("Workspace did not start.\n" + "".join(output))
            with urlopen(address, timeout=15) as response:
                assert "COVTRIS" in response.read().decode("utf-8")
            with urlopen(address + "/api/health", timeout=15) as response:
                health = json.load(response)
                assert health["status"] == "ok" and health["mode"] == mode
                if args.live:
                    assert health["ollama_reachable"], "Ollama is unavailable"
            query = (
                "What does reciprocal rank fusion combine?" if args.live else "Hello"
            )
            request = Request(
                address + "/api/query",
                data=json.dumps({"query": query, "web_fallback": False}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=300 if args.live else 30) as response:
                answer = json.load(response)
                assert answer.get("answer") and answer.get("decision")
            print(
                f"Install smoke passed. Workspace page, health and {mode} query responded."
            )
            if args.live:
                print(
                    "Decision:",
                    answer["decision"],
                    "| Source:",
                    answer.get("source_label", ""),
                )
            return 0
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout:
                process.stdout.close()


if __name__ == "__main__":
    raise SystemExit(main())
