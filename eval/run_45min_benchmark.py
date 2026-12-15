"""Automated 45-50 minute live Ollama benchmark runner: val AURC calibration + stratified held-out test."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n=== [{label}] ===", flush=True)
    print(" ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"Step '{label}' failed with exit code {proc.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 45-50 min validation calibration + stratified held-out test.")
    parser.add_argument("--mode", choices=["ollama", "mock"], default="ollama")
    parser.add_argument("--val-systems", default="confidence,covtris")
    parser.add_argument("--test-systems", default="traditional,baseline,fva,covtris")
    parser.add_argument("--test-limit", type=int, default=30, help="Stratified test cases across 5 domains & 3 categories")
    parser.add_argument("--num-ctx", type=int, default=1536)
    parser.add_argument("--val-nli", action="store_true", default=True, help="Run NLI entailment audit on val split")
    parser.add_argument("--no-val-nli", action="store_false", dest="val_nli")
    parser.add_argument("--val-dir", default="eval/v2_val")
    parser.add_argument("--test-dir", default="eval/v2_test")
    args = parser.parse_args()

    t_start = time.perf_counter()
    py = sys.executable

    val_dir = Path(args.val_dir)
    if not val_dir.is_absolute():
        val_dir = ROOT / val_dir
    test_dir = Path(args.test_dir)
    if not test_dir.is_absolute():
        test_dir = ROOT / test_dir

    val_cmd = [
        py,
        "eval/run_eval.py",
        "--mode",
        args.mode,
        "--dataset",
        "v2",
        "--split",
        "val",
        "--systems",
        args.val_systems,
        "--calibrate",
        "--save",
        "--resume",
        "--num-ctx",
        str(args.num_ctx),
        "--output-dir",
        str(val_dir),
    ]
    if args.val_nli:
        val_cmd.append("--nli-audit")
    run_step(val_cmd, "Phase 1: Validation AURC Calibration (N=30)")

    best_tau = 0.015
    cal_path = val_dir / "calibration_report.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        prism_cal = cal.get("COVTRIS-RAG") or cal.get("PRISM-RAG") or cal.get("ConfidenceRAG") or {}
        raw_tau = float(prism_cal.get("best_tau", 0.0))
        if raw_tau > 0.0:
            best_tau = raw_tau
        print(f"\nCalibrated threshold selected from val: tau* = {best_tau:.4f}", flush=True)

    test_cmd = [
        py,
        "eval/run_eval.py",
        "--mode",
        args.mode,
        "--dataset",
        "v2",
        "--split",
        "test",
        "--stratified-limit",
        str(args.test_limit),
        "--systems",
        args.test_systems,
        "--min-retrieval-score",
        f"{best_tau:.4f}",
        "--save",
        "--resume",
        "--num-ctx",
        str(args.num_ctx),
        "--output-dir",
        str(test_dir),
    ]
    run_step(test_cmd, f"Phase 2: Stratified Held-Out Test (N={args.test_limit})")

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"\nCompleted full 2-phase benchmark in {elapsed_min:.2f} minutes!", flush=True)
    print(f" - Validation report: {val_dir / 'paper_metrics_report.md'}", flush=True)
    print(f" - Calibration report: {cal_path}", flush=True)
    print(f" - Test report:        {test_dir / 'paper_metrics_report.md'}", flush=True)
    print(f" - Test LaTeX table:   {test_dir / 'results_latex_table.tex'}", flush=True)


if __name__ == "__main__":
    main()
