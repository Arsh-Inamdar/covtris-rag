"""Run disjoint benchmark systems on two GPUs and collect their metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.combined_reporting import write_combined_research
from benchmarks.grouped_splits import apply_manifest
from benchmarks.dataset_intake import inspect_dataset

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (
    "b0,b1,traditional,baseline,fva",
    "prism,no-decomposition,no-counter,no-coverage,no-audit",
)


def build_commands(args, output: Path):
    commands = []
    corpus_file = getattr(args, "corpus_file", None)
    eval_file = getattr(args, "eval_file", None)
    for i, systems in enumerate(GROUPS):
        command = [
            sys.executable,
            "-m",
            "eval.run_eval",
            "--mode",
            args.mode,
            "--dataset",
            "custom" if corpus_file else "v2",
            "--split",
            args.split,
            "--suite",
            "standard",
            "--systems",
            systems,
            "--num-ctx",
            str(args.num_ctx),
            "--seed",
            str(args.seed),
            "--save",
            "--output-dir",
            str(output / f"worker_{i}"),
        ]
        if args.mode == "transformers":
            command += ["--model", args.model, "--embed-model", args.embed_model]
            command += ["--load-in-4bit"] if args.four_bit else ["--no-load-in-4bit"]
        if corpus_file:
            command += [
                "--corpus-file",
                str(corpus_file),
                "--eval-file",
                str(eval_file),
            ]
        if getattr(args, "split_manifest", None):
            command += ["--split-manifest", str(args.split_manifest)]
        if args.domains:
            command += ["--domains", args.domains]
        if args.stratified_limit:
            command += ["--stratified-limit", str(args.stratified_limit)]
        elif args.limit:
            command += ["--limit", str(args.limit)]
        if args.deadline:
            command += ["--deadline-minutes", str(args.deadline)]
        if args.resume:
            command += ["--resume"]
        commands.append(command)
    return commands


def load_cases(split_manifest: Path | None = None, eval_file: Path | None = None):
    dataset = eval_file or ROOT / "data" / "eval_v2.json"
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    return apply_manifest(cases, dataset, split_manifest) if split_manifest else cases


def collect_metrics(
    output: Path, split_manifest: Path | None = None, eval_file: Path | None = None
):
    rows, metadata = [], []
    for i in range(2):
        folder = output / f"worker_{i}"
        meta = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        metadata.append(meta)
        with (folder / "metrics_summary.csv").open(encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    for field in (
        "dataset",
        "split",
        "corpus_sha256",
        "eval_sha256",
        "split_manifest_sha256",
        "cases",
        "mode",
        "seed",
        "model",
        "embed_model",
        "num_ctx",
        "stratified_limit",
        "domains",
    ):
        if metadata[0].get(field) != metadata[1].get(field):
            raise ValueError(
                f"Worker metadata differs for {field}; inspect individual runs."
            )
    if not rows:
        raise ValueError("No metrics were produced.")
    if len({row["system"] for row in rows}) != len(rows):
        raise ValueError("Duplicate systems in worker results.")
    with (output / "combined_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_cases = load_cases(split_manifest, eval_file)
    selected_ids = set()
    for i in range(2):
        with (output / f"worker_{i}" / "results.jsonl").open(
            encoding="utf-8"
        ) as stream:
            selected_ids.update(
                str(json.loads(line)["id"]) for line in stream if line.strip()
            )
    selection = output / "selection.json"
    if selection.is_file():
        planned_ids = set(json.loads(selection.read_text(encoding="utf-8"))["case_ids"])
    else:
        planned_ids = selected_ids
    cases = [case for case in all_cases if str(case["id"]) in planned_ids]
    research = write_combined_research(
        output, cases, seed=int(metadata[0].get("seed", 42))
    )
    complete = (
        not any(m.get("partial_run", True) for m in metadata)
        and not research["partial_run"]
    )
    lines = [
        "# Two-worker benchmark",
        "",
        f"Status: {'complete for selected cases' if complete else 'partial'}",
        "",
        "| System | Queries | Decision accuracy | Mean latency (ms) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['system']} | {row['queries']} | "
            f"{float(row['accuracy']):.1%} | {float(row['mean_latency_ms']):.1f} |"
        )
    lines += [
        "",
        "Each worker ran a different set of systems on the same selected cases.",
        "Latency is measured under concurrent execution. Use isolated runs for latency comparisons.",
        "Combined tables, paired comparisons, LaTeX and SVG figures are in this directory.",
        "Review the individual worker reports and answer claims before drawing conclusions.",
    ]
    (output / "combined_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["transformers", "mock"], default="transformers"
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--split-manifest", type=Path, help="Optional frozen group split manifest"
    )
    parser.add_argument(
        "--corpus-file", type=Path, help="Custom passage JSON, used with --eval-file"
    )
    parser.add_argument(
        "--eval-file", type=Path, help="Custom question JSON, used with --corpus-file"
    )
    parser.add_argument(
        "--domains", default="", help="Comma-separated domains to include"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument(
        "--embed-model", default="sentence-transformers/all-MiniLM-L6-v2"
    )
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--limit", type=int, default=1, help="Leading cases, 0 for all"
    )
    selection.add_argument(
        "--stratified-limit", type=int, default=0, help="Balanced sample size"
    )
    parser.add_argument("--deadline", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument(
        "--four-bit", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if bool(args.corpus_file) != bool(args.eval_file):
        parser.error("Provide both --corpus-file and --eval-file for a custom dataset.")
    if args.corpus_file:
        args.corpus_file = args.corpus_file.resolve()
        args.eval_file = args.eval_file.resolve()
        try:
            inspect_dataset(
                args.corpus_file,
                args.eval_file,
                allow_overlap=bool(args.split_manifest),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Invalid custom dataset: {exc}")
    if args.split_manifest:
        if not args.split_manifest.is_absolute():
            args.split_manifest = ROOT / args.split_manifest
        args.split_manifest = args.split_manifest.resolve()
    devices = args.devices.split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or not all(devices):
        parser.error("--devices needs two distinct visible device identifiers")
    if args.limit < 0 or args.stratified_limit < 0 or args.deadline < 0:
        parser.error("Selection size and deadline must be nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    from eval.run_eval import select_stratified_cases

    try:
        all_cases = load_cases(args.split_manifest, args.eval_file)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Invalid split manifest: {exc}")
    cases = [case for case in all_cases if case["split"] == args.split]
    if args.domains:
        domains = {name.strip() for name in args.domains.split(",") if name.strip()}
        available = {case.get("domain") for case in all_cases}
        if not domains or not domains <= available:
            parser.error("Unknown or empty domain selection.")
        cases = [case for case in cases if case.get("domain") in domains]
    if not cases:
        parser.error("The selection contains no cases.")
    if args.stratified_limit:
        cases = select_stratified_cases(cases, args.stratified_limit)
    elif args.limit:
        cases = cases[: args.limit]
    manifest = {
        "split": args.split,
        "domains": args.domains,
        "seed": args.seed,
        "split_manifest_sha256": hashlib.sha256(
            args.split_manifest.read_bytes()
        ).hexdigest()
        if args.split_manifest
        else None,
        "custom_corpus_sha256": hashlib.sha256(
            args.corpus_file.read_bytes()
        ).hexdigest()
        if args.corpus_file
        else None,
        "custom_eval_sha256": hashlib.sha256(args.eval_file.read_bytes()).hexdigest()
        if args.eval_file
        else None,
        "stratified_limit": args.stratified_limit,
        "leading_limit": 0 if args.stratified_limit else args.limit,
        "evaluation_deadline_minutes_per_worker": args.deadline,
        "case_ids": [case["id"] for case in cases],
    }
    manifest_path = output / "selection.json"
    if manifest_path.exists():
        if (
            not args.resume
            or json.loads(manifest_path.read_text(encoding="utf-8")) != manifest
        ):
            parser.error(
                "Existing selection differs or --resume was not supplied. Choose a new output directory."
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + chr(10), encoding="utf-8"
        )
    processes, logs = [], []
    try:
        for i, command in enumerate(build_commands(args, output)):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = devices[i]
            env["HF_LOAD_IN_4BIT"] = "1" if args.four_bit else "0"
            log = (output / f"worker_{i}.log").open("a", encoding="utf-8")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            )
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("A benchmark worker failed. Inspect worker logs.")
            time.sleep(1)
        if any(p.returncode for p in processes):
            raise RuntimeError("A benchmark worker failed. Inspect worker logs.")
        complete = collect_metrics(output, args.split_manifest, args.eval_file)
        print(f"Report: {output / 'combined_report.md'}")
        return 0 if complete else 2
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
