"""Build a local source release without personal workspace files."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "README.md", "LICENSE", "pyproject.toml",
    "docs/architecture.md", "docs/research-methods.md", "docs/local-setup.md",
    "research/README.md", "research/manuscript.tex", "research/references.bib",
    "reports/kaggle-test-2026-12-22.md", "reports/kaggle-reliability-2026-12-22.md",
    "reports/kaggle-validation-progress-2026-12-21.md", "reports/kaggle-validation-2026-12-22.md",
    "reports/answer-reliability-2026-12-22.md", "tests/test_combined_reporting.py",
    "reports/artifacts/validation-2026-12-22/combined_confusion_matrices.csv",
    "reports/artifacts/validation-2026-12-22/combined_metrics.csv",
    "reports/artifacts/validation-2026-12-22/combined_paired_comparisons.csv",
    "reports/artifacts/validation-2026-12-22/combined_results.tex",
    "reports/artifacts/validation-2026-12-22/combined_retrieval_metrics.csv",
    "reports/artifacts/validation-2026-12-22/plots/ablation_accuracy.svg",
    "reports/artifacts/validation-2026-12-22/plots/confusion_p1_covtris_rag.svg",
    "reports/artifacts/validation-2026-12-22/plots/policy_accuracy.svg",
    "reports/artifacts/validation-2026-12-22/selection.json",
    "reports/artifacts/validation-2026-12-22/validation-2026-12-22.zip",
    "requirements.txt", "setup.ps1", "setup.sh", "start-covtris.cmd",
    "run.py", "web/index.html", "data/multidomain_corpus.json", "data/sample_gdpr.json",
    "data/corpus_v2.json", "data/eval_v2.json", "data/eval_benchmark.json", "data/eval_multidomain.json",
    "tests/test_document_summary_flow.py", "tests/test_workspace_features.py", "tests/test_workspace_http.py",
    "tests/test_current_information.py", "tests/test_live_charts.py", "tests/test_source_workspace.py", "tests/test_general_answers.py", "tests/test_rag_answer_quality.py",
    "notebooks/kaggle/README.md", "notebooks/kaggle/covtris_quality_smoke.ipynb",
    "notebooks/kaggle/covtris_rag_benchmark.ipynb", "notebooks/kaggle/covtris_dual_gpu_validation.ipynb", "notebooks/kaggle/covtris_dual_gpu_evaluation.ipynb",
    "notebooks/kaggle/covtris_answer_reliability.ipynb",
)


def release_files(root: Path):
    seen = set()
    for name in FILES:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(name)
        seen.add(path)
        yield path
    for folder in ("src", "eval", "benchmarks", "tests"):
        for path in sorted((root / folder).rglob("*.py")):
            if "__pycache__" not in path.parts and path not in seen:
                seen.add(path)
                yield path
    for folder in ("validation-2026-12-22", "test-2026-12-22", "reliability-2026-12-22"):
        for path in sorted((root / "reports" / "artifacts" / folder).rglob("*")):
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path


def build_release(output: Path, root: Path = ROOT) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path in release_files(root):
            archive.write(path, "COVTRIS-RAG/" + path.relative_to(root).as_posix())
    return output


def main():
    parser = argparse.ArgumentParser(description="Create a COVTRIS source release ZIP.")
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "COVTRIS-RAG-local.zip")
    args = parser.parse_args()
    print(build_release(args.output))


if __name__ == "__main__":
    main()
