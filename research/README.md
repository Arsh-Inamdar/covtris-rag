# IEEE research manuscript

The [manuscript PDF](manuscript.pdf) is the working IEEE conference draft. `manuscript.tex` is its editable source. It reports the recorded 30-case validation and 48-case stratified test, with later reliability checks described separately. `references.bib` contains the bibliography and `figures/` contains the vector figures used in the paper.

## Build the paper

Install a LaTeX distribution with IEEEtran and BibTeX. From this directory run

```text
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

The output is `manuscript.pdf`. With Tectonic installed, `tectonic manuscript.tex` also builds the PDF. Review the log for unresolved references and check the venue's formatting rules before submission.

## Regenerate figures

With Python and ReportLab installed, run

```text
python make_figures.py
```

The script reads the recorded [validation metrics](../reports/artifacts/validation-2026-12-22/combined_metrics.csv), [test metrics](../reports/artifacts/test-2026-12-22/combined_metrics.csv) and [test confusion matrix](../reports/artifacts/test-2026-12-22/combined_confusion_matrices.csv). The architecture figure describes the corpus workflow.

## Evidence and scope

- [Validation report](../reports/kaggle-validation-2026-12-22.md) covers 30 cases across ten configurations.
- [Stratified test report](../reports/kaggle-test-2026-12-22.md) covers 48 selected cases across ten configurations.
- [Reliability report](../reports/kaggle-reliability-2026-12-22.md) covers four synthetic model cases and three direct or live checks on a later revision.
- [Results gallery](../docs/results-gallery.md) pairs charts with their data. [Research methods](../docs/research-methods.md) explains the sampling and limitations.
- [Group-separated evaluation and human review](../docs/grouped-evaluation.md) describes the prospective diagnostic and independent annotation protocol.

The questions and labels were authored for the project, and related groups cross the original split. Decision agreement cannot establish claim-level factual accuracy. Independent annotations and a group-separated evaluation remain necessary for stronger conclusions. Review the author details, citations and venue requirements before submission.
