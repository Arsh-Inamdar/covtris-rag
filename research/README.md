# Research manuscript

The manuscript is a working draft. Use the [results gallery](../docs/results-gallery.md) to inspect the recorded charts and [research methods](../docs/research-methods.md) to understand the evaluation scope before revising claims.

`manuscript.tex` uses the IEEEtran conference class and `references.bib` holds the bibliography. The manuscript is a working draft with historical prototype results. Its claims and references need reconciliation with the newer Kaggle runs before submission.

## Build

Install a LaTeX distribution that includes IEEEtran, BibTeX and the packages imported in the manuscript. From this directory run

```text
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

The resulting PDF is `manuscript.pdf`. Review the log for unresolved references and confirm the target venue's page and formatting rules.

## Evidence for revision

- [Validation results](../reports/kaggle-validation-2026-12-22.md) cover 30 cases.
- [Stratified test results](../reports/kaggle-test-2026-12-22.md) cover 48 selected cases.
- [Answer reliability checks](../reports/kaggle-reliability-2026-12-22.md) cover the updated answer routes and a four-case model smoke test.
- [Research methods](../docs/research-methods.md) explain the dataset and limitations.

Keep historical results labeled by revision and configuration. The current dataset is author-curated and related cases cross splits. Obtain independent annotations and verify citations and author details before submission.
