# Kaggle answer reliability checks — 22 December 2026

The [Kaggle evaluation version 2](https://www.kaggle.com/code/arshinamdar/covtris-rag-answer-reliability-evaluation?scriptVersionId=386469859) completed successfully in 191.9 seconds. It tested project revision 682998e07e7c04f848e9c0525729e1b2097bba67.

## Results

| Check | Outcome |
| --- | --- |
| Current information, live charts, general answers and answer quality regression groups | All four passed |
| Workspace settings | Answered from the supplied active workspace settings |
| Current Canadian prime minister | Answered using a dated web source |
| Trending online games | Answered using the dated Steam chart, with scope stated |
| Qwen model smoke test | 4 cases, 0 errors, 4/4 reference decision agreement |
| Model smoke latency | Median 11.75 seconds, 95th percentile 16.22 seconds |

The model smoke test reported mean retrieval recall, lexical term coverage and citation recall of 1.0 on four synthetic cases. These values are diagnostic and do not establish factual accuracy. Live answers use direct sourced paths where applicable, so the three live checks do not measure Qwen generation quality. External sources can change or become unavailable.

## Files and limitations

- [Run summary](artifacts/reliability-2026-12-22/run_summary.json), [live checks](artifacts/reliability-2026-12-22/live_checks.csv), [diagnostic chart](artifacts/reliability-2026-12-22/diagnostics.png), [model summary](artifacts/reliability-2026-12-22/model/summary.json), [full archive](artifacts/reliability-2026-12-22/reliability-2026-12-22.zip)
- The ZIP is 20,206 bytes and expands to 28,428 bytes. It holds four model records, three live checks and logs. Its small size reflects the intentionally small smoke test.
- Kaggle logged package dependency conflict warnings during installation. The notebook completed, and the reported checks passed in that environment.
- A larger, independently annotated evaluation of the updated revision is still needed before making general accuracy or publication claims. The [stratified test](kaggle-test-2026-12-22.md) used an earlier revision.
