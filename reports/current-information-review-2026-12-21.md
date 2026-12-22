# Workspace and current-information review

The workspace answer now reports the loaded model, context limit, output ceiling and web preference. The saved web preference is applied when the server starts and when an API request omits the web option. Questions about current officeholders and software versions use live search. Officeholder and version sources must contain a current statement or the current year alongside the role or version. This is a conservative text check with limited ability to establish factual accuracy.

## Checks

- The local suite passed 100 tests. A SQLite resource warning appeared during the run.
- The Kaggle notebook code parsed successfully. Its new inline table and SVG display will run on the next notebook execution. The completed Kaggle validation used revision `be620d9` and predates these changes.
- A live Ollama Qwen3:4b check reported the saved workspace values of 8,192 context tokens, 4,096 output ceiling and web search on. The local base response budget was 768 tokens.
- The current online-games question abstained after 7.56 seconds because the available sources did not establish a current ranking.
- The Canada prime-minister question returned an answer from live web sources after 33.02 seconds. This is one observed answer and does not establish general accuracy. The search results included a news headline and Wikipedia pages. Independent verification of the generated answer was not performed.

The live checks used the local model and web providers. Availability and responses can change. The benchmark report contains the separate Kaggle validation results and their limitations.
