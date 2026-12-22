# Answer reliability analysis

## Findings

The workspace settings handler previously reported saved values as active and omitted the actual storage folder. It now reads the running configuration, shows the active folder, and flags settings saved for the next restart. Follow-up questions about settings use the preceding user turn when it identifies the workspace.

Live search returned no current ranking evidence for the online-games example. A dated Steam chart adapter now handles broad Steam-compatible game ranking questions when web access is enabled. It reports the chart date, distinguishes rising rank from popularity, links the entries, and limits its claims to Steam. The normal web search remains available if the chart cannot be loaded.

A local Qwen run also gave an outdated answer to a current-officeholder question. For simple officeholder questions, the application now looks for an explicitly named officeholder in a recent dated source. It abstains when it cannot find a matching recent source. Other live questions still use the general evidence and generation path. Web citations with known IDs are converted to clickable links.

## Verification

The targeted automated checks cover workspace settings and follow-ups, current-source selection, stale or conflicting source handling, chart parsing and scope, web citations, general answers, answer quality, and benchmark reporting. The seven targeted test files passed locally.

Live requests returned a dated Steam chart and a dated source for the Canada officeholder example. One earlier attempt abstained when search did not return a matching source. These checks confirm the exercised paths and do not establish accuracy for all current questions.

## Research scope

The [completed Kaggle validation](kaggle-validation-2026-12-22.md) evaluated 30 cases across ten configurations. The separate 48-case test was started using an earlier pinned revision. These runs do not measure the new live-source or workspace routes. The original dataset is author-curated and has related cases across the validation/test split.

The chart endpoint and news feeds can change or be unavailable. Officeholder extraction requires a recent title that explicitly names the role, entity and person. Some valid sources will therefore lead to abstention. Independent annotations, broader live-question coverage and repeated runs are needed before claiming general answer accuracy.
