# Architecture

## Application flow

The browser workspace and command-line interface share the COVTRIS pipeline. Query analysis selects a route using the question and available conversation or document context. Routes include local workspace guidance, document answers, corpus retrieval, live sources and labeled general responses.

## Retrieval and decisions

The retriever combines lexical and dense rankings using reciprocal rank fusion. Supporting and counter-evidence queries provide passages for coverage checks. The verifier can answer, correct a supported false premise or abstain. Source labels and citations help readers inspect the basis of a response. Retrieval and model errors can still affect the result.

## Workspace and storage

The workspace stores conversation history, uploaded documents and goals locally. The selected folder determines where future data is written. Workspace settings take effect after restarting the server. The application uses SQLite and an embedded vector store for local records and document retrieval.

## Evaluation

The benchmark runner records decisions, answers, evidence identifiers and timing. Two workers can evaluate different configurations on the same selected cases. Combined reports include metrics, confusion matrices, paired comparisons, plots and run metadata. See [research methods](research-methods.md) for the interpretation of these measures.
