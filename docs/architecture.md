# Architecture

## Application

The local web workspace and CLI use a shared pipeline. Query analysis determines whether to use conversation context, uploaded documents, the local corpus, model knowledge or live web results. Grounded answers use retrieved evidence and a coverage-first decision policy. The interface exposes sources and labels unverified general responses.

## Retrieval and verification

The retriever combines lexical and dense rankings with reciprocal rank fusion. Supporting and counter-evidence queries supply the verifier with complementary passages. The verifier can answer, correct a false premise or abstain when evidence is insufficient. These decisions depend on model and retrieval quality.

## Storage and evaluation

Local storage holds conversations, document metadata and vector indexes. The application supports embedded Qdrant and SQLite-backed workflows. The benchmark runner uses versioned data and records per-query results and configuration metadata. The two-GPU runner combines worker records into cross-system reports.
