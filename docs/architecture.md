# Architecture

The browser workspace and command-line interface share the COVTRIS pipeline. A request can use active workspace settings, an uploaded document, the local corpus, live sources when enabled, or a labeled general response.

## Request flow

```mermaid
flowchart TD
    Q[Question and available context] --> R{Select route}
    R --> W[Active workspace settings]
    R --> D[Selected document]
    R --> L[Live sources when enabled]
    R --> G[General response]
    R --> C[Local corpus]
    C --> H[Retrieve candidates]
    H --> V[Verify coverage and premises]
    V --> P{Policy decision}
    P --> A[Answer]
    P --> F[Correct premise]
    P --> N[Abstain]
    W --> O[Return response and source label]
    D --> O
    L --> O
    G --> O
    A --> O
    F --> O
    N --> O
```

The route determines which information is available. A document summary uses the selected document. A question about an active setting uses the running configuration. A current-information request may use dated live sources. A general response is labeled when it has no independent evidence.

## Corpus retrieval and verification

```mermaid
flowchart LR
    Q[Question] --> S[Support queries]
    Q --> C[Counter-evidence queries]
    S --> H[BM25 and dense rankings]
    C --> H
    H --> F[Rank fusion]
    F --> B[Select evidence within context budget]
    B --> V[Check coverage and premises]
    V --> D{Decision}
    D --> A[Answer]
    D --> R[Correct premise]
    D --> N[Abstain]
    A --> T[Response review and source labels]
    R --> T
    N --> T
```

BM25 ranks exact terms and identifiers. Dense retrieval ranks by similarity between embeddings. Reciprocal rank fusion combines the rankings. Support and counter-evidence searches give the verifier candidates from both directions. A retrieved passage can be relevant to the topic while leaving the question unresolved.

The policy chooses among an answer, a correction backed by contradictory evidence, and abstention. The response review includes checks on the generated text. The deterministic claim audit uses lexical and polarity heuristics, so its output needs independent review to establish factual support.

## Workspace data

```mermaid
flowchart LR
    U[Browser workspace] --> P[Application pipeline]
    P --> S[Local workspace folder]
    S --> H[Conversation history and goals]
    S --> D[Documents and local indexes]
    P --> M[Model service]
```

Workspace records are stored locally using SQLite and a vector store. The selected folder applies to future data after the server restarts. Existing records remain in their original folder. See [local setup](local-setup.md) for startup and settings.

## Evaluation flow

```mermaid
flowchart LR
    I[Versioned cases and corpus] --> W1[Worker 1 configurations]
    I --> W2[Worker 2 configurations]
    W1 --> R[Combined reports]
    W2 --> R
    R --> C[CSV metrics and matrices]
    R --> F[Charts and archive]
```

Both workers evaluate the same selected cases with different configurations. The combined outputs include decision agreement, retrieval metrics, timing and paired comparisons. See the [results gallery](results-gallery.md) and [research methods](research-methods.md) for the recorded measurements and limits.
