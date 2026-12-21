# COVTRIS-RAG Quality Checkpoint — 2026-12-17

## Resume goal

Continue improving answer quality and source routing, then verify with the real local Qwen model and the user's uploaded documents. Kaggle benchmark setup remains deferred until this RAG/UI work is accepted.

## User feedback captured

- The greeting response was unnatural and the same evidence-only behavior was leaking into ordinary questions.
- The uploaded-file review listed retrieved chunks and exposed internal planning instead of giving a useful per-file synthesis.
- Questions about chat history were routed to documents or web search and could return a wrong turn number.
- The user wants Qwen to author answers from relevant evidence, with clear source choice and quality checks, rather than having retrieved text act as the answer.

## Changes made in this work session

- `src/llm_client.py`: Qwen streaming now respects `DISABLE_THINKING`; it no longer force-enables thinking for every stream. Expanded filters for common instruction/planning narration. The pipeline now retains sanitized answer text instead of storing raw model planning as the answer trace.
- `src/pipeline.py`: Qwen-specific conversational and chat-history routes; direct answer synthesis prompts; specialized uploaded-file review prompt; answer review instructs repair of planning/policy leakage; corrected shorter reviewer answers are accepted when no explicit word count was requested. Source labels identify the generating model. Assistant fallback defaults remain strict in the API; the UI's checked fallback option still opts into labeled, unverified general knowledge.
- `src/conversation_context.py`: detects chat-history questions and formats ordered prior user turns for Qwen. The prompt distinguishes the second user message from the second substantive question.
- `src/pdf_store.py`: recognizes requests to review attached files and distributes broad-summary samples across each uploaded PDF, so a large file cannot crowd out a smaller file. Added precise document-metadata intent matching.
- `src/web_ui.py` and `src/chat_store.py`: fetch up to 100 recent messages for explicit chat-history questions; ordinary questions retain a small context window.
- `web/index.html`: answer status/source text distinguishes Qwen's authorship and evidence source; chat-history and conversational sources are explained in the inspector.
- `tests/test_pipeline.py`: added focused checks for Qwen thinking flags, multi-PDF overview evidence, review repair, chat-history routing, and leaked planning suppression.

## Verification completed

- Python compilation completed successfully with `python -m compileall -q src tests`.
- Seven focused tests passed, including the multi-PDF overview/reviewer-repair path and history routing.
- `ollama list` confirmed `qwen3:4b` and `nomic-embed-text:latest` are installed.
- A live Qwen end-to-end RAG run was started, then stopped when the user requested a checkpoint. Its answer and latency were not captured; rerun it tomorrow.

## Next steps

1. Rerun the live Qwen RAG query: “Why combine BM25 and dense retrieval in a RAG system? What does each retrieve well, and what does Reciprocal Rank Fusion add?” Inspect the answer for completeness, citations, source attribution, planning leakage, and latency.
2. In the app, test “what do you think about these files which i have attached” with the same two PDFs. Confirm that Qwen summarizes each filename separately and gives a bounded overall assessment from retrieved excerpts.
3. Test chat history with a greeting, a file-review question, and a later factual question. Verify turn numbering and confirm no PDF/web retrieval happens for history questions.
4. Fix issues revealed by those real-model runs. Run the wider test/static-check suite only after the answer paths are stable.
5. Resume Kaggle benchmark setup after RAG and UI quality is accepted.

## Workspace note

The project has many pre-existing uncommitted changes from earlier work. No commit was created and no changes were reverted. Preserve the current workspace as-is when resuming.

## Follow-up — 2026-12-19

### Implemented
- Ordinary multipart questions now use a deterministic retrieval decomposition when no explicit premise analysis is needed.
- Ollama answers use a structured answer field. The main RAG path buffers drafts until checking is complete and removes detected planning preambles when a distinct answer section follows.
- Exact ordinal chat-history questions resolve against stored user messages. Greetings are excluded when counting substantive requests, and message counts remain separate.
- Uploaded-document opinion requests now ask for a specific assessment under each filename.
- Added focused checks in tests/test_rag_answer_quality.py.

### Verification
- Four focused unit checks passed. Edited Python files compiled.
- Live qwen3:4b hybrid retrieval example answered all three parts in 52.52 seconds. An earlier run took 172.46 seconds. These individual timings are not a controlled benchmark.
- A general autumn-leaves question used labeled model-memory fallback in 17.27 seconds with that option enabled.
- Synthetic two-document review returned both filenames and their main points. The assessment was mostly a comparison, so the prompt was strengthened afterward. The strengthened prompt has not yet been verified with the original uploaded files.
- Exact history lookup and a greeting were checked with the live pipeline. History lookups returned immediately.

### Remaining verification
- Check the updated document-assessment format with the user's actual uploads.
- Check citation placement and source attribution across a wider set of questions. The live example cited one source in a closing note while the CLI listed all retrieved candidates.
- Run the deferred wider tests and static checks when ready, then proceed to the Kaggle benchmark setup.
- Draft buffering means the main answer appears after checking. Stage updates remain available while it is prepared.

No commits were created or unrelated changes reverted.

A subsequent live synthetic review produced separate assessments for both files in 12.96 seconds. It also misstated the relative length of two trials. The review prompt was then adjusted to avoid unrequested comparisons. That last prompt adjustment still needs a live recheck on the original files.
