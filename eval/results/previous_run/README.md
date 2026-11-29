# FinanceBench evaluation

From the repository root, run this single command:

```bash
bash eval/run.sh
```

Prerequisites: the project's backend dependencies installed in `backend/venv`, Python 3.12, internet access, and a working `GROQ_API_KEY` in `backend/.env` or the environment. No frontend or running API server is needed. The script bootstraps a separate `eval/.venv` that reuses backend dependencies read-only, installs pinned RAGAS dependencies there, then downloads, ingests, queries, judges and writes the report. It does not modify the application, its `.env`, its virtualenv, or its document index.

This runs real Groq requests, subject to your account's billing and quotas. The default generation and judge model is `openai/gpt-oss-120b`: DocMind's original `llama-3.3-70b-versatile` returned `model_not_found` for the configured account. Both configurations always use the same generator and the same judge; there is no fallback to a different model after failures. Use `--model MODEL_ID` for a new run with a different available Groq model. Existing results refuse a model change.

## Protocol

- Dataset: `PatronusAI/financebench`, immutable Hugging Face revision `e04404e3a97f69f79c14d42f24981a1c9c3bcd18`, `financebench_merged.jsonl`.
- Sort the complete public split by `financebench_id`, then `random.Random(42).sample(rows, 50)`. Save complete selected records to `results/sample.json` before queries. No replacement questions if a PDF or API request fails.
- Download only the union of sampled `doc_name` values and evidence `doc_name` values from the dataset author's official PDF mirror, revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`. Save each PDF URL and SHA256. This intentionally includes the full PDFs, not just gold evidence pages.
- Call `backend/ingest.py::ingest_document` directly with real PDF UploadFiles. This invokes the normal PyMuPDF table-aware parser, chunker, embedder and Chroma insertion. All benchmark data lives in an isolated `results/runtime/chroma_db`.
- Both configurations search the same shared corpus without gold document/page filters. Vector-only replaces just the retrieval entry point with DocMind's `vector_search(top_k=5)`. Hybrid uses the existing `hybrid_retrieve` unmodified (BM25, vector, reciprocal-rank fusion, existing heuristic reranker). The application currently has a weighted embedding/lexical/structure reranker, not a cross-encoder.
- Both call the normal `query` handler for mode detection, prompt construction, generation and traceability. The benchmark-only client adapter sets the recorded available model, seed 42, reasoning effort low and a completion cap of 4096. The application's generation temperature remains 0.2. Question order is fixed and configurations alternate order by question. Generation is serial.
- The judge is RAGAS 0.4.4's `Faithfulness`, `ResponseRelevancy` (strictness 3) and `LLMContextPrecisionWithReference`. The last metric uses the reference answer. A native Groq adapter feeds RAGAS its own real structured judge responses; no custom metric approximates these scores. Judge temperature is 0 for both configurations. Relevancy embeddings use the same local MiniLM model as retrieval; Groq embeddings are not required. The embedding revision is pinned to `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, the revision observed in the actual ingestion log. Embedding device selection remains the backend default (MPS on the evaluation Mac).
- Latency is actual wall time around the query handler: retrieval, generation, traceability and any API retries. Ingestion, model startup, warmup and judging are excluded. Failed request durations are logged separately. Metrics and successful latency means each show their actual denominators.

## Answer matching

This is a conservative lexical accuracy proxy, not semantic grading. Remove source citation tokens `[S1]` etc., lowercase, strip commas between digits, tokenize words/signed decimals/currency and percent symbols, normalize spaces. Exact match means equality after normalization. Exact-or-near match means exact OR multiset token F1 at least 0.80 **and** equal numeric-token multisets **and** equal yes/no/not/never token multisets. This rejects contradictory numbers and negation, but can undercount valid paraphrases, conversions and rounding. Per-item raw F1, exact and near flags are retained. The rule is fixed before examining benchmark answers.

## Outputs and resuming

`results/RESULTS.md` is generated exclusively from actual saved measurements. `items.json` contains all per-item answers, retrieved text/metadata/scores, latency, match flags, RAGAS values and errors. `api_calls.jsonl` includes actual judge prompts and responses, completion usage, retry errors and rate-limit headers (no credentials). `run.log`, `sample.json`, `pdf_manifest.json`, `ingestion.json`, `metadata.json`, and `environment.txt` provide provenance. Large PDFs, environments and the local Chroma index are ignored by Git; raw measurement files are retained.

The default command resumes the same run: completed ingestions/items/metrics are reused, failed measurements stay explicitly failed, and sample questions are never silently replaced. Generation is finished before judging so judge quotas cannot prevent answer collection. Daily quota exhaustion stops additional requests in that process and leaves missing measurements explicit. To rerun failed measurements, archive the existing result directory and perform a fresh run; do not merge selectively rerun successes into the published comparison.

For a completely fresh run, rename/archive `eval/results/` before running the command again. Keep `eval/data/` to reuse the pinned PDF downloads. API nondeterminism and approximate-neighbor tie ordering can still change outputs despite fixed local/API seeds. Normal ingestion silently falls back to text when table extraction fails on a page; the benchmark reports stored table chunk counts but cannot count those internal fallback events.

Optional stage commands for troubleshooting:

```bash
bash eval/run.sh --phase prepare
bash eval/run.sh --phase ingest
bash eval/run.sh --phase generate
bash eval/run.sh --phase score
bash eval/run.sh --phase report
```

Run the small deterministic protocol checks with `eval/.venv/bin/python -m unittest discover -s eval -p 'test_*.py'`.

After a completed run, audit sample coverage, PDF hashes, saved answers, API settings and metric accounting without making API requests:

```bash
eval/.venv/bin/python eval/validate_results.py
```

Sources: [dataset](https://huggingface.co/datasets/PatronusAI/financebench), [PDF mirror](https://github.com/patronus-ai/financebench/tree/main/pdfs), [RAGAS documentation](https://docs.ragas.io/en/stable/).

## Follow-up accuracy diagnosis

`results/accuracy_review.json` contains an assistant review of every saved answer against its reference, plus deterministic matching-gate diagnostics. It preserves the original benchmark scores. Core-answer agreement labels are qualitative review, not an independent semantic accuracy score; additional claims are not exhaustively validated.

Regenerate the diagnostic and append it to `results/RESULTS.md` without API calls:

```bash
eval/.venv/bin/python eval/review_accuracy.py
```

The annotations apply only to the inspected run and are protected by item/sample SHA256 checks. They cannot grade a fresh run automatically. The normal benchmark report generator replaces `RESULTS.md`; rerun the diagnostic afterward to append this audit for the unchanged frozen outputs.
