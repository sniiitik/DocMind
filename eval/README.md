# FinanceBench retrieval improvement evaluation

From the repository root, run or resume:

```bash
bash eval/run.sh
```

Prerequisites: Python 3.12 and backend dependencies in `backend/venv`, a working `GROQ_API_KEY` in `backend/.env` or the environment, and internet access. No frontend or API server is required. The wrapper installs pinned evaluation dependencies into a separate `eval/.venv`; it does not change the backend environment. Real generation and judge API calls are subject to the account's billing and quotas.

## Current protocol

`benchmark.py` runs three configurations on the same frozen 50 questions, seed 42, as the earlier evaluation. Sample selection is `random.Random(42).sample(sorted(public_rows, key=financebench_id), 50)` over the public FinanceBench JSONL. Its SHA256 is checked before running. No questions are substituted after failures.

- Dataset: `PatronusAI/financebench`, revision `e04404e3a97f69f79c14d42f24981a1c9c3bcd18`.
- Official PDF mirror revision: `cc39aeb4afdf33909ee1412188bf89035950c2eb`.
- Corpus: only the union of PDFs required by that sample. The existing table-aware-ingested index is reused. If absent, required PDFs are downloaded and normal ingestion rebuilds it. Complete PDF page text and markdown tables use 1200-character chunks with 250-character overlap. The parser's silent table-to-text fallback count is unavailable.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- Vector baseline: unscoped vector top 5.
- Previous hybrid: unchanged vector 30 + BM25 30, reciprocal-rank fusion k=60, original heuristic reranker on 12 candidates, final top 5. Archived source is `baselines/retriever_v1.py`; retrieval and heuristic functions were checked for AST equivalence before running.
- New hybrid: question-only company, fiscal-year, quarter and explicit filing-type routing; vector 80 + BM25 80 within selected filings; RRF k=60; cross-encoder reranking of up to 80 fused candidates; final top 5.
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, CPU, maximum sequence length 512. The model is warmed before timed queries.

The router receives only question text and indexed document metadata, including filing names. It never receives FinanceBench's target-document field, gold pages, evidence strings, reference answers or manual review annotations. Alias handling covers company names and common tickers. Anonymous questions receive no invented company. When an exact requested period/type is unavailable, company scope is retained and fallback is logged. Every route decision is saved. Gold-document retrieval hits are calculated only retrospectively.

## Generation and independent judging

All three configurations are newly generated; none reuses old answers. They share the same updated concise-answer prompt and generator `openai/gpt-oss-120b`, temperature 0.2, seed 42, low reasoning effort. Initial completion budget is 8192, followed by a 16384-token retry if truncated. Incomplete responses are never silently treated as completed answers. The prompt requests a direct answer and fewer than 250 words. These generation changes are common controls, so the historical report is not the current before/after comparison.

The independent judge for correctness and RAGAS is `qwen/qwen3.8-27b`, temperature 0, seed 42, a different model family from the generator. Correctness compares each saved answer to the question and FinanceBench reference, with mutually exclusive labels:

- `correct`: requested core facts agree; accepts paraphrases, equivalent units and valid requested rounding.
- `partially_correct`: meaningful agreement but required omissions or material supporting errors.
- `abstained`: fails to answer due to claimed missing evidence; this is not equivalent to a factual no/none answer.
- `wrong`: wrong core conclusion, company, period, sign, aggregation, metric or materially wrong amount.

The judge checks whether the reference word/number is the actual answer, rather than merely occurring in the explanation. Its exact rubric, rationale, excerpt, ambiguity note, prompts and raw completions are saved. This is automated model grading, not expert ground truth. There are no manual overrides.

RAGAS 0.4.4 uses `Faithfulness`, `ResponseRelevancy` (strictness 3, local MiniLM embeddings) and `LLMContextPrecisionWithReference`. All use the independent Qwen judge. Missing metrics, invalid responses, undefined scores and generation failures stay explicit.

## Timing and reproducibility

Generation is serial; configuration order rotates by question. Latency is actual wall time around the query handler, including routing, retrieval, reranking, generation, truncation retries and traceability. Model loading, warmup, ingestion and judging are excluded. All-attempt and successful-query means are reported separately.

Judging uses two independent item workers with locked writes and local embedding inference. Python, NumPy, Torch, hashing and hosted API seeds are fixed where supported. Dataset/model revisions, source hashes, environment freeze and raw API usage are saved. Hosted inference, hardware kernels and approximate-neighbor ties can still vary.

## Outputs

- `results/RESULTS.md`: current counts/means with denominators, configurations, dates and all failures.
- `results/routing_cross_encoder/`: current `items.json`, `api_calls.jsonl`, `run.log`, `metadata.json`, `sample.json`, `document_catalog.json`, `correctness_rubric.json`, `environment.txt`, and a report copy.
- `results/previous_run/RESULTS.md`: preserved earlier two-configuration results and lexical-accuracy audit. Earlier original `results/items.json` and API logs remain unchanged.
- `data/` and `results/runtime/chroma_db`: cached PDFs and isolated benchmark index, ignored by Git.

The command resumes checkpoints, preserving already attempted items and scores. It does not selectively rerun failures to improve a published comparison. For a fresh run, archive `results/routing_cross_encoder/` first. Do not modify backend code or corpus during a run; source consistency is checked on resume.

Optional stages:

```bash
bash eval/run.sh --phase generate
bash eval/run.sh --phase score
bash eval/run.sh --phase report
```

Protocol tests:

```bash
eval/.venv/bin/python -m unittest discover -s eval -p 'test_*.py'
```

After completion, audit the current measurements, recompute every route without gold inputs, verify source scoping and check API model/settings provenance:

```bash
eval/.venv/bin/python eval/validate_benchmark.py
```

The audit writes `results/routing_cross_encoder/validation.json` and also checks that the original benchmark answers were preserved.

`run.py`, `validate_results.py`, and `review_accuracy.py` retain the earlier protocol and frozen-run audit for historical inspection. The current entry point is `benchmark.py`; old review annotations cannot grade fresh outputs.

Sources: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench), [MS MARCO cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [RAGAS](https://docs.ragas.io/en/stable/).
