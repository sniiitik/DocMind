# DocMind FinanceBench results

Updated (UTC): 2026-11-29T12:06:22.840253+00:00
Local date (Asia/Kolkata): 2026-11-29

Run status: completed_with_missing_measurements
Dataset: PatronusAI/financebench, revision `e04404e3a97f69f79c14d42f24981a1c9c3bcd18`, JSONL SHA256 `7a1c81789e0fd2f1c37057a7ec0097756d726b05e7228e68e57db8e18c54fd0b`.
Public dataset population read from the pinned JSONL: 150 records (train split).
Official PDF mirror revision: `cc39aeb4afdf33909ee1412188bf89035950c2eb`. Sample: 50 questions; Python random seed 42, sorted question IDs then random.sample.
Generation model: `openai/gpt-oss-120b` via Groq, temperature 0.2, seed 42, reasoning_effort=low, max_completion_tokens=4096.
Judge for both configurations: `openai/gpt-oss-120b` via Groq, temperature 0, seed 42, reasoning_effort=low, JSON output.
RAGAS: 0.4.4. Local embeddings for retrieval AND answer relevancy: sentence-transformers/all-MiniLM-L6-v2, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; device selected by the normal backend (mps:0).

Successfully ingested PDFs: 38. Stored text chunks: 20517; table chunks: 5306.

## Comparison

All means below use only actual successful measurements; n is the denominator. Missing scores are never replaced with zero.

| Configuration | Answered | Faithfulness | Answer relevancy | Context precision | Exact accuracy | Exact-or-near accuracy | Mean latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| vector | 50/50 | 0.7367 (n=50) | 0.2967 (n=50) | 0.2154 (n=50) | 0.0000 (n=50) | 0.0000 (n=50) | 1.0909 (n=50) |
| hybrid | 49/50 | 0.7402 (n=49) | 0.3506 (n=49) | 0.2588 (n=49) | 0.0000 (n=49) | 0.0000 (n=49) | 3.1648 (n=49) |

### Paired comparison

Each column below compares exactly the same question IDs in both configurations. If coverage differs, use this table for the configuration comparison; the table above retains all successful measurements.

| Configuration | Faithfulness | Answer relevancy | Context precision | Exact accuracy | Exact-or-near accuracy | Mean latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| vector | 0.7518 (n=49) | 0.2851 (n=49) | 0.1994 (n=49) | 0.0000 (n=49) | 0.0000 (n=49) | 1.0728 (n=49) |
| hybrid | 0.7402 (n=49) | 0.3506 (n=49) | 0.2588 (n=49) | 0.0000 (n=49) | 0.0000 (n=49) | 3.1648 (n=49) |

### Latency including failed attempts

This table includes actual failed query durations as well as successful queries. Skips with no attempted query are excluded.

| Configuration | All attempted queries: mean seconds | Failed attempts: mean seconds |
|---|---:|---:|
| vector | 1.0909 (n=50) | Not measured (n=0) |
| hybrid | 3.3260 (n=50) | 11.2272 (n=1) |

Paired successful question IDs: 49. See sample.json and items.json for the actual records.

## Configuration and measurement

Both search one shared, isolated corpus containing only the PDFs required by the sampled questions, including evidence document names. No gold page or document filters are supplied at query time. Gold answers/evidence are not supplied to the generator; answers are used only by metrics and matching.
Normal ingest_document is called on complete PDFs: PyMuPDF text + markdown table extraction, normal recursive splitting (1200 characters, 250 overlap), local embeddings and ChromaDB. The production parser catches table-extraction errors internally and falls back to text; those silent page-level errors cannot be counted without changing its behavior.
Vector: Chroma vector search, top 5, no BM25, fusion or reranking. Hybrid: unmodified hybrid_retrieve: 30 vector candidates + 30 BM25 candidates, reciprocal-rank fusion (k=60), rerank top 12, return top 5. DocMind's reranker is its existing weighted semantic/lexical/structure heuristic, not a cross-encoder. Mode detection and generation prompt are identical in both configurations.
Latency is perf_counter wall time around the normal query handler, including retrieval, model generation, API retry waits and traceability embeddings. It excludes ingestion, startup, warmup and judging. Calls are serial, alternating configuration order by question; encoder is warmed first. Failed attempt times are saved separately, excluded from successful means.
RAGAS classes: Faithfulness, ResponseRelevancy (strictness=3), LLMContextPrecisionWithReference. Context precision uses the FinanceBench reference answer. Each metric is scored separately; undefined values and exceptions are recorded as missing.

## Exact / near matching rule

Remove [S<number>] citations; lowercase; remove thousands separators between digits; tokenize words, signed decimals, and currency/percent symbols; normalize whitespace. Exact match requires identical normalized strings. Near match accepts exact OR multiset token F1 >= 0.80 with identical numerical-token multisets and identical yes/no/not/never token multisets. This conservative lexical proxy can reject correct paraphrases, unit conversions and rounded numbers, and is not a semantic correctness judge. No answer extraction or match thresholds are tuned after looking at results.

## Reproducibility and limits

Seeds fixed for Python, NumPy, Torch, deterministic ingest UUIDs and Groq requests. The normal backend selects the embedding device; fixed Torch threads, immutable dataset/PDF/embedding revisions, file hashes, software freeze and backend source hashes are recorded. Groq hosted inference, device kernels and Chroma approximate-neighbor tie ordering may still vary across reruns. Results resume from recorded items; use a new results directory for a fresh run.
The application's original llama-3.3-70b-versatile model returned model_not_found during preflight. The recorded replacement is used for both generation and judging in this benchmark only; the application source is unchanged. Using the same model as generator and judge may introduce self-preference bias.

## Failures and skipped measurements

A failed generation has no answer accuracy or RAGAS score assigned. Its actual attempt duration is retained in the latency table above; missing quality scores are not imputed.

- financebench_id_01009/hybrid: failed: ValueError: Incomplete completion: length

Recorded items: 100 / 100. Any missing rows or metrics are not measured; see run status above.

Raw evidence: sample.json, pdf_manifest.json, ingestion.json, items.json, api_calls.jsonl, run.log, metadata.json, environment.txt. API logs contain prompts, contexts and responses, never API credentials.

Sources: [FinanceBench dataset](https://huggingface.co/datasets/PatronusAI/financebench), [official PDFs](https://github.com/patronus-ai/financebench/tree/main/pdfs), [RAGAS](https://docs.ragas.io/en/stable/).

<!-- ACCURACY_REVIEW -->

## Follow-up accuracy audit

Audit recorded (UTC): 2026-11-29T12:12:51.968416+00:00

**The zero scores are whole-response lexical-match results, not evidence that every answer is wrong. The matcher is too strict for this answer format, and the system also has substantial genuine failures.**

The assistant inspected all saved questions, references and completed answers, plus selected retrieved contexts. The original answers, matching rule, RAGAS scores and latency measurements are preserved. This is an unblinded qualitative review, not an independent expert or additional LLM-judge evaluation.

### Deterministic matcher diagnosis

| Check on completed answers | Vector | Hybrid |
|---|---:|---:|
| Completed answers | 50 | 49 |
| Fail whole-response F1 >= 0.80 | 50 | 49 |
| Fail identical numeric-token multiset | 50 | 48 |
| Fail identical yes/no/not/never multiset | 39 | 36 |
| Contain unhandled Unicode citation format | 17 | 16 |
| Maximum observed whole-response token F1 | 0.5909 | 0.4528 |
| At least one chunk from a gold evidence document | 39 | 38 |

These gate-failure counts overlap. Every completed answer already fails the F1 threshold alone. A short reference such as `55.1%` is compared against an entire worked explanation, so its few shared tokens are overwhelmed by the answer length. The numeric rule additionally treats years, intermediate values, repeated results and citation numbers as required exact matches. Negation words anywhere in an explanation are compared without understanding their scope.

The citation remover handles `[S1]` but misses `【S1】` and `【S1†L13-L15】`; their identifiers and line numbers become ordinary tokens and numbers. Fixing citation stripping alone would not fix the whole-response comparison problem. Gold-document presence is only a coarse retrieval diagnostic, not evidence-page recall or proof that the answer was available in the retrieved chunks.

### Qualitative review of all attempted items

| Review category | Vector | Hybrid |
|---|---:|---:|
| Core requested answer agrees with reference | 7 | 7 |
| Partial, incomplete or ambiguous | 7 | 9 |
| Wrong answer/entity/period/metric | 5 | 4 |
| Abstention / does not answer | 31 | 29 |
| Generation failed | 0 | 1 |

**Core agreement is not a new accuracy score:** not every added statement or citation was independently verified. Partial answers and ambiguous reference/rounding cases are kept separate. No new semantic-accuracy percentage is claimed. Per-item review notes and exact original texts are saved in `accuracy_review.json`.

### Concrete findings

- **Nike, financebench_id_04302, both:** reference `55.1%`; both answers explicitly conclude `55.1%` after a worked calculation. Both were false negatives for the requested numeric answer.
- **PepsiCo guidance, financebench_id_01476, both:** reference one percentage point; both say guidance rose from 8% to 9%, a one-percentage-point increase. Extra correct inputs and citation tokens make the numeric multisets unequal.
- **Foot Locker CEO, financebench_id_00839, both:** both identify prior Ulta Beauty CEO experience and a comparable retail business, agreeing with the reference in different words.
- **Boeing segments, financebench_id_00517, both:** both identify the correct segments above 20%. Their 38.8%, 34.8% and 26.4% are consistent with the reference whole-percent rounding of 39%, 35% and 26%.
- **Best Buy cash, financebench_id_00288, hybrid:** a real period-selection error. Retrieved page 8 contains cash 1,874 million at January 28, 2023 and 1,093 million at July 29, 2023. The answer instead compares 840 million from July 30, 2022 against 1,093 million and incorrectly claims an increase.
- **Best Buy stores, financebench_id_00460, vector:** retrieved page 19 labels the unchanged 160-store total as the International/Canada segment. The answer misrepresents it as all Best Buy stores.
- **AMD cash flow, financebench_id_01279, vector:** the word operations matches the reference, but the answer attaches Johnson & Johnson figures to AMD; simply searching for the reference word would incorrectly reward it.
- **Ulta SG&A, financebench_id_00601, both:** both answer about Amcor. The question does not name Ulta, while its reference assumes a company-specific fiscal-year convention; the shared-corpus setup provides no target-document scope. This is a task-conditioning/ambiguity issue as well as an answer failure.
- **MGM dividends, financebench_id_01254, hybrid:** yes/no conclusion agrees, but its 0.1575-per-share evidence is visibly in the 2020 section of a multi-year statement, not FY2022.

### Recommended next scoring protocol

Preserve the published lexical results. For a separately named corrected evaluation, extract the final answer before matching; handle Unicode citations, financial units, signs and the rounding requested by each question; use a fixed semantic rubric for narrative/list/yes-no questions. Validate the extractor against entity, period, aggregation and metric counterexamples above. Record abstentions and generation failures separately. Set the new rules before reporting a new benchmark score; do not lower the old F1 threshold until the observed examples pass.

Reproduce this frozen-run diagnostic with `eval/.venv/bin/python eval/review_accuracy.py`. The saved annotations are bound to SHA256 hashes of the inspected items and sample; the script refuses to reuse them for changed answers. No API calls are made.
