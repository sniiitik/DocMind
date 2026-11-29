# DocMind FinanceBench: retrieval improvement rerun

Updated UTC: 2026-11-29T12:43:15.712004+00:00. Date (Asia/Kolkata): 2026-11-29.
Status: finished_with_missing_measurements. Sample: 50 questions, seed 42; unchanged saved sample SHA256 `356c374d9e2d730cff840e91856e8b65a9463f23703233512bcd80e36f90ae05`.
Dataset: PatronusAI/financebench revision `e04404e3a97f69f79c14d42f24981a1c9c3bcd18`; official PDFs revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`. Reuses the original table-aware-ingested corpus: 38 PDFs, 25823 chunks.
Generator for all configurations: `openai/gpt-oss-120b` via Groq, temperature 0.2, seed 42, low reasoning effort. Independent correctness AND RAGAS judge: `qwen/qwen3.8-27b` via Groq, temperature 0, seed 42.
RAGAS version: 0.4.4; embeddings all-MiniLM-L6-v2 revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Cross-encoder: `cross-encoder/ms-marco-MiniLM-L6-v2` revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, CPU, max length 512.

## Correctness and coverage

Counts below come from actual reference-comparing judge responses. Missing judgments and generation failures have separate columns; they are not silently assigned wrong or abstained.

| Configuration | Correct | Partially correct | Abstained | Wrong | Judge unavailable | Generation failed | Completed / attempted |
|---|---:|---:|---:|---:|---:|---:|---:|
| vector | 9 | 4 | 28 | 9 | 0 | 0 | 50 / 50 |
| legacy_hybrid | 7 | 5 | 30 | 8 | 0 | 0 | 50 / 50 |
| routed_hybrid | 15 | 5 | 20 | 10 | 0 | 0 | 50 / 50 |

## RAGAS and latency

Each mean shows its actual denominator. Query latency includes routing, retrieval, reranking, generation, truncation retries and traceability; excludes ingestion, model loading/warmup and judging. Failed-attempt latency is included in the all-attempt mean.

| Configuration | Faithfulness | Answer relevancy | Context precision | Successful query seconds | All-attempt seconds |
|---|---:|---:|---:|---:|---:|
| vector | 0.7318 (n=50) | 0.3278 (n=50) | 0.1971 (n=50) | 2.8389 (n=50) | 2.8389 (n=50) |
| legacy_hybrid | 0.7788 (n=50) | 0.3111 (n=50) | 0.2293 (n=50) | 4.3874 (n=50) | 4.3874 (n=50) |
| routed_hybrid | 0.8150 (n=49) | 0.4740 (n=50) | 0.2971 (n=50) | 4.3808 (n=50) | 4.3808 (n=50) |

### Paired RAGAS comparison

For each metric, the same question IDs with valid scores in all three configurations are used. No missing score is replaced with zero.

| Configuration | Faithfulness | Answer relevancy | Context precision |
|---|---:|---:|---:|
| vector | 0.7318 (n=49) | 0.3278 (n=50) | 0.1971 (n=50) |
| legacy_hybrid | 0.7924 (n=49) | 0.3111 (n=50) | 0.2293 (n=50) |
| routed_hybrid | 0.8150 (n=49) | 0.4740 (n=50) | 0.2971 (n=50) |

## Fixed protocol and configuration

- Vector only: original unscoped vector top 5. Previous hybrid: unchanged original 30-vector + 30-BM25, RRF k=60, heuristic reranking of 12, final top 5. The archived source is `eval/baselines/retriever_v1.py`; algorithm equivalence was checked before running.
- New hybrid: route from question company aliases, fiscal years, quarter and explicit filing type over indexed filing metadata; retrieve up to 80 vector + 80 BM25 candidates in that scope; RRF k=60, cross-encode up to 80 fused candidates; final top 5. All routing decisions and selected files are saved per item.
- Routing sees only the question and catalog metadata derived from indexed filenames/metadata. It never receives the dataset target document, reference, evidence page/text, or reviewer annotations. Company-less questions receive no invented company. If a period/type has no exact catalog match, the company scope is retained and fallback is logged. Multi-period queries retain matching filings. Catalog is saved in document_catalog.json.
- All three are newly generated runs, not reused earlier answers. They share the updated concise-answer prompt and output handling: initial 8192 completion tokens, retry at 16384 on truncation, never silently score partial output. Final answers are requested under 250 words. These common generation changes mean the old report is historical rather than a direct before/after control.
- Question order is the frozen sample; configuration order rotates by question. Generation is serial. Independent judging uses two workers, with locked local embedding inference and checkpoint writes. Seeds fixed for Python, NumPy, Torch, hashing and hosted requests; immutable dataset/PDF/model revisions and package/source hashes are recorded. Hosted inference and approximate-neighbor ordering can still vary.
- Correctness rubric compares the question, answer and FinanceBench reference, accepting paraphrases, equivalent financial units and valid requested rounding. It checks entity, period, sign, aggregation, metric definition and material contradictions. Correct / partially correct / abstained / wrong are mutually exclusive; abstention is not equivalent to a factual no/none answer. Raw rationale and excerpt are saved. The judge does not see configuration names in prompts. This is automated model judgment, not expert ground truth.
- RAGAS: Faithfulness; ResponseRelevancy with strictness 3 and local MiniLM embeddings; LLMContextPrecisionWithReference using FinanceBench reference answers. All use the same independent Qwen judge. Undefined values/errors remain missing.
- The existing ingestion parser silently falls back to page text if table extraction errors; that internal fallback count is unavailable. The original full PDFs/chunks are reused without changing chunking, embeddings, or index IDs. No additional benchmark PDFs are ingested.

## Routing diagnostics (post-run, not inputs to routing)

| Configuration | At least one gold-evidence document retrieved | No company detected | Truncation retries |
|---|---:|---:|---:|
| vector | 39 / 50 | Not applicable | 0 |
| legacy_hybrid | 39 / 50 | Not applicable | 0 |
| routed_hybrid | 49 / 50 | 2 | 0 |

Gold-document hit is a coarse retrospective diagnostic, not evidence-passage recall. It uses benchmark evidence metadata only after generation.

## Failures and skipped measurements

- financebench_id_00601/routed_hybrid faithfulness: BadRequestError: Error code: 400 - {'error': {'message': "Failed to generate JSON. Please adjust your prompt. See 'failed_generation' for more details.", 'type': 'invalid_request_error', 'code': 'json_validate_failed', 'failed_generation': '{\n  "sta... (full error in items.json and api_calls.jsonl)

Recorded question/configuration items: 150 / 150. Completed correctness plus all RAGAS metrics: 149. Unfinished or failed measurements are not filled with fabricated values.

## Artifacts and historical results

Current raw outputs are in `eval/results/routing_cross_encoder/`: items.json, api_calls.jsonl, run.log, metadata.json, document_catalog.json, sample.json, environment.txt and the exact correctness rubric. Earlier results are preserved at `eval/results/previous_run/RESULTS.md`; original outputs and the accuracy audit are unchanged.

Run/resume: `bash eval/run.sh`. See eval/README.md. Results are checkpointed; a fresh run requires archiving the routing_cross_encoder directory.

Sources: [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench), [cross-encoder model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [RAGAS](https://docs.ragas.io/en/stable/).
