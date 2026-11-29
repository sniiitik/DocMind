"""FinanceBench evaluation using DocMind's real ingestion and query functions."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "eval"
DATA = HERE / "data"
OUT = HERE / "results"
HF_REV = "e04404e3a97f69f79c14d42f24981a1c9c3bcd18"
PDF_REV = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
EMBED_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = "openai/gpt-oss-120b"
SEED = 42
CONFIGS = ("vector", "hybrid")
METRICS = ("faithfulness", "answer_relevancy", "context_precision")
LOG = logging.getLogger("financebench")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def append_json(path, value):
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def error_text(exc):
    # Never log request headers, environment values or credentials.
    value = f"{type(exc).__name__}: {exc}"
    key = os.getenv("GROQ_API_KEY", "")
    return value.replace(key, "[REDACTED]") if key else value


def download(url, path):
    import requests
    if path.exists():
        return
    last = None
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(20, 180))
            response.raise_for_status()
            content = response.content
            if path.suffix == ".pdf" and not content.startswith(b"%PDF"):
                raise ValueError(f"Not a PDF: {url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(content)
            tmp.replace(path)
            return
        except Exception as exc:
            last = exc
            time.sleep(attempt + 1)
    raise last


def prepare():
    path = DATA / "financebench_merged.jsonl"
    download(f"https://huggingface.co/datasets/PatronusAI/financebench/resolve/{HF_REV}/financebench_merged.jsonl", path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sample = random.Random(SEED).sample(sorted(rows, key=lambda x: x["financebench_id"]), 50)
    write_json(OUT / "sample.json", sample)
    docs = sorted({r["doc_name"] for r in sample} | {
        e.get("doc_name", e.get("evidence_doc_name", r["doc_name"]))
        for r in sample for e in r["evidence"]
    })
    def fetch(name):
        path = DATA / "pdfs" / f"{name}.pdf"
        url = f"https://raw.githubusercontent.com/patronus-ai/financebench/{PDF_REV}/pdfs/{name}.pdf"
        try:
            download(url, path)
            result = {"document": name, "url": url, "sha256": sha(path), "bytes": path.stat().st_size, "status": "downloaded"}
            LOG.info("PDF ready: %s", name)
            return result
        except Exception as exc:
            LOG.error("PDF failed: %s: %s", name, error_text(exc))
            return {"document": name, "url": url, "status": "failed", "error": error_text(exc)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(fetch, docs))
    write_json(OUT / "pdf_manifest.json", manifest)
    return sample, manifest, {"repo": "PatronusAI/financebench", "revision": HF_REV,
        "pdf_revision": PDF_REV, "dataset_sha256": sha(path), "population": len(rows)}


def required_docs(row):
    return {row["doc_name"]} | {e.get("doc_name", e.get("evidence_doc_name", row["doc_name"])) for e in row["evidence"]}


def normalize(text):
    text = re.sub(r"\[S\d+\]", "", text, flags=re.I).casefold()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(re.findall(r"-?\d+(?:\.\d+)?|[^\W\d_]+|[%$€£]", text))


def match_answer(answer, reference):
    """Conservative, deterministic text matching; not semantic correctness."""
    a, b = normalize(answer), normalize(reference)
    at, bt = a.split(), b.split()
    common = sum((Counter(at) & Counter(bt)).values())
    f1 = 2 * common / (len(at) + len(bt)) if at and bt else 0.0
    nums = lambda tokens: Counter(t for t in tokens if re.fullmatch(r"-?\d+(?:\.\d+)?", t))
    polarity = lambda tokens: Counter(t for t in tokens if t in {"yes", "no", "not", "never"})
    exact = bool(b) and a == b
    near = exact or (f1 >= 0.8 and nums(at) == nums(bt) and polarity(at) == polarity(bt))
    return {"exact_match": exact, "near_match": near, "token_f1": f1}


class Gateway:
    """One audited native Groq client for generation and RAGAS judging."""
    def __init__(self, model):
        from groq import Groq
        self.client = Groq(max_retries=0, timeout=120)
        self.model = model
        self.tag = {}
        self.daily_limit = False

    def create(self, **kwargs):
        kwargs.update(model=self.model, seed=SEED)
        # Bound runaway reasoning; the regular prompt and temperature are unchanged.
        kwargs.setdefault("max_completion_tokens", 4096)
        kwargs.setdefault("reasoning_effort", "low")
        for attempt in range(3):
            if self.daily_limit:
                raise RuntimeError("API daily quota exhausted earlier in this run; not retried")
            started = time.perf_counter()
            try:
                raw = self.client.chat.completions.with_raw_response.create(**kwargs)
                response = raw.parse()
                append_json(OUT / "api_calls.jsonl", {"time": now(), **self.tag, "attempt": attempt,
                    "request": kwargs, "response": response.model_dump(),
                    "seconds": time.perf_counter() - started,
                    "rate_limits": {k: v for k, v in raw.headers.items() if k.startswith("x-ratelimit")}})
                if not response.choices[0].message.content:
                    raise ValueError("Empty model answer")
                if response.choices[0].finish_reason != "stop":
                    raise ValueError(f"Incomplete completion: {response.choices[0].finish_reason}")
                return response
            except Exception as exc:
                append_json(OUT / "api_calls.jsonl", {"time": now(), **self.tag, "attempt": attempt,
                    "model": self.model, "error": error_text(exc), "seconds": time.perf_counter() - started})
                message = str(exc).lower()
                if "tokens per day" in message or "requests per day" in message or "daily" in message:
                    self.daily_limit = True
                status = getattr(exc, "status_code", None)
                if attempt == 2 or self.daily_limit or status not in {429, 500, 502, 503, 504}:
                    raise
                delay = min(float(getattr(exc, "response", SimpleNamespace(headers={})).headers.get("retry-after", 10)), 60)
                LOG.warning("API retry in %.1fs: %s", delay, error_text(exc))
                time.sleep(max(delay, 1))


def load_backend():
    # Import-time PersistentClient('./chroma_db') must resolve inside eval, never backend.
    runtime = OUT / "runtime"
    runtime.mkdir(exist_ok=True)
    os.chdir(runtime)
    sys.path.insert(0, str(ROOT / "backend"))
    import langchain_huggingface
    original_embeddings = langchain_huggingface.HuggingFaceEmbeddings
    def pinned_embeddings(**kwargs):
        kwargs['model_kwargs'] = {**kwargs.get('model_kwargs', {}), 'revision': EMBED_REV}
        return original_embeddings(**kwargs)
    with patch.object(langchain_huggingface, 'HuggingFaceEmbeddings', pinned_embeddings):
        import ingest
        import retriever
    # Both imported modules open the same isolated database.
    return ingest, retriever


def ingest_corpus(ingest, manifest):
    from fastapi import UploadFile
    from starlette.datastructures import Headers
    saved = read_json(OUT / "ingestion.json", {})
    rng = random.Random(SEED)
    for item in manifest:
        name = item["document"]
        if item["status"] != "downloaded":
            saved[name] = {"status": "failed", "error": item["error"]}
            continue
        previous = saved.get(name, {})
        count = len(ingest.collection.get(where={"source": f"{name}.pdf"}, include=[])["ids"])
        if previous.get("status") == "ok" and previous.get("pdf_sha256") == item["sha256"] and count == previous.get("chunks_added"):
            continue
        started = time.perf_counter()
        try:
            LOG.info("Ingesting %s via normal table-aware ingestion", name)
            with (DATA / "pdfs" / f"{name}.pdf").open("rb") as f:
                upload = UploadFile(file=f, filename=f"{name}.pdf", headers=Headers({"content-type": "application/pdf"}))
                # Stable IDs without changing production chunking/parsing/embedding logic.
                with patch("uuid.uuid4", side_effect=lambda: uuid.UUID(int=rng.getrandbits(128))):
                    result = asyncio.run(ingest.ingest_document(upload))
            saved[name] = {"status": "ok", "pdf_sha256": item["sha256"], "seconds": time.perf_counter() - started, **result}
            LOG.info("Ingested %s: %s", name, result)
        except Exception as exc:
            # Remove partial chunks; a failed PDF must not contribute partial evidence.
            ingest.delete_existing_document(f"{name}.pdf")
            saved[name] = {"status": "failed", "error": error_text(exc), "seconds": time.perf_counter() - started}
            LOG.error("Ingestion failed %s: %s", name, error_text(exc))
        write_json(OUT / "ingestion.json", saved)
    write_json(OUT / "ingestion.json", saved)
    return saved


def generate(sample, ingestion, retriever, gateway):
    path = OUT / "items.json"
    saved = read_json(path, {})
    # Warm the local encoder before timed questions. No answer or retrieval cache.
    retriever.embeddings_model.embed_query("Financial benchmark warmup")
    def vector_only(request, mode):
        return retriever.vector_search(request.question, retriever.build_where_filter(request), request.top_k)
    for index, row in enumerate(sample):
        qid = row["financebench_id"]
        order = CONFIGS if index % 2 == 0 else tuple(reversed(CONFIGS))
        for config in order:
            key = f"{qid}/{config}"
            if key in saved:
                continue
            item = {"id": qid, "config": config, "question": row["question"], "reference": row["answer"],
                    "metrics": {}, "metric_errors": {}}
            missing = sorted(d for d in required_docs(row) if ingestion.get(d, {}).get("status") != "ok")
            if missing:
                item.update(status="skipped", error=f"Required PDFs unavailable: {missing}")
            else:
                gateway.tag = {"phase": "generation", "id": qid, "config": config}
                started = time.perf_counter()
                try:
                    # Route through the normal query handler, including prompt and traceability.
                    client = SimpleNamespace(chat=SimpleNamespace(completions=gateway))
                    with patch.object(retriever, "groq_client", client):
                        if config == "vector":
                            with patch.object(retriever, "hybrid_retrieve", vector_only):
                                result = retriever.query(retriever.QueryRequest(question=row["question"], top_k=5))
                        else:
                            result = retriever.query(retriever.QueryRequest(question=row["question"], top_k=5))
                    item.update(status="ok", latency_seconds=time.perf_counter() - started,
                        output=result, **match_answer(result["answer"], row["answer"]))
                    # The production response hardcodes the hybrid label, even for the adapter.
                    item["output"]["retrieval_mode"] = config
                    LOG.info("Generated %s %s in %.2fs", qid, config, item["latency_seconds"])
                except Exception as exc:
                    item.update(status="failed", error=error_text(exc), failed_attempt_seconds=time.perf_counter() - started)
                    LOG.error("Generation failed %s %s: %s", qid, config, error_text(exc))
            saved[key] = item
            write_json(path, saved)
    return saved


def make_judge(gateway):
    from ragas.llms import BaseRagasLLM
    from ragas.run_config import RunConfig
    from langchain_core.outputs import Generation, LLMResult

    class Judge(BaseRagasLLM):
        def generate_text(self, prompt, n=1, temperature=0, stop=None, callbacks=None):
            generations = []
            for _ in range(n):
                kwargs = {"messages": [{"role": "user", "content": prompt.to_string()}], "temperature": 0,
                          "response_format": {"type": "json_object"}}
                if stop:
                    kwargs["stop"] = stop
                response = gateway.create(**kwargs)
                generations.append(Generation(text=response.choices[0].message.content,
                    generation_info={"finish_reason": response.choices[0].finish_reason}))
            return LLMResult(generations=[generations])

        async def agenerate_text(self, **kwargs):
            return await asyncio.to_thread(self.generate_text, **kwargs)

        def is_finished(self, response):
            return all(g.generation_info["finish_reason"] == "stop" for group in response.generations for g in group)

    return Judge(run_config=RunConfig(max_retries=1, timeout=300, seed=SEED))


def score(items, retriever, gateway):
    from ragas import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference

    judge = make_judge(gateway)
    embeddings = LangchainEmbeddingsWrapper(retriever.embeddings_model)
    metrics = {"faithfulness": Faithfulness(llm=judge),
               "answer_relevancy": ResponseRelevancy(llm=judge, embeddings=embeddings, strictness=3),
               "context_precision": LLMContextPrecisionWithReference(llm=judge)}
    for key, item in items.items():
        if item["status"] != "ok":
            continue
        sample = SingleTurnSample(user_input=item["question"], response=item["output"]["answer"],
            retrieved_contexts=[c["text"] for c in item["output"]["context"]], reference=item["reference"])
        for name, metric in metrics.items():
            if name in item["metrics"] or name in item["metric_errors"]:
                continue
            gateway.tag = {"phase": "judge", "id": item["id"], "config": item["config"], "metric": name}
            try:
                value = float(asyncio.run(metric.single_turn_ascore(sample, timeout=300)))
                if not math.isfinite(value):
                    raise ValueError("RAGAS returned a non-finite/undefined score")
                item["metrics"][name] = value
                LOG.info("Scored %s %s: %.4f", key, name, value)
            except Exception as exc:
                item["metric_errors"][name] = error_text(exc)
                LOG.error("Metric failed %s %s: %s", key, name, error_text(exc))
            write_json(OUT / "items.json", items)
    return items


def report(meta, sample, items):
    def cell(values, suffix=""):
        return f"{statistics.mean(values):.4f}{suffix} (n={len(values)})" if values else "Not measured (n=0)"
    ingestion = read_json(OUT / 'ingestion.json', {})
    ingested = [d for d in ingestion.values() if d.get('status') == 'ok']
    device = meta.get('embedding_device', read_json(OUT / 'preflight.json', {}).get('embedding_device_observed_in_run_log', 'see run.log'))
    lines = ["# DocMind FinanceBench results", "", f"Updated (UTC): {now()}",
        f"Local date (Asia/Kolkata): {datetime.now().astimezone(__import__('zoneinfo').ZoneInfo('Asia/Kolkata')).date()}", "",
        f"Run status: {meta.get('status', 'in_progress')}",
        f"Dataset: PatronusAI/financebench, revision `{HF_REV}`, JSONL SHA256 `{meta.get('dataset', {}).get('dataset_sha256', 'not downloaded')}`.",
        f"Public dataset population read from the pinned JSONL: {meta.get('dataset', {}).get('population', 'not measured')} records (train split).",
        f"Official PDF mirror revision: `{PDF_REV}`. Sample: {len(sample)} questions; Python random seed {SEED}, sorted question IDs then random.sample.",
        f"Generation model: `{meta['model']}` via Groq, temperature 0.2, seed {SEED}, reasoning_effort=low, max_completion_tokens=4096.",
        f"Judge for both configurations: `{meta['model']}` via Groq, temperature 0, seed {SEED}, reasoning_effort=low, JSON output.",
        f"RAGAS: {meta.get('ragas', 'unavailable')}. Local embeddings for retrieval AND answer relevancy: sentence-transformers/all-MiniLM-L6-v2, revision `{EMBED_REV}`; device selected by the normal backend ({device}).", "",
        f"Successfully ingested PDFs: {len(ingested)}. Stored text chunks: {sum(d.get('text_chunks', 0) for d in ingested)}; table chunks: {sum(d.get('table_chunks', 0) for d in ingested)}.", "",
        "## Comparison", "", "All means below use only actual successful measurements; n is the denominator. Missing scores are never replaced with zero.", "",
        "| Configuration | Answered | Faithfulness | Answer relevancy | Context precision | Exact accuracy | Exact-or-near accuracy | Mean latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for config in CONFIGS:
        rows = [v for v in items.values() if v['config'] == config and v['status'] == 'ok']
        vals = [config, f"{len(rows)}/{len(sample)}"]
        vals += [cell([v['metrics'][m] for v in rows if m in v['metrics']]) for m in METRICS]
        vals += [cell([int(v[k]) for v in rows]) for k in ('exact_match', 'near_match')]
        vals += [cell([v['latency_seconds'] for v in rows])]
        lines.append('| ' + ' | '.join(vals) + ' |')
    paired = [r['financebench_id'] for r in sample if all(items.get(f"{r['financebench_id']}/{c}", {}).get('status') == 'ok' for c in CONFIGS)]
    paired_fields = [*METRICS, 'exact_match', 'near_match', 'latency_seconds']
    def field(item, name):
        return item.get('metrics', {}).get(name) if name in METRICS else item.get(name)
    paired_sets = {name: [qid for qid in paired if all(field(items[f'{qid}/{c}'], name) is not None for c in CONFIGS)] for name in paired_fields}
    lines += ["", "### Paired comparison", "",
        "Each column below compares exactly the same question IDs in both configurations. If coverage differs, use this table for the configuration comparison; the table above retains all successful measurements.", "",
        "| Configuration | Faithfulness | Answer relevancy | Context precision | Exact accuracy | Exact-or-near accuracy | Mean latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for config in CONFIGS:
        lines.append('| ' + ' | '.join([config] + [cell([field(items[f'{qid}/{config}'], name) for qid in paired_sets[name]]) for name in paired_fields]) + ' |')
    lines += ["", "### Latency including failed attempts", "",
        "This table includes actual failed query durations as well as successful queries. Skips with no attempted query are excluded.", "",
        "| Configuration | All attempted queries: mean seconds | Failed attempts: mean seconds |",
        "|---|---:|---:|"]
    for config in CONFIGS:
        rows = [v for v in items.values() if v['config'] == config]
        durations = [v.get('latency_seconds', v.get('failed_attempt_seconds')) for v in rows]
        failures = [v['failed_attempt_seconds'] for v in rows if 'failed_attempt_seconds' in v]
        lines.append('| ' + ' | '.join([config, cell([v for v in durations if v is not None]), cell(failures)]) + ' |')
    lines += ["", f"Paired successful question IDs: {len(paired)}. See sample.json and items.json for the actual records.",
        "", "## Configuration and measurement", "",
        "Both search one shared, isolated corpus containing only the PDFs required by the sampled questions, including evidence document names. No gold page or document filters are supplied at query time. Gold answers/evidence are not supplied to the generator; answers are used only by metrics and matching.",
        "Normal ingest_document is called on complete PDFs: PyMuPDF text + markdown table extraction, normal recursive splitting (1200 characters, 250 overlap), local embeddings and ChromaDB. The production parser catches table-extraction errors internally and falls back to text; those silent page-level errors cannot be counted without changing its behavior.",
        "Vector: Chroma vector search, top 5, no BM25, fusion or reranking. Hybrid: unmodified hybrid_retrieve: 30 vector candidates + 30 BM25 candidates, reciprocal-rank fusion (k=60), rerank top 12, return top 5. DocMind's reranker is its existing weighted semantic/lexical/structure heuristic, not a cross-encoder. Mode detection and generation prompt are identical in both configurations.",
        "Latency is perf_counter wall time around the normal query handler, including retrieval, model generation, API retry waits and traceability embeddings. It excludes ingestion, startup, warmup and judging. Calls are serial, alternating configuration order by question; encoder is warmed first. Failed attempt times are saved separately, excluded from successful means.",
        "RAGAS classes: Faithfulness, ResponseRelevancy (strictness=3), LLMContextPrecisionWithReference. Context precision uses the FinanceBench reference answer. Each metric is scored separately; undefined values and exceptions are recorded as missing.",
        "", "## Exact / near matching rule", "",
        "Remove [S<number>] citations; lowercase; remove thousands separators between digits; tokenize words, signed decimals, and currency/percent symbols; normalize whitespace. Exact match requires identical normalized strings. Near match accepts exact OR multiset token F1 >= 0.80 with identical numerical-token multisets and identical yes/no/not/never token multisets. This conservative lexical proxy can reject correct paraphrases, unit conversions and rounded numbers, and is not a semantic correctness judge. No answer extraction or match thresholds are tuned after looking at results.",
        "", "## Reproducibility and limits", "",
        "Seeds fixed for Python, NumPy, Torch, deterministic ingest UUIDs and Groq requests. The normal backend selects the embedding device; fixed Torch threads, immutable dataset/PDF/embedding revisions, file hashes, software freeze and backend source hashes are recorded. Groq hosted inference, device kernels and Chroma approximate-neighbor tie ordering may still vary across reruns. Results resume from recorded items; use a new results directory for a fresh run.",
        "The application's original llama-3.3-70b-versatile model returned model_not_found during preflight. The recorded replacement is used for both generation and judging in this benchmark only; the application source is unchanged. Using the same model as generator and judge may introduce self-preference bias.",
        "", "## Failures and skipped measurements", ""]
    lines.append("A failed generation has no answer accuracy or RAGAS score assigned. Its actual attempt duration is retained in the latency table above; missing quality scores are not imputed.")
    lines.append("")
    failures = []
    if meta.get('fatal_error'):
        failures.append(f"Run failure: {meta['fatal_error']}")
    for doc in read_json(OUT / 'pdf_manifest.json', []):
        if doc['status'] != 'downloaded':
            failures.append(f"PDF {doc['document']}: {doc.get('error')}")
    for name, value in read_json(OUT / 'ingestion.json', {}).items():
        if value['status'] != 'ok':
            failures.append(f"Ingestion {name}: {value.get('error')}")
    for key, value in items.items():
        if value['status'] != 'ok':
            failures.append(f"{key}: {value['status']}: {value.get('error')}")
        for metric, err in value.get('metric_errors', {}).items():
            failures.append(f"{key} / {metric}: {err}")
    lines += [f"- {x}" for x in failures] if failures else ["No recorded failures so far."]
    expected = len(sample) * len(CONFIGS)
    lines += ["", f"Recorded items: {len(items)} / {expected}. Any missing rows or metrics are not measured; see run status above.",
        "", "Raw evidence: sample.json, pdf_manifest.json, ingestion.json, items.json, api_calls.jsonl, run.log, metadata.json, environment.txt. API logs contain prompts, contexts and responses, never API credentials.",
        "", "Sources: [FinanceBench dataset](https://huggingface.co/datasets/PatronusAI/financebench), [official PDFs](https://github.com/patronus-ai/financebench/tree/main/pdfs), [RAGAS](https://docs.ragas.io/en/stable/).", ""]
    (OUT / 'RESULTS.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['all', 'prepare', 'ingest', 'generate', 'score', 'report'], default='all')
    parser.add_argument('--model', default=MODEL)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(OUT / 'run.log')])
    logging.captureWarnings(True)
    os.environ.setdefault('PYTHONHASHSEED', str(SEED))
    os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from dotenv import load_dotenv
    load_dotenv(ROOT / 'backend' / '.env')
    random.seed(SEED)
    import numpy as np
    import torch
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    meta_path = OUT / 'metadata.json'
    meta = read_json(meta_path, {'started_utc': now(), 'model': args.model})
    previous_status = meta.get('status', 'not_started')
    if meta['model'] != args.model:
        raise ValueError('Refusing to mix models in existing results')
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'backend').glob('*.py'))}
    if meta.get('source_hashes', source_hashes) != source_hashes:
        raise ValueError('Backend changed since this evaluation began; archive results and start a new run')
    meta.setdefault('invocations', []).append({'time': now(), 'phase': args.phase, 'runner_sha256': sha(Path(__file__))})
    meta.update(status='in_progress', ragas=importlib.metadata.version('ragas'), seed=SEED,
        source_hashes=source_hashes,
        python=sys.version, platform=sys.platform, threads=4,
        hardware={'machine': platform.machine(), 'os': platform.platform(), 'processor': platform.processor()},
        git_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip())
    environment = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    environment_path = OUT / 'environment.txt'
    if environment_path.exists() and sorted(environment_path.read_text().splitlines()) != sorted(environment.splitlines()):
        raise ValueError('Python dependencies changed since this evaluation began; archive results and start a new run')
    environment_path.write_text(environment)
    sample = read_json(OUT / 'sample.json', [])
    items = read_json(OUT / 'items.json', {})
    try:
        if args.phase in ('all', 'prepare'):
            sample, manifest, dataset_meta = prepare()
            meta['dataset'] = dataset_meta
        else:
            manifest = read_json(OUT / 'pdf_manifest.json', [])
        write_json(meta_path, meta)
        report(meta, sample, items)
        if args.phase in ('all', 'ingest', 'generate', 'score'):
            ingest, retriever = load_backend()
            meta['embedding_device'] = str(retriever.embeddings_model._client.device)
            meta['embedding_revision'] = retriever.embeddings_model._client[0].auto_model.config._commit_hash
            meta['chroma_configuration'] = retriever.collection.configuration_json
            write_json(meta_path, meta)
            if args.phase in ('all', 'ingest'):
                ingest_corpus(ingest, manifest)
            gateway = Gateway(args.model)
            if args.phase in ('all', 'generate'):
                items = generate(sample, read_json(OUT / 'ingestion.json', {}), retriever, gateway)
                report(meta, sample, items)
            if args.phase in ('all', 'score'):
                items = score(items, retriever, gateway)
        if args.phase in ('all', 'score'):
            complete = len(items) == len(sample) * len(CONFIGS) and all(
                i['status'] == 'ok' and all(m in i['metrics'] for m in METRICS) for i in items.values())
            meta['status'] = 'completed' if complete else 'completed_with_missing_measurements'
        elif args.phase != 'report':
            meta['status'] = f'phase_{args.phase}_finished'
        else:
            meta['status'] = previous_status
        meta.pop('fatal_error', None)
    except Exception as exc:
        meta.update(status='failed', fatal_error=error_text(exc))
        LOG.error('Run failed: %s\n%s', error_text(exc), traceback.format_exc())
        raise
    finally:
        meta['updated_utc'] = now()
        write_json(meta_path, meta)
        report(meta, sample, read_json(OUT / 'items.json', items))


if __name__ == '__main__':
    main()
