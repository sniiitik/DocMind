# DocMind

DocMind lets you upload PDFs, text files and Markdown files, then ask questions about them. Answers include source citations and the retrieved passages so you can check where the information came from.

You can also summarize documents, compare them, and look for risks, action items or information in tables.

The frontend uses Next.js, React, TypeScript and Tailwind CSS. The backend uses FastAPI, ChromaDB, sentence-transformers and Groq. Embeddings and reranking run locally; answer generation uses the Groq API.

## How it works

When you upload a document, DocMind extracts its text and tables, splits them into chunks, creates embeddings and stores them in a local ChromaDB index. PDF tables are extracted with PyMuPDF and stored as Markdown alongside the page text.

For each question, it:

1. Looks for a company, fiscal year, quarter and filing type in the question. Where possible, it narrows the search to matching documents using their metadata.
2. Retrieves candidates using vector search and BM25, then combines their rankings.
3. Uses a cross-encoder to rerank the candidates and selects the top five passages.
4. Sends those passages and the question to Groq to generate an answer with citations.

Routing recognizes filing names such as `AMD_2022_10K.pdf`. If the question or document metadata is incomplete, the search may remain broader. Reference answers and benchmark evidence are never used to route questions.

The default generator is `openai/gpt-oss-120b`. The reranker is `cross-encoder/ms-marco-MiniLM-L6-v2`.

## Run locally

You need Python 3.12, Node.js 20.9 or newer, and a [Groq API key](https://console.groq.com). Python 3.12 was used for the backend and benchmark runs.

Clone the repository:

```bash
git clone https://github.com/sniiitik/DocMind.git
cd DocMind
```

Set up the backend:

```bash
cd backend
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Create a file named `.env` inside `backend` and add your key:

```dotenv
GROQ_API_KEY=your_key_here
```

You can set `GROQ_MODEL` in the same file to change the app's generator. The benchmark uses its own fixed models, recorded in the evaluation configuration.

Start the backend from the `backend` folder:

```bash
python -m uvicorn main:app --reload --port 8000
```

Open a second terminal in the project root and start the frontend:

```bash
cd rag-frontend
npm ci
npm run dev -- --port 3000
```

Open [localhost:3000](http://localhost:3000). Upload a document through **Documents**, then go to **Chat** to ask about it. Keep both terminals running.

The embedding and reranking models download when first needed. API calls use your Groq account's limits and billing. Backend API documentation is available at [localhost:8000/docs](http://localhost:8000/docs).

## FinanceBench evaluation

DocMind was evaluated on 29 November 2026 using a fixed sample of 50 questions from [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench), with seed 42. Only the 38 PDFs needed by those questions were indexed, using the normal table-aware ingestion.

Three retrieval configurations were tested with the same generator and answer settings:

- **Vector only:** vector search without routing or reranking.
- **Previous hybrid:** vector search, BM25, rank fusion and the original heuristic reranker.
- **Routing + cross-encoder:** document routing, larger candidate pools and a cross-encoder reranker.

Generation used `openai/gpt-oss-120b`. A separate model, `qwen/qwen3.8-27b`, compared answers with the FinanceBench references and assigned the correctness labels below. The rubric accepts paraphrases, equivalent units and valid rounding. These are automated judgments, not expert-reviewed labels.

| Configuration | Correct | Partially correct | Abstained | Wrong | Average query time |
|---|---:|---:|---:|---:|---:|
| Vector only | 9 | 4 | 28 | 9 | 2.84 s |
| Previous hybrid | 7 | 5 | 30 | 8 | 4.39 s |
| Routing + cross-encoder | 15 | 5 | 20 | 10 | 4.38 s |

The new retrieval pipeline reduced abstentions and produced more correct answers than the previous hybrid. It also produced more wrong answers, so there is still work to do on passage selection and financial reasoning.

The same independent judge was used for RAGAS:

| Configuration | Faithfulness | Answer relevancy | Context precision |
|---|---:|---:|---:|
| Vector only | 0.7318 | 0.3278 | 0.1971 |
| Previous hybrid | 0.7924 | 0.3111 | 0.2293 |
| Routing + cross-encoder | 0.8150 | 0.4740 | 0.2971 |

Faithfulness uses the same 49 questions across configurations because one judge response failed JSON validation. Relevancy and context precision use all 50. All 150 answers completed without truncation. Query time includes retrieval, reranking, generation and traceability; it excludes ingestion, model loading and judging.

The answer-length fix asks for concise responses, increases the completion budget and retries with a larger budget if the model truncates. The same generation changes apply to all three configurations in this comparison.

Run or resume the evaluation from the project root:

```bash
bash eval/run.sh
```

See [the evaluation README](eval/README.md) for setup and the full protocol. [RESULTS.md](eval/results/RESULTS.md) records dataset and model revisions, settings, denominators and failures. [Raw outputs and judge responses](eval/results/routing_cross_encoder/) are saved alongside it. [Earlier results](eval/results/previous_run/RESULTS.md), including the problems with lexical answer matching, are preserved separately.

## Scores in the app

The **Evals** page uses local embedding-similarity checks to give feedback on answers and retrieved context. Those scores are heuristics, and they can miss factual errors or penalize valid paraphrases.

The FinanceBench results above come from the separate reference-based judge and RAGAS evaluation in `eval/`.

## Screenshots

### Document upload

![Document upload](images/upload.png)

### Chat

![Chat interface](images/chat.png)

![Example answer](images/chat2.png)

### Evaluation dashboard

![Evaluation dashboard](images/dashboard.png)

## Project layout

```text
backend/
  main.py              FastAPI routes and CORS setup
  ingest.py            Document parsing, chunking and indexing
  document_routing.py  Company, period and filing metadata routing
  retriever.py         Retrieval, reranking and answer generation
  evaluator.py         Local scoring used by the app
rag-frontend/          Next.js frontend
eval/                  Benchmark code, tests and saved results
experiments/           Earlier evaluation scripts
images/                Screenshots
```

## Limitations

- Retrieval still misses relevant passages, and the model can choose the wrong period, company or table row even when useful evidence is available.
- Questions that omit the company can be ambiguous when several filings are indexed.
- Scanned PDFs need OCR before they can be used. Table extraction can also fall back to plain text when parsing fails.
- Answers are returned as complete responses; streaming is not implemented.
- The current app has no user authentication or per-user document isolation.
- The benchmark covers a small sample. Its results depend on the selected questions, generator, judge and local hardware.

## License

MIT
