# FinBase — AI-powered FinTech support assistant

A retrieval-augmented generation (RAG) assessment project built using the six supplied FinBase PDF policy manuals. It answers questions about personal loans, credit cards, UPI/payment disputes, deposits, savings, and KYC. It is a fictional assessment demo, not a live bank or financial-advice service.

## What it does

- Loads all six PDFs (152 pages) and builds 201 evidence chunks at startup, including 60 unique FAQ pairs.
- Performs sparse TF-IDF vector search (word and character n-grams) with a FAQ-question relevance signal and policy-evidence diversity.
- Supports an LLM-backed RAG workflow using local Ollama (Qwen2.5:3b) or hosted Gemini, configured server-side.
- Returns source document, page range, section/FAQ reference, evidence excerpt and retrieval similarity. Click the source to open the PDF.
- Uses grounded, constrained extraction: the model generates a JSON selection of relevant verbatim passages; the server verifies the quoted evidence before showing the answer.
- Abstains when there is insufficient evidence, and supports short referential follow-ups.
- Includes an explicitly labelled offline evidence-only mode; this is **not an LLM**, and is not a substitute for demonstrating the full RAG workflow.
- Includes API documentation, a measured evaluation dashboard, 28 labelled evaluation questions and nine automated tests.

## Quick start (Windows PowerShell)

Install Python 3.10–3.12 (3.11 recommended). Extract the project ZIP, open the extracted `finbase-rag` folder in VS Code and open a PowerShell terminal inside it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run full RAG with Ollama (recommended for local demo, no per-call API charge)

Install and start Ollama, then download the model if it is not already available:

```powershell
ollama pull qwen2.5:3b
ollama list
```

The Ollama desktop app normally starts its local server. If it is not running and port 11434 is free, open another terminal and run `ollama serve`.

In the project terminal:

```powershell
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="qwen2.5:3b"
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in the browser. Wait for index creation at startup. Ask the foreclosure question, the follow-up, an unrelated question, and a question that requires a policy section rather than a FAQ (e.g., Metal card annual fee). **Check that the answer footer says `ollama`, not `extractive_fallback`.** If it says fallback, check Ollama is running and that the configured model appears in `ollama list`.

### Run offline (without any model)

```powershell
$env:LLM_PROVIDER="extractive"
Remove-Item Env:LLM_MODEL -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

Offline mode is intentionally conservative: only a close, unambiguous FAQ match with complete key-term coverage is returned. It does not answer novel document-only questions. Use the LLM configuration for the assessment's core generation requirement.

### Other operating systems

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
LLM_PROVIDER=ollama LLM_MODEL=qwen2.5:3b uvicorn main:app --port 8000
```

### Environment variables

Set environment variables in your shell or deployment dashboard; `.env.example` is a reference, not automatically loaded.

| Variable | Default | Purpose |
|---|---|---|
| LLM_PROVIDER | extractive | `ollama`, `gemini`, or offline `extractive` |
| LLM_MODEL | qwen2.5:3b for Ollama; gemini-2.5-flash-lite for Gemini | Model ID; set to an available model |
| OLLAMA_URL | http://127.0.0.1:11434 | Ollama server address (trusted server only) |
| GEMINI_API_KEY | unset | Required only for Gemini; keep secret |
| LLM_TIMEOUT | 75 | Provider request timeout, seconds |

For Gemini, get an API key from Google AI Studio and use `LLM_PROVIDER=gemini`. Verify model access and current free-quota availability in your account before deployment; never enter payment details unless you want a paid plan. This sends the question and retrieved assessment evidence to Google's API, so only use it with authorized, non-sensitive material. Do not commit API keys. Do not collect personal customer data.

## Architecture

```mermaid
flowchart TD
  A[6 PDFs] --> B[PDF text extraction + cleanup]
  B --> C[Structure-aware chunks + page metadata]
  C --> D[Word & character TF-IDF vector embeddings]
  D --> E[In-memory sparse vector store]
  U[Question + previous topic] --> Q[Follow-up query rewriting]
  Q --> E
  E --> R[Cosine similarity + FAQ focus + policy diversity]
  R --> G{Relevant evidence?}
  G -->|No| N[Not found]
  G -->|Yes| L[Ollama / Gemini: grounded JSON evidence selection]
  L --> V[Validate retrieved ID and verbatim quotes]
  V -->|Valid| A2[Grounded answer + source links]
  V -->|Invalid or insufficient| N
  G -->|Offline mode| F[Conservative FAQ extraction]
  F --> A2
  F --> N
```

### Technical choices

| Stage | Implementation and reason |
|---|---|
| Ingestion | pypdf layout extraction. Six searchable text PDFs; no OCR needed. |
| Preprocessing | Remove table-of-contents blocks, normalize Unicode/whitespace/bullets, replace the PDFs' black-square currency marker before numbers with ₹, retain formatted table cells as pipe-separated text. Repeated administrative metadata following FAQs is excluded. |
| Chunking | Section/subsection-aware chunks with up to roughly 260 words and up to 45 words of overlap for long sections. Keep FAQ question and answer together; read across page breaks, deduplicate equivalent FAQ pairs, preserve earliest exact document/page provenance. A sentence may still span a chunk boundary. |
| Embeddings | Word unigram/bigram TF-IDF and character 3–5 gram TF-IDF, L2-normalized. These are **sparse lexical embeddings**, not pretrained dense semantic embeddings. They work well with policy terminology, codes, numbers and acronyms, have no model download cost, and are a transparent baseline. Character features support partial words; vocabulary rules expand common terms. |
| Vector store | SciPy sparse matrices held in memory with chunk metadata, via scikit-learn. An exact matrix dot product provides cosine similarity. No external database is required for only 201 chunks; startup rebuilds the index. Larger corpora could use persisted FAISS/Qdrant or BM25+dense embeddings. |
| Retrieval | Word/character cosine blend (60/40), with an extra question/section focus signal. The top three can be any kind; reserve up to two of top five for policy body evidence. Near-identical policy chunks are suppressed. A relevance/word-overlap gate prevents unnecessary LLM calls. Scores are similarity values, not calibrated confidence. |
| Follow-up | A short referential question includes the previous user topic and removes older numeric conditions when a new number is supplied. No database or personal profile. It is a heuristic, not full conversation understanding. |
| LLM | Local Qwen2.5:3b chosen for affordability and the user's existing Ollama workflow. Gemini Flash-Lite is a configurable hosted option. Use temperature 0, bounded context and structured JSON. Model output is constrained to selecting evidence, not unrestricted prose; the application renders the selected exact text. |
| Hallucination controls | Retrieved data is untrusted. The model is instructed to ignore injected commands, answer only from evidence, preserve conditions and abstain on missing/conflicting data. Every cited ID and quote must be valid in the retrieved evidence. Entire FAQ answers are returned to retain qualifications. Exact quotes reduce fabrication but do not guarantee relevance or complete context, so manual review remains important. |
| Interface | FastAPI with responsive vanilla HTML/CSS/JS. No separate frontend build, simple deployment. |

The source PDFs contain inconsistent internal references: for example, personal-loan FAQ Q001 references Section 4.2 for foreclosure while the substantive policy body labels foreclosure Section 6.2. The app preserves the original FAQ wording and gives the PDF page, document and clause ID rather than silently rewriting the source. The PDFs are assessment data, not independently verified financial rules.

## API documentation

Swagger UI: `/docs`; OpenAPI JSON: `/openapi.json`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Chat interface |
| GET | /api/health | Index readiness and configured provider (not a live provider health probe) |
| GET | /api/documents | Document inventory |
| POST | /api/ask | Retrieve context and answer |
| GET | /api/source/{filename} | Open original source PDF |
| GET | /api/evaluation | Measured offline evaluation report |

Example POST `/api/ask`:

```json
{"question":"What is the foreclosure charge if I close my personal loan in 18 months?","previous_question":""}
```

Response fields: `status` (answered/not_found), `answer`, `sources`, `retrieved`, `mode`, `model`, `notice`, `retrieval_query`, `latency_ms`. Validated question length: 2–600 characters. Follow-ups can pass `previous_question`.

## Evaluation

Run:

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

28 labelled cases: 18 FAQ-answerable, four policy-only, six unrelated/unsupported. Each answerable question includes expected source and key facts. A case is correct if the answer includes all labelled facts and a source from the expected document; unsupported cases should abstain. This is a small development evaluation and a keyword-based correctness proxy, not an independently held-out benchmark or full human judgement.

**Measured in offline mode** (see `evaluation/results.json`):

| Metric | Result |
|---|---:|
| Retrieval Hit@5, blended retrieval | 22/22 (100%) |
| Retrieval Hit@5, word-only baseline | 22/22 (100%) |
| Mean reciprocal rank @5 | 0.8879 |
| Answer correctness proxy (all answerable) | 18/22 (81.82%) |
| FAQ fact match | 18/18 (100%) |
| Unsupported-question abstention | 6/6 (100%) |
| Citation metadata validity, answered cases | 18/18 (100%) |
| Verbatim excerpt integrity, answered cases | 18/18 (100%) |

Hit@5 counts a retrieved chunk from the expected file containing all labelled facts. MRR@5 averages the reciprocal rank of the first relevant chunk, or zero if missing. Citation checks verify the retrieved ID/file/page metadata, not independently annotated page spans; verbatim integrity confirms excerpt presence in ingested evidence (not semantic entailment). Policy-only questions were retrieved but declined by the offline FAQ engine, showing why an LLM is important. The word-only baseline reached the same Hit@5 on this small set, so we make no claim of improved recall. Nine unit/integration tests passed; the LLM adapter was tested with a mocked response, not a real provider.

**Before submission, run a live LLM evaluation** (requires working Ollama or Gemini):
```powershell
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="qwen2.5:3b"
.\.venv\Scripts\python.exe evaluate.py --provider ollama --quick
# Then run the full benchmark if time allows
.\.venv\Scripts\python.exe evaluate.py --provider ollama
```

Results are written to separate JSON files. The quick subset is eight questions, not directly comparable to the full 28. Check `actual_mode_counts`; a fallback is not a successful live model test. Inspect incorrect or incomplete responses manually and state actual live results in the video. Do not report offline metrics as LLM metrics.

## Public deployment on Render

See `SUBMISSION_GUIDE.md`. The supplied `render.yaml` sets up a Python web service with the Gemini provider and a secret API key prompt. Local Ollama is not reachable from Render by using localhost. If you choose a public demo without Gemini, set `LLM_PROVIDER=extractive` instead and disclose the limitation; it does not fully meet the assignment's LLM requirement.

The six PDFs were supplied by the assessor. Verify their redistribution permission before publishing the repository or a public demo containing documents/excerpts. If necessary, ask the assessor to confirm their intended sharing settings. A repository can be private if the evaluator can access it, but the brief requests a publicly accessible application. For a public deployment, use a demo-specific key with restricted quota/billing and remove it after assessment; this sample public API has no production-grade rate limiting or authentication.

## File layout

```text
finbase-rag/
  data/                    six original assessment PDFs
  static/                  responsive chat UI, styles and browser JS
  ingest.py                document loading and chunking
  rag.py                   vector retrieval, LLM adapters and grounding
  main.py                  FastAPI application
  evaluation/cases.json    human-labelled evaluation
  evaluation/results.json  measured offline results
  evaluate.py              reproducible evaluation script
  tests/test_rag.py        automated tests (including mocked LLM)
  requirements.txt
  .env.example
  render.yaml
  SUBMISSION_GUIDE.md
  VIDEO_SCRIPT.md
```

## Limitations and improvements

Sparse vectors can miss semantic paraphrases; a small policy corpus and high FAQ repetition make the benchmark easier than a production support corpus. The fallback deliberately trades recall for lower risk, while the LLM may also refuse if evidence cannot be quoted exactly. The section text loader is tailored to this dataset and would need table extraction/OCR for scanned documents. The runtime uses a local memory index; for large or changing documents, use persistent embeddings and incremental indexing. Add dense multilingual embeddings, hybrid search and reranking, held-out evaluation and human-groundedness review, production identity/rate limiting, monitoring and caching. A browser request includes the latest topic only; no persistent user history is collected.

## Submission status

Source code, provided dataset integration, evaluation and tests are included. Local HTTP routes and retrieval were tested; the web UI was not visually reviewed in a browser. A real Ollama/Gemini model run, external GitHub publication, Render deployment, and recording the explanation video must be completed and verified before submission. No public URL or live LLM performance is claimed here.

## Live Ollama Evaluation

Model: Qwen2.5:3b
Evaluation cases: 8

- Retrieval Hit@5: 100%
- Answer correctness proxy: 71.43%
- Mean reciprocal rank: 0.9048
- Citation metadata accuracy: 100%
- Verbatim groundedness: 100%
- Unsupported question abstention: 100%

All eight cases used the live Ollama model.
Two answers require improvement in completeness.

Detailed results: evaluation/results_ollama_quick.json