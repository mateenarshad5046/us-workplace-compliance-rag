# SafetyGuard: Citation-Enforced OSHA Compliance Assistant

A Retrieval-Augmented Generation (RAG) system that answers US workplace-safety questions **only** from retrieved OSHA regulatory text, cites the exact CFR paragraph with a verbatim quote, and **refuses** when the indexed regulations do not cover the question.

> **Disclaimer:** This is an informational research prototype, not legal advice. Always verify against the official eCFR text and consult a qualified professional.

---

## 1. Problem Statement

### The Challenge
Small and mid-sized industrial, warehouse and manufacturing businesses (20-250 employees) must follow detailed federal safety rules. Site supervisors, EHS coordinators and HR generalists often search through long regulatory text by hand to confirm a rule during daily work or an audit. Manual lookup is slow, and guessing risks worker injuries and costly citations. General-purpose LLMs are a poor fit because they can invent legal thresholds and cite sections that do not exist.

### Target Users
- **Primary:** EHS coordinators, warehouse managers, plant operations supervisors.
- **Secondary:** HR managers responsible for safety training records and OSHA injury/illness reporting.

### Solution
A citation-enforced RAG pipeline that:
1. ingests official eCFR text and splits it into paragraph-level chunks with exact citations,
2. retrieves with hybrid keyword + semantic search,
3. generates answers only from retrieved passages,
4. verifies every quote and CFR reference before returning an answer,
5. refuses with a fixed message when the corpus does not support an answer.

---

## 2. Scope

### Covered standards (MVP)

| Standard | Domain | Example topics |
| :--- | :--- | :--- |
| **29 CFR 1910.132** | Personal protective equipment | Hazard assessment, employer payment, training |
| **29 CFR 1910.147** | Control of hazardous energy (lockout/tagout) | Written procedures, periodic inspections, lock removal |
| **29 CFR 1910.178** | Powered industrial trucks | Operator training and 3-year evaluation, battery charging, maintenance |
| **29 CFR Part 1904** | Injury and illness recordkeeping | Reporting deadlines (8 h / 24 h), OSHA 300/300A/301 forms, retention |

Corpus size: **701 paragraph-level chunks**, each tagged with its exact citation.

### Out of scope (non-goals)
- All other OSHA standards (for example fall protection, hazard communication, respiratory protection, confined spaces, machine guarding, hearing conservation).
- OSHA penalty amounts, state-plan rules, other federal agencies (EPA, DOL) and state law.
- Legal interpretation, letters of interpretation and case law.

Questions about these topics are expected to be **refused**.

---

## 3. System Architecture and Guardrails

```
eCFR XML -> ingest.py -> paragraph chunks (osha_chunks.jsonl)
                              |
user question -> retriever.py (BM25 + embeddings, rank fusion, refusal gate)
                              |
                       generator.py (Gemini, structured JSON)
                              |
               verification: quotes + CFR references checked against sources
                              |
                      api.py (FastAPI)  ->  answer + citations, or fixed refusal
```

1. **Paragraph-level ingestion (`src/ingest.py`):** Parses eCFR XML at section and paragraph level. Inline paragraph labels such as `(a) ... (1) ...` are split into separate chunks, and nested labels are resolved so each chunk has an exact citation (for example `29 CFR 1904.39(a)(1)`). Unlabeled continuation paragraphs are flagged.
2. **Hybrid retrieval (`src/retriever.py`):** BM25 (keeps CFR numbers like `1910.147` as single tokens) combined with Gemini embeddings through reciprocal rank fusion. A **refusal gate** drops weak matches: a chunk must pass both a cosine threshold and a BM25 threshold. Query embeddings are cached on disk and retried with backoff on rate limits.
3. **Grounded generation (`src/generator.py`):** The model returns only `source_id` and a `quote` for each citation. The citation, section title and URL are filled in from the retrieved chunk, never from model text.
4. **Verification:** A citation is kept only if its quote appears verbatim in that chunk (after whitespace and quote normalization). Any CFR reference in the answer must match a retrieved citation or appear inside retrieved text. Otherwise the system refuses, and the response includes a `refusal_reason`.
5. **REST API (`src/api.py`):** FastAPI endpoints `/query` and `/health`.

---

## 4. Quick Start

Requires Python 3.10+ and a Gemini API key.

```bash
# 1. Clone
git clone https://github.com/mateenarshad5046/us-workplace-compliance-rag.git
cd us-workplace-compliance-rag

# 2. Virtual environment and dependencies
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt

# 3. Configuration (add your GEMINI_API_KEY)
cp .env.example .env        # Windows PowerShell: copy .env.example .env

# 4. Build the data (embeddings are not stored in git)
python src/ingest.py               # downloads eCFR text, writes data/processed/osha_chunks.jsonl
python -m src.retriever --index    # builds embeddings; takes several minutes on the free tier

# 5. Run the API
python -m uvicorn src.api:app --reload --port 8000
```

Never commit your `.env` file.

## Run with Docker
Requires Docker and a `.env` file with your `GEMINI_API_KEY`. Build the embeddings first
(`python -m src.retriever --index`), because the image never contains them.

    docker compose up --build

Then check it:

    Invoke-RestMethod http://localhost:8000/health
    Invoke-RestMethod -Method Post -Uri http://localhost:8000/query -ContentType "application/json" -Body '{"question":"Within how many hours must an employer report a work-related fatality to OSHA?"}'

The image contains only `src/` and the chunks file. `.env` and the embeddings file are never
in the image. On every push, GitHub Actions builds the image, checks that it has no secrets
or embeddings, starts it with a fake key and checks `/health`.



---



## 5. API Usage

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Within how many hours must an employer report a work-related fatality to OSHA?", "top_k": 5}'
```

The response contains:

| Field | Meaning |
| :--- | :--- |
| `question` | The submitted question |
| `is_answered` | `true` if a verified answer was produced, otherwise `false` |
| `answer` | The grounded answer, or the fixed refusal message |
| `citations` | List of `citation`, `section_title`, `quote`, `source_url` (empty on refusal) |
| `refusal_reason` | Why it refused (for example `no_chunks`, `model_declined`, `no_verified_quotes`, `unretrieved_cfr:...`) |
| `latency_ms` | Server-side processing time |

`GET /health` reports the number of indexed chunks and whether the dense index is loaded.

---

## 6. Configuration

Set in `.env` (see `.env.example`):

| Variable | Purpose |
| :--- | :--- |
| `GEMINI_API_KEY` | Gemini API key |
| `EMBEDDING_MODEL` | Embedding model (default `gemini-embedding-001`) |
| `GENERATION_MODEL` | Generation model name |

Retrieval settings live in `src/config.py`: `TOP_K`, `MIN_COSINE_SCORE` (0.67) and `MIN_BM25_SCORE` (4.5). These thresholds were calibrated on this project's own test set (see limitations).

---

## 7. Evaluation (26 Dec 2026)
Self-built test set: 76 in-scope questions (about 21 of 33 indexed sections) and 25
out-of-scope questions. Context expansion (adding parent and sibling paragraphs) was added
after reviewing earlier failures on this same set, so the gain is likely optimistic.

| Metric | Before expansion (25 Dec) | After (26 Dec) |
| :--- | :--- | :--- |
| Retrieval recall@5 | 93.4% (71/76) | 93.4% |
| Recall@context | n/a | 96.1% (73/76) |
| Citation accuracy (strict = lenient) | 93.4% | 96.1% (73/76) |
| In-scope false refusals | 6.6% (5/76) | 2.6% (2/76) |
| Wrong-paragraph answers | 0 | 1 (1904.41: cited a paragraph that points to the due date) |
| Out-of-scope refusal | 100% (25/25) | 100% (25/25) |
| Latency p50 / p95 | 2.6 s / 8.2 s | 2.6 s / 5.7 s |

Known failures: (1) two sub-paragraphs (1910.147(e)(3)(i), 1910.178(l)(2)(i)(A)) are still
not retrieved, so the system refuses; (2) answers that cite a paragraph which only
cross-references the paragraph containing the fact. Raw results: docs/eval_results_2026-12-26.json

**Reproduce:**
```bash
python scripts/validate_testset.py      # checks every test item against the indexed text
python scripts/run_eval.py --skip-llm   # retrieval only, no generation calls
python scripts/run_eval.py --sleep 6    # full evaluation
```
Raw results from the reported run: `docs/eval_results_2026-12-08.json`. Offline unit tests (mocked Gemini) run with `python -m pytest tests/ -v` and in GitHub Actions CI.

---

## 8. Known Limitations

- **Small, author-written test set.** Questions are partly derived from the indexed text, so results are early indicators, not a production guarantee. The refusal thresholds were calibrated on the same set, so refusal numbers are likely optimistic on unseen questions.
- **Child paragraphs that need their parent.** Short sub-paragraphs (for example `1910.178(l)(2)(i)(A)`) only make sense with their parent lead-in sentence, and retrieval can miss them.
- **Conservative quote verification.** Answers are refused when the model's quote is not an exact copy of the source, which causes some false refusals by design.
- **Narrow coverage.** Only the standards listed in Section 2 are indexed.
- **Latency depends on the Gemini API,** including free-tier rate limits.
- **No authentication or rate limiting** on the API yet, so do not expose it publicly with your own key.

---

## 9. Project Structure

```
src/
  config.py        settings and thresholds
  ingest.py        eCFR XML -> paragraph chunks
  retriever.py     hybrid retrieval and refusal gate
  generator.py     grounded generation and verification
  api.py           FastAPI service
scripts/
  validate_testset.py       validates the test set against the chunks
  run_eval.py               evaluation harness
  calibrate_thresholds.py   suggests retrieval thresholds
tests/             offline unit tests; tests/data holds the evaluation questions
data/processed/    osha_chunks.jsonl (embeddings are generated locally, not committed)
docs/              evaluation results
```

---

## 10. Roadmap

- [x] **Phase 1, Foundation:** scope, problem statement, repository.
- [x] **Phase 2, Data pipeline:** eCFR ingestion and paragraph-level chunking with exact citations.
- [x] **Phase 3, Retrieval and API:** hybrid search, citation verification, refusal logic, FastAPI endpoints.
- [x] **Phase 4, Evaluation:** 50 + 25 question evaluation with reproducible scripts (Section 7).
- [x] **Next:** parent-paragraph context expansion, Docker image and Railway deployment, simple web UI, API authentication and rate limiting.
![CI](https://github.com/mateenarshad5046/us-workplace-compliance-rag/actions/workflows/ci.yml/badge.svg)
![Docker image](https://github.com/mateenarshad5046/us-workplace-compliance-rag/actions/workflows/docker.yml/badge.svg)