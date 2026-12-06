# US Workplace Compliance RAG — OSHA Safety Assistant

An audit-ready Retrieval-Augmented Generation (RAG) system that answers US workplace safety and health questions strictly grounded in official **OSHA General Industry Standards (29 CFR Part 1910)** and **Recordkeeping Rules (29 CFR Part 1904)**.

---

## 1. Problem Statement

### The Challenge
Small and mid-sized industrial, warehouse, and manufacturing businesses (20–250 employees) operate under strict federal safety mandates defined in OSHA's General Industry standards (`29 CFR 1910`). Site supervisors, EHS coordinators, and HR generalists currently rely on manual searches across hundreds of pages of dense regulatory text to verify compliance rules during daily operations or safety audits. Manual lookup creates operational bottlenecks, while guessing risks worker injuries and costly federal citations. Conversely, standard general-purpose LLMs are unsuitable for regulatory compliance because they hallucinate legal thresholds and fail to cite exact CFR subsections.

### Target Users
- **Primary:** Environmental, Health, and Safety (EHS) coordinators, warehouse managers, and plant operations supervisors.
- **Secondary:** HR managers responsible for safety training logs and mandatory OSHA injury/illness reporting.

### Solution
A citation-enforced RAG pipeline that ingests official OSHA regulatory text, indexes it with hierarchical section metadata, and answers plain-English compliance queries exclusively from retrieved statutory passages. Every response includes the exact CFR citation and verbatim source excerpt, and any query unsupported by the indexed corpus triggers an explicit refusal rather than a speculative answer.

### MVP Success Criteria
- **100% Grounded Claims:** Every regulatory assertion maps directly to retrieved `29 CFR` text chunks.
- **Exact Section Citations:** Responses cite the precise standard and paragraph (e.g., `29 CFR 1910.147(c)(4)(i)`).
- **Zero-Hallucination Refusal:** Out-of-scope queries (e.g., state tax rules or uncovered standards) receive a deterministic fallback stating that the rule is not present in the regulatory database.

---

## 2. Initial Regulatory Corpus (MVP Scope)

| Standard | Regulatory Domain | Key Compliance Topics Covered |
| :--- | :--- | :--- |
| **29 CFR 1910.132** | Personal Protective Equipment (PPE) | Hazard assessments, employer payment rules, equipment training |
| **29 CFR 1910.147** | Control of Hazardous Energy (LOTO) | Lockout/tagout procedures, energy isolation, periodic inspections |
| **29 CFR 1910.178** | Powered Industrial Trucks | Forklift operator certification, 3-year evaluations, pre-shift checks |
| **29 CFR Part 1904** | Injury & Illness Recordkeeping | OSHA Forms 300/300A/301, 8-hour fatality & 24-hour hospitalization reporting |

---

## 3. System Architecture & Guardrails

1. **Hierarchy-Preserving Ingestion (`src/ingest.py`):** Parses raw CFR regulatory text along statutory section boundaries (`Part -> Subpart -> Section -> Paragraph`) so citations remain intact and never split mid-rule.
2. **Hybrid Retrieval (`src/retriever.py`):** Combines dense semantic embeddings with sparse keyword matching (BM25) to capture both conceptual safety questions and exact CFR codes or technical terms.
3. **Grounded Generation (`src/generator.py`):** Constrains the LLM via strict system instructions and structured Pydantic outputs to synthesize answers solely from retrieved context chunks, returning inline citations and source snippets.
4. **REST API (`src/api.py`):** Exposes `/query` and `/health` endpoints built with **FastAPI** for integration into internal compliance portals or chat interfaces.

---

## 4. Local Setup & Verification

```bash
# 1. Clone repository
git clone https://github.com/mateenarshad5046/us-workplace-compliance-rag.git
cd us-workplace-compliance-rag

# 2. Create virtual environment and install dependencies
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY

# 3. Ingest eCFR Title 29 regulatory text & build vector index
python src/ingest.py
python -m src.retriever --index

# 4. Run FastAPI server & verification suite
python -m uvicorn src.api:app --reload --port 8000
python -m pytest tests/ -v
python scripts/run_eval.py --sleep 6
```

---

## 5. Development Roadmap

- [x] Phase 1 — Foundation: Define OSHA 29 CFR 1910/1904 scope, draft problem statement, and initialize repository architecture.
- [x] Phase 2 — Data Pipeline: Ingest official eCFR/OSHA texts and build section-aware metadata chunker.
- [x] Phase 3 — Retrieval & API: Implement hybrid search, citation-enforced FastAPI endpoints, and out-of-scope refusal logic.
- [ ] Phase 4 - Evaluation (in progress): Retrieval recall@5 is 94% (47/50) on a 50-question in-scope set (retrieval only). End-to-end evaluation of citation accuracy, refusal rate and latency is in progress.