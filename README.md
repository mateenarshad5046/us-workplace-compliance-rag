# SafetyGuard RAG — OSHA Workplace Safety Compliance Assistant

An audit-ready Retrieval-Augmented Generation (RAG) system that answers workplace safety and health questions strictly grounded in official **OSHA General Industry Standards (29 CFR Part 1910)** and **Recordkeeping Rules (29 CFR Part 1904)**.

## Problem Statement
Small and mid-sized industrial, warehouse, and manufacturing teams must comply with dense federal OSHA regulations. Manual lookup across hundreds of pages of regulatory text slows down daily floor operations, while relying on ungrounded general-purpose LLMs introduces dangerous hallucination risks. SafetyGuard RAG provides instant, plain-English compliance answers backed by exact regulatory citations.

## Initial Regulatory Scope (MVP)
- **29 CFR 1910.132:** Personal Protective Equipment (PPE)
- **29 CFR 1910.147:** Control of Hazardous Energy (Lockout/Tagout)
- **29 CFR 1910.178:** Powered Industrial Trucks (Forklifts)
- **29 CFR Part 1904:** Recording and Reporting Occupational Injuries and Illnesses

## Core Design Principles
- **Strict Grounding:** Answers are generated exclusively from indexed official OSHA regulatory text.
- **Section-Level Citations:** Every response cites the exact CFR subsection (e.g., `29 CFR 1910.147(c)(4)`) alongside source excerpts.
- **Refusal Guardrail:** Out-of-scope or unsupported queries trigger an explicit refusal rather than a speculative answer.

## Planned Architecture
- **Ingestion & Chunking:** Section-aware parsing of OSHA CFR documents preserving hierarchy and metadata.
- **Retrieval:** Hybrid semantic + keyword search over embedded regulatory chunks.
- **Backend & API:** Python + FastAPI service with structured citation responses.
- **Evaluation:** Benchmark test suite measuring citation accuracy, groundedness, and refusal rate.

## Project Status
- [x] **Day 1:** Defined flagship OSHA scope, drafted problem statement, and initialized repository.
- [ ] **Next:** Collect official 29 CFR 1910 source texts and design metadata-preserving chunking pipeline.
