import json
import random
import sys
import time
import httpx
from pydantic import BaseModel, Field

from src.config import GEMINI_API_KEY, GENERATION_MODEL
from src.retriever import HybridRetriever


class CitationItem(BaseModel):
    citation: str = Field(..., description="Exact CFR citation, e.g., 29 CFR 1904.39(a)(1)")
    section_title: str = Field(..., description="Official section heading")
    quote: str = Field(..., description="Verbatim supporting excerpt from the retrieved text")
    source_url: str = Field(..., description="Official eCFR URL")


class ComplianceResponse(BaseModel):
    question: str
    is_answered: bool
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)


REFUSAL_MESSAGE = (
    "I cannot answer this question because the indexed OSHA regulatory database "
    "(29 CFR 1910.132, 1910.147, 1910.178, and 29 CFR Part 1904) does not contain "
    "verified provisions addressing this topic."
)

SYSTEM_PROMPT = """You are SafetyGuard, an audit-grade OSHA workplace compliance assistant.
Answer the user's question using ONLY the provided regulatory context excerpts.

Rules:
1. Never rely on outside legal knowledge or assumptions.
2. If the provided excerpts do not explicitly answer the question, set `is_answered` to false, set `answer` to the exact refusal message, and return an empty `citations` list.
3. When answering, cite the exact `citation` string (e.g., `29 CFR 1904.39(a)(1)`) inline and include the corresponding `citation`, `section_title`, verbatim `quote`, and `source_url` in `citations`.
4. Do not alter or invent CFR numbers."""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_answered": {"type": "BOOLEAN"},
        "answer": {"type": "STRING"},
        "citations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "citation": {"type": "STRING"},
                    "section_title": {"type": "STRING"},
                    "quote": {"type": "STRING"},
                    "source_url": {"type": "STRING"},
                },
                "required": ["citation", "section_title", "quote", "source_url"],
            },
        },
    },
    "required": ["is_answered", "answer", "citations"],
}

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class ComplianceGenerator:
    def __init__(self) -> None:
        if not GEMINI_API_KEY or GEMINI_API_KEY.startswith("your_"):
            raise RuntimeError("Set a valid GEMINI_API_KEY in .env before running generation.")
        self.url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GENERATION_MODEL}:generateContent"
        )
        self.headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        }

    def _post_with_retry(self, payload: dict, max_attempts: int = 4) -> dict:
        last_exc: Exception | None = None
        with httpx.Client(timeout=45.0) as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = client.post(self.url, headers=self.headers, json=payload)
                    if resp.status_code in TRANSIENT_STATUS_CODES and attempt < max_attempts:
                        backoff = (2 ** attempt) + random.uniform(0.2, 1.0)
                        time.sleep(backoff)
                        continue
                    resp.raise_for_status()
                    return resp.json()
                except httpx.RequestError as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        time.sleep((2 ** attempt) + random.uniform(0.2, 1.0))
                        continue
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Gemini API request failed after retries.")

    def generate(self, question: str, retrieved_chunks: list[dict]) -> ComplianceResponse:
        if not retrieved_chunks:
            return ComplianceResponse(
                question=question,
                is_answered=False,
                answer=REFUSAL_MESSAGE,
                citations=[],
            )

        allowed_citations = {c["citation"]: c for c in retrieved_chunks}
        context_blocks = "\n\n".join(
            f"--- SOURCE {i} ---\n"
            f"Citation: {c['citation']}\n"
            f"Section Title: {c['section_title']}\n"
            f"Source URL: {c['source_url']}\n"
            f"Text: {c['text']}"
            for i, c in enumerate(retrieved_chunks, start=1)
        )

        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"REGULATORY CONTEXT:\n{context_blocks}\n\n"
                                f"USER QUESTION:\n{question}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
            },
        }

        data = self._post_with_retry(payload)
        raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_json)

        # Verify every cited CFR exists in the retrieved context
        verified_citations: list[CitationItem] = []
        for item in parsed.get("citations", []):
            cit = item.get("citation", "").strip()
            if cit in allowed_citations:
                src = allowed_citations[cit]
                verified_citations.append(
                    CitationItem(
                        citation=cit,
                        section_title=src["section_title"],
                        quote=item.get("quote", "").strip(),
                        source_url=src["source_url"],
                    )
                )

        if not parsed.get("is_answered") or not verified_citations:
            return ComplianceResponse(
                question=question,
                is_answered=False,
                answer=REFUSAL_MESSAGE,
                citations=[],
            )

        return ComplianceResponse(
            question=question,
            is_answered=True,
            answer=parsed["answer"].strip(),
            citations=verified_citations,
        )


if __name__ == "__main__":
    query = (
        " ".join(sys.argv[1:])
        or "Within how many hours must an employer report a work-related fatality to OSHA?"
    )
    retriever = HybridRetriever()
    generator = ComplianceGenerator()

    chunks = retriever.retrieve(query)
    result = generator.generate(query, chunks)
    print(result.model_dump_json(indent=2))