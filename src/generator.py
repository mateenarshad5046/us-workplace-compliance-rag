import json
import random
import re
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
    refusal_reason: str | None = None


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
                    "source_id": {"type": "INTEGER"},
                    "quote": {"type": "STRING"},
                },
                "required": ["source_id", "quote"],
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
                refusal_reason="no_chunks",
            )

        quote_translation = str.maketrans({
            "\u2018": "'",
            "\u2019": "'",
            "\u201a": "'",
            "\u201b": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u201e": '"',
            "\u201f": '"',
        })

        def _norm_quote(text: str) -> str:
            return re.sub(r"\s+", " ", text.translate(quote_translation)).strip()

        def _norm_cfr(ref: str) -> str:
            return re.sub(r"\s+", " ", ref.replace("§", " ")).strip()

        def _extract_cfr_tokens(text: str) -> set[str]:
            tokens: set[str] = set()
            for m in full_cfr_pattern.finditer(text):
                tokens.add(_norm_cfr(m.group(0)).lower())
            for m in bare_section_pattern.finditer(text):
                tokens.add(m.group(1).lower())
            return tokens

        full_cfr_pattern = re.compile(
            r"\b(\d+)\s+C\.?F\.?R\.?\s+(?:Part\s+|§+\s*)?(\d+(?:\.\d+)?(?:\([A-Za-z0-9]+\))*)",
            re.IGNORECASE,
        )
        bare_section_pattern = re.compile(
            r"(?:§+\s*|sections?\s+|parts?\s+)(\d+(?:\.\d+)?(?:\([A-Za-z0-9]+\))*)",
            re.IGNORECASE,
        )

        chunks_by_id: dict[int, dict] = {
            i: c for i, c in enumerate(retrieved_chunks, start=1)
        }

        allowed_full_cfrs: set[str] = set()
        allowed_section_tokens: set[str] = set()
        for c in retrieved_chunks:
            citation_norm = _norm_cfr(c["citation"]).lower()
            allowed_full_cfrs.add(citation_norm)
            allowed_section_tokens.update(_extract_cfr_tokens(c["citation"]))
            allowed_section_tokens.update(_extract_cfr_tokens(c["text"]))
            for m in full_cfr_pattern.finditer(c["citation"]):
                allowed_section_tokens.add(m.group(2).lower())
            for m in full_cfr_pattern.finditer(c["text"]):
                allowed_section_tokens.add(m.group(2).lower())

        context_blocks = "\n\n".join(
            f"--- SOURCE {i} ---\n"
            f"Citation: {c['citation']}\n"
            f"Section Title: {c['section_title']}\n"
            f"Source URL: {c['source_url']}\n"
            f"Text: {c['text']}"
            for i, c in chunks_by_id.items()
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

        answer_text = (parsed.get("answer") or "").strip()
        if not parsed.get("is_answered") or not answer_text:
            return ComplianceResponse(
                question=question,
                is_answered=False,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refusal_reason="model_declined",
            )

        # Refuse if the answer mentions any CFR reference not present in retrieved chunks
        for m in full_cfr_pattern.finditer(answer_text):
            raw_ref = m.group(0)
            norm_ref = _norm_cfr(raw_ref).lower()
            sec_num = m.group(2).lower()
            if norm_ref not in allowed_full_cfrs and sec_num not in allowed_section_tokens:
                return ComplianceResponse(
                    question=question,
                    is_answered=False,
                    answer=REFUSAL_MESSAGE,
                    citations=[],
                    refusal_reason=f"unretrieved_cfr:{_norm_cfr(raw_ref)}",
                )

        # Verify each citation by 1-based source_id and normalized substring quote match
        verified_citations: list[CitationItem] = []
        seen_quotes: set[tuple[int, str]] = set()
        for item in parsed.get("citations", []):
            source_id = item.get("source_id")
            raw_quote = item.get("quote")
            if (
                not isinstance(source_id, int)
                or isinstance(source_id, bool)
                or source_id not in chunks_by_id
                or not isinstance(raw_quote, str)
            ):
                continue

            norm_quote = _norm_quote(raw_quote)
            if not norm_quote or (source_id, norm_quote) in seen_quotes:
                continue

            src = chunks_by_id[source_id]
            if norm_quote not in _norm_quote(src["text"]):
                continue

            seen_quotes.add((source_id, norm_quote))
            verified_citations.append(
                CitationItem(
                    citation=src["citation"],
                    section_title=src["section_title"],
                    quote=raw_quote.strip(),
                    source_url=src["source_url"],
                )
            )

        if not verified_citations:
            return ComplianceResponse(
                question=question,
                is_answered=False,
                answer=REFUSAL_MESSAGE,
                citations=[],
                refusal_reason="no_verified_quotes",
            )

        return ComplianceResponse(
            question=question,
            is_answered=True,
            answer=answer_text,
            citations=verified_citations,
            refusal_reason=None,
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