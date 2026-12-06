import json
import os
import re
from typing import Callable

# Must run before importing src.config / src.generator / src.api because
# ComplianceGenerator() validates GEMINI_API_KEY at module import time.
if not os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY", "").startswith("your_"):
    os.environ["GEMINI_API_KEY"] = "ci-mock-gemini-api-key"

from src.config import CHUNKS_PATH

# Ensure a clean GitHub Actions checkout without data/processed/ can still import src.api
if not CHUNKS_PATH.exists():
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _CI_SAMPLE_CHUNKS = [
        {
            "citation": "29 CFR 1904.39(a)(1)",
            "section_title": "Reporting fatalities, hospitalizations, amputations, and losses of an eye",
            "source_url": "https://www.ecfr.gov/current/title-29/section-1904.39",
            "text": (
                "Within eight (8) hours after the death of any employee as a result of a "
                "work-related incident, you must report the fatality to the Occupational Safety "
                "and Health Administration (OSHA), U.S. Department of Labor."
            ),
        },
        {
            "citation": "29 CFR 1910.147(a)(1)(i)",
            "section_title": "The control of hazardous energy (lockout/tagout)",
            "source_url": "https://www.ecfr.gov/current/title-29/section-1910.147",
            "text": (
                "This standard covers the servicing and maintenance of machines and equipment in "
                "which the unexpected energization or start up of the machines or equipment, or "
                "release of stored energy, could harm employees."
            ),
        },
        {
            "citation": "29 CFR 1910.132(a)",
            "section_title": "General requirements for personal protective equipment",
            "source_url": "https://www.ecfr.gov/current/title-29/section-1910.132",
            "text": (
                "Protective equipment, including personal protective equipment for eyes, face, "
                "head, and extremities, protective clothing, respiratory devices, and protective "
                "shields and barriers, shall be provided, used, and maintained in a sanitary and "
                "reliable condition wherever it is necessary by reason of hazards."
            ),
        },
    ]
    CHUNKS_PATH.write_text(
        "\n".join(json.dumps(c) for c in _CI_SAMPLE_CHUNKS) + "\n",
        encoding="utf-8",
    )

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import app, retriever
from src.generator import ComplianceGenerator, REFUSAL_MESSAGE


def _wrap_gemini_json(payload_obj: dict) -> dict:
    """Wrap a structured JSON object in the Gemini generateContent response envelope."""
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": json.dumps(payload_obj)}
                    ]
                }
            }
        ]
    }


def _default_grounded_gemini_response(prompt_text: str) -> dict:
    """Extract SOURCE 1 from the prompt context and return a valid grounded payload."""
    match = re.search(
        r"--- SOURCE 1 ---\n"
        r"Citation:\s*(.+?)\n"
        r"Section Title:\s*(.+?)\n"
        r"Source URL:\s*(.+?)\n"
        r"Text:\s*(.+?)(?=\n\n--- SOURCE \d+ ---|\n\nUSER QUESTION:)",
        prompt_text,
        flags=re.DOTALL,
    )
    if not match:
        return _wrap_gemini_json(
            {"is_answered": False, "answer": REFUSAL_MESSAGE, "citations": []}
        )

    citation = match.group(1).strip()
    source_text = match.group(4).strip()
    verbatim_quote = source_text[: min(120, len(source_text))].strip()

    return _wrap_gemini_json(
        {
            "is_answered": True,
            "answer": f"Under {citation}, employers must follow the specified OSHA requirement.",
            "citations": [{"source_id": 1, "quote": verbatim_quote}],
        }
    )


@pytest.fixture
def set_gemini_mock(monkeypatch):
    """Patch httpx.Client.post for Gemini endpoints while allowing TestClient ASGI calls."""
    handler: dict[str, Callable[[str], dict]] = {
        "generate": _default_grounded_gemini_response
    }

    embedding_dim = (
        len(retriever.embeddings[0])
        if getattr(retriever, "embeddings", None) is not None and len(retriever.embeddings) > 0
        else 768
    )

    original_post = httpx.Client.post

    def _fake_post(self, url, *args, **kwargs) -> httpx.Response:
        url_str = str(url)

        # Let FastAPI TestClient's internal ASGI requests pass through normally
        if url_str.startswith("/") or url_str.startswith("http://testserver"):
            return original_post(self, url, *args, **kwargs)

        request = httpx.Request("POST", url_str)
        body = kwargs.get("json") or {}

        if ":embedContent" in url_str:
            vec = [0.0] * embedding_dim
            if getattr(retriever, "embeddings", None):
                parts = body.get("content", {}).get("parts", [])
                query_text = parts[0].get("text", "") if parts else ""
                bm25_hits = retriever.bm25.search(query_text, top_n=1)
                if bm25_hits:
                    vec = retriever.embeddings[bm25_hits[0][0]]
            return httpx.Response(
                200,
                json={"embedding": {"values": vec}},
                request=request,
            )

        if ":generateContent" in url_str:
            prompt_text = ""
            contents = body.get("contents", [])
            if contents and contents[0].get("parts"):
                prompt_text = contents[0]["parts"][0].get("text", "")
            return httpx.Response(
                200,
                json=handler["generate"](prompt_text),
                request=request,
            )

        raise AssertionError(f"Unexpected external POST URL in CI test: {url_str}")

    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    def _override(fn: Callable[[str], dict]) -> None:
        handler["generate"] = fn

    return _override


@pytest.fixture(autouse=True)
def _activate_default_mock(set_gemini_mock):
    """Ensure every test runs with the offline Gemini mock active by default."""
    return set_gemini_mock


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["indexed_chunks"] >= 1


def test_grounded_query_returns_verified_citations():
    resp = client.post(
        "/query",
        json={
            "question": "Within how many hours must an employer report a work-related fatality to OSHA?",
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["is_answered"] is True
    assert len(data["citations"]) >= 1
    assert data["latency_ms"] >= 0

    first_citation = data["citations"][0]
    assert first_citation["citation"] in data["answer"]
    assert len(first_citation["quote"]) > 0
    assert first_citation["source_url"].startswith("https://")


def test_hallucinated_cfr_is_rejected(set_gemini_mock):
    set_gemini_mock(
        lambda _prompt: _wrap_gemini_json(
            {
                "is_answered": True,
                "answer": "Per 29 CFR 1999.999(z), employers have 72 hours to report.",
                "citations": [{"source_id": 1, "quote": "employer"}],
            }
        )
    )

    resp = client.post(
        "/query",
        json={"question": "Within how many hours must an employer report a fatality?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_answered"] is False
    assert data["answer"] == REFUSAL_MESSAGE
    assert data["citations"] == []


def test_altered_quote_is_rejected(set_gemini_mock):
    set_gemini_mock(
        lambda _prompt: _wrap_gemini_json(
            {
                "is_answered": True,
                "answer": "Employers must report fatalities promptly.",
                "citations": [
                    {
                        "source_id": 1,
                        "quote": "This fabricated sentence does not appear verbatim in the source.",
                    }
                ],
            }
        )
    )

    resp = client.post(
        "/query",
        json={"question": "Within how many hours must an employer report a fatality?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_answered"] is False
    assert data["answer"] == REFUSAL_MESSAGE
    assert data["citations"] == []


def test_out_of_scope_query_refuses(set_gemini_mock):
    set_gemini_mock(
        lambda _prompt: _wrap_gemini_json(
            {
                "is_answered": False,
                "answer": REFUSAL_MESSAGE,
                "citations": [],
            }
        )
    )

    resp = client.post(
        "/query",
        json={"question": "What are the FAA rest requirements for commercial airline pilots?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_answered"] is False
    assert data["answer"] == REFUSAL_MESSAGE
    assert data["citations"] == []


def test_generator_normalizes_smart_quotes_and_section_symbols(set_gemini_mock):
    synthetic_chunks = [
        {
            "citation": "29 CFR 1904.39(a)(1)",
            "section_title": "Reporting fatalities, hospitalizations, amputations, and losses of an eye",
            "source_url": "https://www.ecfr.gov/current/title-29/section-1904.39",
            "text": "Within eight (8) hours after the death of any employee as a result of a work-related incident, you must report the fatality.",
        }
    ]

    set_gemini_mock(
        lambda _prompt: _wrap_gemini_json(
            {
                "is_answered": True,
                "answer": "Under 29 CFR § 1904.39(a)(1), fatalities must be reported within 8 hours.",
                "citations": [
                    {
                        "source_id": 1,
                        "quote": "Within eight (8) hours after the death of any employee",
                    }
                ],
            }
        )
    )

    gen = ComplianceGenerator()
    result = gen.generate("When must a fatality be reported?", synthetic_chunks)

    assert result.is_answered is True
    assert len(result.citations) == 1
    assert result.citations[0].citation == "29 CFR 1904.39(a)(1)"