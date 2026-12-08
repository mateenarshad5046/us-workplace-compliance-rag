import json
from unittest.mock import patch

import pytest

from src.generator import ComplianceGenerator, REFUSAL_MESSAGE


SAMPLE_CHUNKS = [
    {
        "citation": "29 CFR 1904.39(a)(1)",
        "section_title": "Reporting fatalities, hospitalizations, amputations, and losses of an eye",
        "source_url": "https://www.ecfr.gov/current/title-29/section-1904.39",
        "text": (
            "Within eight (8) hours after the death of any employee as a result of a "
            "work-related incident, you must report the fatality to the Occupational Safety "
            "and Health Administration (OSHA). For employee access rules, see sections 1904.35 and 1904.40."
        ),
    }
]


def _fake_gemini_payload(is_answered: bool, answer: str, citations: list[dict]) -> dict:
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "is_answered": is_answered,
                                    "answer": answer,
                                    "citations": citations,
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.setattr("src.generator.GEMINI_API_KEY", "test-key")
    return ComplianceGenerator()


def test_refusal_no_chunks(generator):
    resp = generator.generate("What is the fatality reporting window?", [])
    assert resp.is_answered is False
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.citations == []
    assert resp.refusal_reason == "no_chunks"
    assert resp.model_dump()["refusal_reason"] == "no_chunks"


def test_refusal_model_declined(generator):
    fake_resp = _fake_gemini_payload(
        is_answered=False,
        answer=REFUSAL_MESSAGE,
        citations=[],
    )
    with patch.object(generator, "_post_with_retry", return_value=fake_resp):
        resp = generator.generate("Unrelated question?", SAMPLE_CHUNKS)

    assert resp.is_answered is False
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.refusal_reason == "model_declined"
    assert resp.model_dump()["refusal_reason"] == "model_declined"


def test_refusal_unretrieved_cfr(generator):
    fake_resp = _fake_gemini_payload(
        is_answered=True,
        answer="Per 29 CFR 1910.1200(e)(1), employers must maintain a hazard communication program.",
        citations=[
            {
                "source_id": 1,
                "quote": "Within eight (8) hours after the death of any employee",
            }
        ],
    )
    with patch.object(generator, "_post_with_retry", return_value=fake_resp):
        resp = generator.generate("What about HazCom?", SAMPLE_CHUNKS)

    assert resp.is_answered is False
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.refusal_reason == "unretrieved_cfr:29 CFR 1910.1200(e)(1)"
    assert resp.model_dump()["refusal_reason"] == "unretrieved_cfr:29 CFR 1910.1200(e)(1)"


def test_refusal_no_verified_quotes(generator):
    fake_resp = _fake_gemini_payload(
        is_answered=True,
        answer="Under 29 CFR 1904.39(a)(1), fatalities must be reported immediately.",
        citations=[
            {
                "source_id": 1,
                "quote": "This exact quote does not exist in the source chunk.",
            }
        ],
    )
    with patch.object(generator, "_post_with_retry", return_value=fake_resp):
        resp = generator.generate("When do I report a fatality?", SAMPLE_CHUNKS)

    assert resp.is_answered is False
    assert resp.answer == REFUSAL_MESSAGE
    assert resp.refusal_reason == "no_verified_quotes"
    assert resp.model_dump()["refusal_reason"] == "no_verified_quotes"


def test_allows_cfr_mentioned_inside_chunk_text(generator):
    fake_resp = _fake_gemini_payload(
        is_answered=True,
        answer=(
            "Under 29 CFR 1904.39(a)(1), report within 8 hours; "
            "access provisions are cross-referenced under 29 CFR 1904.35."
        ),
        citations=[
            {
                "source_id": 1,
                "quote": "For employee access rules, see sections 1904.35 and 1904.40.",
            }
        ],
    )
    with patch.object(generator, "_post_with_retry", return_value=fake_resp):
        resp = generator.generate("Where are employee access rules referenced?", SAMPLE_CHUNKS)

    assert resp.is_answered is True
    assert resp.refusal_reason is None
    assert "refusal_reason" in resp.model_dump()