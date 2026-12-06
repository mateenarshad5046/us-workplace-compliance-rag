import json
import pytest
import src.generator as gen_mod
from src.generator import ComplianceGenerator, REFUSAL_MESSAGE


SAMPLE_CHUNKS = [
    {
        "citation": "29 CFR 1904.39(a)(1)",
        "section_title": "Reporting fatalities, hospitalizations, amputations, and losses of an eye",
        "source_url": "https://www.ecfr.gov/current/title-29/section-1904.39",
        "text": (
            "Within eight (8) hours after the death of any employee as a result of a "
            "work-related incident, you must report the \u201cfatality\u201d to OSHA."
        ),
    },
    {
        # Duplicate citation string with different chunk text to verify source_id indexing
        "citation": "29 CFR 1904.39(a)(1)",
        "section_title": "Reporting fatalities, hospitalizations, amputations, and losses of an eye",
        "source_url": "https://www.ecfr.gov/current/title-29/section-1904.39",
        "text": "You must report the fatality using the OSHA toll-free central telephone number.",
    },
]


def _fake_gemini_payload(response_obj: dict) -> dict:
    return {
        "candidates": [
            {"content": {"parts": [{"text": json.dumps(response_obj)}]}}
        ]
    }


@pytest.fixture
def make_generator(monkeypatch):
    monkeypatch.setattr(gen_mod, "GEMINI_API_KEY", "test-key")

    def _factory(fake_model_output: dict) -> ComplianceGenerator:
        generator = ComplianceGenerator()
        monkeypatch.setattr(
            generator,
            "_post_with_retry",
            lambda payload: _fake_gemini_payload(fake_model_output),
        )
        return generator

    return _factory


def test_valid_quote_passes_with_normalized_whitespace_and_curly_quotes(make_generator):
    generator = make_generator(
        {
            "is_answered": True,
            "answer": (
                "Under 29 CFR 1904.39(a)(1), employers must report a work-related "
                "fatality within 8 hours via OSHA's toll-free number."
            ),
            "citations": [
                {
                    "source_id": 1,
                    "quote": 'Within eight (8) hours after   the death of any employee as a result of a work-related incident, you must report the "fatality" to OSHA.',
                },
                {
                    "source_id": 2,
                    "quote": "You must report the fatality using the OSHA toll-free central telephone number.",
                },
            ],
        }
    )

    result = generator.generate("When must a fatality be reported?", SAMPLE_CHUNKS)

    assert result.is_answered is True
    assert len(result.citations) == 2
    assert result.citations[0].citation == "29 CFR 1904.39(a)(1)"
    assert result.citations[0].source_url == SAMPLE_CHUNKS[0]["source_url"]
    assert "toll-free" in result.citations[1].quote


def test_fabricated_quote_dropped_and_causes_refusal(make_generator):
    generator = make_generator(
        {
            "is_answered": True,
            "answer": "Under 29 CFR 1904.39(a)(1), employers have 72 hours to report.",
            "citations": [
                {
                    "source_id": 1,
                    "quote": "Employers must report any fatality within seventy-two (72) hours.",
                }
            ],
        }
    )

    result = generator.generate("When must a fatality be reported?", SAMPLE_CHUNKS)

    assert result.is_answered is False
    assert result.answer == REFUSAL_MESSAGE
    assert result.citations == []


def test_unretrieved_cfr_in_answer_causes_refusal(make_generator):
    generator = make_generator(
        {
            "is_answered": True,
            "answer": (
                "Under 29 CFR 1904.39(a)(1) and 29 CFR 1910.999, report within 8 hours."
            ),
            "citations": [
                {
                    "source_id": 1,
                    "quote": "Within eight (8) hours after the death of any employee",
                }
            ],
        }
    )

    result = generator.generate("When must a fatality be reported?", SAMPLE_CHUNKS)

    assert result.is_answered is False
    assert result.answer == REFUSAL_MESSAGE
    assert result.citations == []