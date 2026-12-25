#!/usr/bin/env python3
"""Validate tests/data/in_scope.json and tests/data/out_of_scope.json against osha_chunks.jsonl."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "osha_chunks.jsonl"
IN_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "in_scope.json"
OUT_OF_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "out_of_scope.json"

REQUIRED_CHUNK_FIELDS = ("citation", "text")
REQUIRED_IN_SCOPE_FIELDS = ("question", "expected_citation", "expected_keywords")


def fail(reason: str) -> None:
    print(f"ERROR: {reason}")
    sys.exit(1)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def extract_section(citation: str, explicit_section: str | None = None) -> str:
    if isinstance(explicit_section, str) and explicit_section.strip():
        return explicit_section.strip()
    match = re.search(r"\b(\d+\.\d+)\b", citation)
    return match.group(1) if match else citation.strip()


def load_chunks(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    if not path.is_file():
        fail(f"Chunks file not found: {path}")

    texts_by_citation: dict[str, list[str]] = {}
    section_by_citation: dict[str, str] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON in {path} at line {line_num}: {exc}")

            if not isinstance(record, dict):
                fail(f"Expected JSON object in {path} at line {line_num}")

            for field in REQUIRED_CHUNK_FIELDS:
                if field not in record or record[field] is None:
                    fail(f"Missing required field '{field}' in {path} at line {line_num}")

            citation = record["citation"]
            text = record["text"]

            if not isinstance(citation, str) or not citation.strip():
                fail(f"Invalid 'citation' in {path} at line {line_num}: must be a non-empty string")
            if not isinstance(text, str) or not text.strip():
                fail(f"Invalid 'text' in {path} at line {line_num}: must be a non-empty string")

            if "is_continuation" in record and record["is_continuation"] is not None:
                if not isinstance(record["is_continuation"], bool):
                    fail(
                        f"Invalid 'is_continuation' in {path} at line {line_num}: must be a boolean"
                    )

            clean_citation = citation.strip()
            texts_by_citation.setdefault(clean_citation, []).append(text)
            if clean_citation not in section_by_citation:
                section_by_citation[clean_citation] = extract_section(
                    clean_citation, record.get("section")
                )

    if not texts_by_citation:
        fail(f"Chunks file is empty: {path}")

    combined_texts = {
        citation: normalize_ws(" ".join(parts))
        for citation, parts in texts_by_citation.items()
    }
    return combined_texts, section_by_citation


def load_json_list(path: Path) -> list:
    if not path.is_file():
        fail(f"Testset file not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON in {path}: {exc}")

    if not isinstance(data, list):
        fail(f"Expected top-level JSON array in {path}")
    if len(data) == 0:
        fail(f"Testset file is empty: {path}")

    return data


def validate_all() -> None:
    chunks_by_citation, section_by_citation = load_chunks(CHUNKS_PATH)
    in_scope_items = load_json_list(IN_SCOPE_PATH)
    out_of_scope_items = load_json_list(OUT_OF_SCOPE_PATH)

    seen_questions: dict[str, str] = {}
    section_counts: Counter[str] = Counter()

    for idx, item in enumerate(in_scope_items):
        if not isinstance(item, dict):
            fail(f"in_scope.json item {idx} is not a JSON object")

        for field in REQUIRED_IN_SCOPE_FIELDS:
            if field not in item or item[field] is None:
                fail(f"in_scope.json item {idx} is missing required field '{field}'")

        question = item["question"]
        expected_citation = item["expected_citation"]
        expected_keywords = item["expected_keywords"]

        if not isinstance(question, str) or not question.strip():
            fail(f"in_scope.json item {idx} has an empty or non-string 'question'")
        if not isinstance(expected_citation, str) or not expected_citation.strip():
            fail(f"in_scope.json item {idx} has an empty or non-string 'expected_citation'")
        if not isinstance(expected_keywords, list) or len(expected_keywords) == 0:
            fail(f"in_scope.json item {idx} must have a non-empty list for 'expected_keywords'")

        norm_q = normalize_ws(question)
        if norm_q in seen_questions:
            fail(
                f"Duplicate question at in_scope.json[{idx}] "
                f"(already seen at {seen_questions[norm_q]}): {question!r}"
            )
        seen_questions[norm_q] = f"in_scope.json[{idx}]"

        if expected_citation not in chunks_by_citation:
            fail(
                f"in_scope.json item {idx} expected_citation {expected_citation!r} "
                f"does not match any exact citation in {CHUNKS_PATH.name}"
            )

        norm_chunk_text = chunks_by_citation[expected_citation]
        for kw_idx, kw in enumerate(expected_keywords):
            if not isinstance(kw, str) or not kw.strip():
                fail(
                    f"in_scope.json item {idx} keyword[{kw_idx}] is empty or not a string"
                )
            norm_kw = normalize_ws(kw)
            if norm_kw not in norm_chunk_text:
                fail(
                    f"in_scope.json item {idx} keyword {kw!r} (case-insensitive, "
                    f"whitespace-normalized) not found in text for citation {expected_citation!r}"
                )

        section_counts[section_by_citation[expected_citation]] += 1

    for idx, item in enumerate(out_of_scope_items):
        if isinstance(item, str):
            question = item
        elif isinstance(item, dict):
            if "question" not in item or item["question"] is None:
                fail(f"out_of_scope.json item {idx} is missing required field 'question'")
            question = item["question"]
        else:
            fail(f"out_of_scope.json item {idx} must be a JSON object or string")

        if not isinstance(question, str) or not question.strip():
            fail(f"out_of_scope.json item {idx} has an empty or non-string 'question'")

        norm_q = normalize_ws(question)
        if norm_q in seen_questions:
            fail(
                f"Duplicate question at out_of_scope.json[{idx}] "
                f"(already seen at {seen_questions[norm_q]}): {question!r}"
            )
        seen_questions[norm_q] = f"out_of_scope.json[{idx}]"

    print(f"OK: {len(in_scope_items)} in-scope, {len(out_of_scope_items)} out-of-scope items valid")
    print("In-scope items per section:")
    for section, count in sorted(section_counts.items()):
        print(f"  {section}: {count}")


if __name__ == "__main__":
    validate_all()
    