#!/usr/bin/env python3
"""Validate tests/data/in_scope.json against data/processed/osha_chunks.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
import sys

CHUNKS_PATH = Path("data/processed/osha_chunks.jsonl")
TESTSET_PATH = Path("tests/data/in_scope.json")

REQUIRED_CHUNK_FIELDS = ("citation", "text", "is_continuation")
REQUIRED_ITEM_FIELDS = ("question", "expected_citation", "expected_keywords")


def fail(reason: str) -> None:
    print(f"ERROR: {reason}")
    sys.exit(1)


def load_chunks(path: Path) -> dict[str, str]:
    if not path.is_file():
        fail(f"Chunks file not found: {path}")

    texts_by_citation: dict[str, list[str]] = {}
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
            is_continuation = record["is_continuation"]

            if not isinstance(citation, str) or not citation.strip():
                fail(f"Invalid 'citation' in {path} at line {line_num}: must be a non-empty string")
            if not isinstance(text, str):
                fail(f"Invalid 'text' in {path} at line {line_num}: must be a string")
            if not isinstance(is_continuation, bool):
                fail(f"Invalid 'is_continuation' in {path} at line {line_num}: must be a boolean")

            texts_by_citation.setdefault(citation, []).append(text)

    if not texts_by_citation:
        fail(f"Chunks file is empty: {path}")

    return {citation: "\n".join(parts) for citation, parts in texts_by_citation.items()}


def validate_testset(path: Path, chunks_by_citation: dict[str, str]) -> int:
    if not path.is_file():
        fail(f"Testset file not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail(f"Invalid JSON in {path}: {exc}")

    if not isinstance(data, list):
        fail(f"Expected top-level JSON array in {path}")

    seen_questions: dict[str, int] = {}

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            fail(f"Item {idx} in {path} is not a JSON object")

        for field in REQUIRED_ITEM_FIELDS:
            if field not in item or item[field] is None:
                fail(f"Item {idx} in {path} is missing required field '{field}'")

        question = item["question"]
        expected_citation = item["expected_citation"]
        expected_keywords = item["expected_keywords"]

        if not isinstance(question, str) or not question.strip():
            fail(f"Item {idx} in {path} is missing a valid non-empty 'question'")
        if not isinstance(expected_citation, str) or not expected_citation.strip():
            fail(f"Item {idx} in {path} is missing a valid non-empty 'expected_citation'")
        if not isinstance(expected_keywords, list) or len(expected_keywords) == 0:
            fail(f"Item {idx} in {path} is missing a non-empty list for 'expected_keywords'")

        norm_question = question.strip().casefold()
        if norm_question in seen_questions:
            first_idx = seen_questions[norm_question]
            fail(f"Duplicate question at item {idx} (duplicates item {first_idx}): {question!r}")
        seen_questions[norm_question] = idx

        if expected_citation not in chunks_by_citation:
            fail(
                f"Item {idx} expected_citation {expected_citation!r} not found in {CHUNKS_PATH}"
            )

        chunk_text_lower = chunks_by_citation[expected_citation].casefold()
        for kw in expected_keywords:
            if not isinstance(kw, str) or not kw.strip():
                fail(f"Item {idx} in {path} contains an empty or non-string keyword")
            if kw.casefold() not in chunk_text_lower:
                fail(
                    f"Item {idx} keyword {kw!r} (case-insensitive) not found in text for "
                    f"citation {expected_citation!r}"
                )

    return len(data)


def main() -> None:
    chunks_by_citation = load_chunks(CHUNKS_PATH)
    count = validate_testset(TESTSET_PATH, chunks_by_citation)
    print(f"OK: {count} items valid")


if __name__ == "__main__":
    main()