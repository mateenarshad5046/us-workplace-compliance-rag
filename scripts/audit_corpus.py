from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse


INPUT_PATH = Path("data/processed/osha_chunks.jsonl")
OUTPUT_PATH = Path("docs/DATA_AUDIT.md")


def load_chunks(path: Path) -> list[dict]:
    chunks: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
    return chunks


def percentile_95(values: list[int]) -> float | int:
    if not values:
        return 0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    # Linear interpolation equivalent to numpy's default method="linear"
    idx = 0.95 * (n - 1)
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return sorted_vals[lower]
    fraction = idx - lower
    return sorted_vals[lower] + fraction * (sorted_vals[upper] - sorted_vals[lower])


def extract_url_prefix(url: str) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        path = parsed.path
        if "/" in path:
            base_path = path.rsplit("/", 1)[0]
            return f"{parsed.scheme}://{parsed.netloc}{base_path}/"
        return f"{parsed.scheme}://{parsed.netloc}/"
    if "/" in url:
        return url.rsplit("/", 1)[0] + "/"
    return url


def format_number(val: float | int) -> str:
    if isinstance(val, float) and not val.is_integer():
        return f"{val:.1f}"
    return str(int(val))


def build_report(chunks: list[dict]) -> str:
    total_chunks = len(chunks)

    # 1. Chunks per section (sorted)
    section_counts: Counter[str] = Counter()
    section_titles: dict[str, str] = {}
    for c in chunks:
        sec = str(c.get("section", "")).strip() or "(missing)"
        section_counts[sec] += 1
        title = str(c.get("section_title", "")).strip()
        if sec not in section_titles and title:
            section_titles[sec] = title

    sorted_sections = sorted(section_counts.keys())

    # 2. Continuation chunks and unique citations
    continuation_count = sum(1 for c in chunks if c.get("is_continuation") is True)
    citations = [str(c.get("citation", "")).strip() for c in chunks]
    unique_citations = len(set(citations))

    # 3. Text length in characters: min, median, 95th percentile, max
    lengths = [len(str(c.get("text", ""))) for c in chunks]
    if lengths:
        min_len = min(lengths)
        median_len = statistics.median(lengths)
        p95_len = percentile_95(lengths)
        max_len = max(lengths)
    else:
        min_len = median_len = p95_len = max_len = 0

    # 4. Chunks < 60 chars and > 3000 chars
    short_citations = [
        str(c.get("citation", "")).strip()
        for c in chunks
        if len(str(c.get("text", ""))) < 60
    ]
    long_citations = [
        str(c.get("citation", "")).strip()
        for c in chunks
        if len(str(c.get("text", ""))) > 3000
    ]

    # 5. Citations appearing more than once, and first 10 of them
    citation_counts = Counter(citations)
    duplicate_citations_in_order: list[str] = []
    seen_duplicates: set[str] = set()
    for cit in citations:
        if citation_counts[cit] > 1 and cit not in seen_duplicates:
            seen_duplicates.add(cit)
            duplicate_citations_in_order.append(cit)
    duplicate_citation_count = len(duplicate_citations_in_order)
    first_10_duplicates = duplicate_citations_in_order[:10]

    # 6. effective_date value(s) and distinct source URL prefixes
    effective_dates = sorted(
        {str(c.get("effective_date", "")).strip() for c in chunks if str(c.get("effective_date", "")).strip()}
    )
    url_prefixes = sorted(
        {extract_url_prefix(str(c.get("source_url", "")).strip()) for c in chunks if str(c.get("source_url", "")).strip()}
    )

    lines: list[str] = []
    lines.append("# OSHA Corpus Data Audit")
    lines.append("")

    # Section 1: Corpus Overview & Section Breakdown
    lines.append("## 1. Corpus Overview and Chunks per Section")
    lines.append("")
    lines.append(f"- **Total chunks:** {total_chunks}")
    lines.append("")
    lines.append("| Section | Section Title | Chunks |")
    lines.append("| :--- | :--- | ---: |")
    for sec in sorted_sections:
        title = section_titles.get(sec, "")
        lines.append(f"| {sec} | {title} | {section_counts[sec]} |")
    lines.append(f"| **Total** | | **{total_chunks}** |")
    lines.append("")

    # Section 2: Continuation Chunks & Unique Citations
    lines.append("## 2. Continuation Chunks and Unique Citations")
    lines.append("")
    lines.append(f"- **Continuation chunks (`is_continuation: true`):** {continuation_count}")
    lines.append(f"- **Unique citations:** {unique_citations}")
    lines.append("")

    # Section 3: Text Length Distribution
    lines.append("## 3. Text Length Distribution (Characters)")
    lines.append("")
    lines.append("| Metric | Characters |")
    lines.append("| :--- | ---: |")
    lines.append(f"| Min | {format_number(min_len)} |")
    lines.append(f"| Median | {format_number(median_len)} |")
    lines.append(f"| 95th percentile | {format_number(p95_len)} |")
    lines.append(f"| Max | {format_number(max_len)} |")
    lines.append("")

    # Section 4: Extreme Chunk Lengths
    lines.append("## 4. Extreme Chunk Lengths")
    lines.append("")
    lines.append(f"- **Chunks shorter than 60 characters:** {len(short_citations)}")
    if short_citations:
        for cit in short_citations:
            lines.append(f"  - `{cit}`")
    else:
        lines.append("  - None")
    lines.append(f"- **Chunks longer than 3000 characters:** {len(long_citations)}")
    if long_citations:
        for cit in long_citations:
            lines.append(f"  - `{cit}`")
    else:
        lines.append("  - None")
    lines.append("")

    # Section 5: Repeated Citations
    lines.append("## 5. Repeated Citations")
    lines.append("")
    lines.append(f"- **Citations appearing more than once:** {duplicate_citation_count}")
    if first_10_duplicates:
        lines.append("- **First 10 repeated citations:**")
        for cit in first_10_duplicates:
            lines.append(f"  - `{cit}` ({citation_counts[cit]} chunks)")
    else:
        lines.append("- **First 10 repeated citations:** None")
    lines.append("")

    # Section 6: Effective Dates & Source URL Prefixes
    lines.append("## 6. Effective Dates and Source URL Prefixes")
    lines.append("")
    if effective_dates:
        lines.append(f"- **Effective date(s):** {', '.join(f'`{d}`' for d in effective_dates)}")
    else:
        lines.append("- **Effective date(s):** None")
    lines.append("- **Distinct source URL prefixes:**")
    if url_prefixes:
        for prefix in url_prefixes:
            lines.append(f"  - `{prefix}`")
    else:
        lines.append("  - None")
    lines.append("")

    # Section 7: How the corpus was built
    lines.append("## 7. How the corpus was built")
    lines.append("")
    lines.append("- **Source:** eCFR (ecfr.gov)")
    lines.append("- **Standards covered:** 29 CFR 1910.132, 1910.147, 1910.178 and Part 1904")
    lines.append("- **Granularity:** Paragraph-level chunks")
    lines.append("")

    # Section 8: Known issues (derived strictly from computed numbers)
    lines.append("## 8. Known issues")
    lines.append("")
    issues: list[str] = []
    if len(short_citations) > 0:
        noun = "chunk" if len(short_citations) == 1 else "chunks"
        issues.append(f"- {len(short_citations)} {noun} under 60 characters may lack context.")
    if len(long_citations) > 0:
        noun = "chunk" if len(long_citations) == 1 else "chunks"
        issues.append(f"- {len(long_citations)} {noun} over 3000 characters may exceed typical embedding or retrieval window sizes.")
    if duplicate_citation_count > 0:
        noun = "citation appears" if duplicate_citation_count == 1 else "citations appear"
        issues.append(
            f"- {duplicate_citation_count} {noun} more than once across {total_chunks} total chunks "
            f"({unique_citations} unique citations), including {continuation_count} continuation chunks."
        )
    if len(effective_dates) > 1:
        issues.append(f"- Multiple `effective_date` values ({len(effective_dates)}) are present across the corpus.")
    if not issues:
        issues.append("- No structural anomalies detected based on the audited thresholds.")
    lines.extend(issues)
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    chunks = load_chunks(INPUT_PATH)
    report = build_report(chunks)

    print(report)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()