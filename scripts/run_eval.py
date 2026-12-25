#!/usr/bin/env python3
"""Run retrieval and end-to-end compliance RAG evaluation against test sets."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generator import ComplianceGenerator  # noqa: E402

_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(*args, **kwargs):
    res = _orig_getaddrinfo(*args, **kwargs)
    ipv4 = [r for r in res if r[0] == socket.AF_INET]
    return ipv4 or res


socket.getaddrinfo = _ipv4_getaddrinfo

from src.retriever import HybridRetriever, expand_context  # noqa: E402

IN_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "in_scope.json"
OUT_OF_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "out_of_scope.json"
RESULTS_DIR = ROOT_DIR / "tests" / "results"


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def extract_section(citation: str) -> str:
    match = re.search(r"\b(\d+\.\d+)\b", citation)
    return match.group(1) if match else citation.strip()


def is_citation_lenient_match(returned: str, acceptable: str) -> bool:
    """Check if returned equals acceptable, or one is a prefix of the other cut at '('."""
    ret = returned.strip()
    acc = acceptable.strip()
    if not ret or not acc:
        return False
    if ret == acc:
        return True
    # Returned is parent of acceptable (e.g., '29 CFR 825.110' vs '29 CFR 825.110(a)')
    if acc.startswith(ret) and acc[len(ret) :].lstrip().startswith("("):
        return True
    # Returned is child of acceptable (e.g., '29 CFR 825.110(a)' vs '29 CFR 825.110')
    if ret.startswith(acc) and ret[len(acc) :].lstrip().startswith("("):
        return True
    return False


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def fmt_pct(num: int | float, den: int) -> str:
    if den <= 0:
        return "N/A"
    return (
        f"{(num / den) * 100.0:.1f}% ({num}/{den})"
        if isinstance(num, int)
        else f"{(num / den) * 100.0:.1f}%"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate US Workplace Compliance RAG.")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run retrieval evaluation only without calling ComplianceGenerator.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of questions evaluated per test file.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=4.0,
        help="Seconds to sleep between LLM calls (default: 4).",
    )
    return parser.parse_args()


def load_json(path: Path) -> list[Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finalize_and_report(
    *,
    args: argparse.Namespace,
    timestamp: str,
    output_path: Path,
    in_scope_results: list[dict[str, Any]],
    out_of_scope_results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    latencies_ms: list[float],
    interrupted: bool = False,
) -> None:
    in_scope_retrieved = [r for r in in_scope_results if "recall_at_5" in r]
    recall_hits = sum(1 for r in in_scope_retrieved if r["recall_at_5"])
    in_scope_context = [r for r in in_scope_results if "recall_at_context" in r]
    recall_context_hits = sum(1 for r in in_scope_context if r["recall_at_context"])

    in_scope_llm_ok = [r for r in in_scope_results if r["status"] == "ok"]
    strict_hits = sum(1 for r in in_scope_llm_ok if r["strict_citation_match"])
    lenient_hits = sum(1 for r in in_scope_llm_ok if r["lenient_citation_match"])
    section_hits = sum(1 for r in in_scope_llm_ok if r["section_match"])
    avg_kw_cov = (
        sum(r["keyword_coverage"] for r in in_scope_llm_ok) / len(in_scope_llm_ok)
        if in_scope_llm_ok
        else None
    )
    false_refusals = sum(1 for r in in_scope_llm_ok if not r["is_answered"])

    oos_evaluated = [r for r in out_of_scope_results if r["status"] == "ok"]
    oos_refused = sum(1 for r in oos_evaluated if r.get("refused") is True)

    error_count = sum(
        1 for r in (in_scope_results + out_of_scope_results) if r["status"] == "error"
    )
    p50_ms = percentile(latencies_ms, 50.0)
    p95_ms = percentile(latencies_ms, 95.0)

    summary_rows: list[tuple[str, str]] = [
        ("Retrieval recall@5", fmt_pct(recall_hits, len(in_scope_retrieved))),
        (
            "Retrieval recall@context",
            fmt_pct(recall_context_hits, len(in_scope_context)),
        ),
        (
            "STRICT citation accuracy",
            "N/A (--skip-llm)"
            if args.skip_llm
            else fmt_pct(strict_hits, len(in_scope_llm_ok)),
        ),
        (
            "LENIENT citation accuracy",
            "N/A (--skip-llm)"
            if args.skip_llm
            else fmt_pct(lenient_hits, len(in_scope_llm_ok)),
        ),
        (
            "Section accuracy",
            "N/A (--skip-llm)"
            if args.skip_llm
            else fmt_pct(section_hits, len(in_scope_llm_ok)),
        ),
        (
            "Average keyword coverage",
            "N/A (--skip-llm)"
            if args.skip_llm or avg_kw_cov is None
            else f"{avg_kw_cov * 100.0:.1f}%",
        ),
        (
            "False-refusal rate (in-scope)",
            "N/A (--skip-llm)"
            if args.skip_llm
            else fmt_pct(false_refusals, len(in_scope_llm_ok)),
        ),
        (
            "Refusal rate (out-of-scope)",
            fmt_pct(oos_refused, len(oos_evaluated))
            if oos_evaluated
            else "N/A (--skip-llm)",
        ),
        (
            "Latency p50 / p95",
            "N/A"
            if p50_ms is None or p95_ms is None
            else f"{p50_ms:.1f} ms / {p95_ms:.1f} ms",
        ),
        ("Error count", str(error_count)),
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": timestamp,
        "interrupted": interrupted,
        "config": {
            "skip_llm": args.skip_llm,
            "limit": args.limit,
            "sleep": args.sleep,
        },
        "summary": {
            "retrieval_recall_at_5": (
                round(recall_hits / len(in_scope_retrieved), 4)
                if in_scope_retrieved
                else None
            ),
            "retrieval_recall_at_context": (
                round(recall_context_hits / len(in_scope_context), 4)
                if in_scope_context
                else None
            ),
            "exact_citation_accuracy": (
                round(strict_hits / len(in_scope_llm_ok), 4)
                if in_scope_llm_ok
                else None
            ),
            "strict_citation_accuracy": (
                round(strict_hits / len(in_scope_llm_ok), 4)
                if in_scope_llm_ok
                else None
            ),
            "lenient_citation_accuracy": (
                round(lenient_hits / len(in_scope_llm_ok), 4)
                if in_scope_llm_ok
                else None
            ),
            "section_accuracy": (
                round(section_hits / len(in_scope_llm_ok), 4)
                if in_scope_llm_ok
                else None
            ),
            "avg_keyword_coverage": (
                round(avg_kw_cov, 4) if avg_kw_cov is not None else None
            ),
            "false_refusal_rate_in_scope": (
                round(false_refusals / len(in_scope_llm_ok), 4)
                if in_scope_llm_ok
                else None
            ),
            "refusal_rate_out_of_scope": (
                round(oos_refused / len(oos_evaluated), 4) if oos_evaluated else None
            ),
            "latency_p50_ms": round(p50_ms, 2) if p50_ms is not None else None,
            "latency_p95_ms": round(p95_ms, 2) if p95_ms is not None else None,
            "error_count": error_count,
        },
        "in_scope_results": in_scope_results,
        "out_of_scope_results": out_of_scope_results,
        "failures": failures,
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    header = (
        "=== Evaluation Summary (PARTIAL - INTERRUPTED) ==="
        if interrupted
        else "=== Evaluation Summary ==="
    )
    print(f"\n{header}", flush=True)
    col_w = max(len(label) for label, _ in summary_rows) + 2
    for label, val in summary_rows:
        print(f"{label:<{col_w}} {val}", flush=True)
    print(f"\nSaved detailed results to: {output_path.relative_to(ROOT_DIR)}", flush=True)

    print(f"\n=== Failed Questions ({len(failures)}) ===", flush=True)
    if not failures:
        print("None.", flush=True)
    else:
        for f_item in failures:
            print(
                f"- [{f_item['split']}[{f_item['index']}]] {f_item['question']}\n"
                f"  Reason: {f_item['reason']}\n"
                f"  Refusal reason: {f_item.get('refusal_reason')}",
                flush=True,
            )


def main() -> None:
    args = parse_args()

    in_scope_raw = load_json(IN_SCOPE_PATH)
    out_of_scope_raw = load_json(OUT_OF_SCOPE_PATH)

    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        in_scope_raw = in_scope_raw[: args.limit]
        out_of_scope_raw = out_of_scope_raw[: args.limit]

    retriever = HybridRetriever()
    generator = None if args.skip_llm else ComplianceGenerator()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = RESULTS_DIR / f"eval_{timestamp}.json"

    llm_calls_made = 0
    latencies_ms: list[float] = []
    in_scope_results: list[dict[str, Any]] = []
    out_of_scope_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    total_in = len(in_scope_raw)
    total_oos = len(out_of_scope_raw)
    print(
        f"Running evaluation: {total_in} in-scope, "
        f"{total_oos} out-of-scope (skip_llm={args.skip_llm}, sleep={args.sleep}s)",
        flush=True,
    )

    interrupted = False
    try:
        for idx, item in enumerate(in_scope_raw):
            question: str = item["question"]
            expected_citation: str = item["expected_citation"]
            acceptable_citations: list[str] = list(
                item.get("acceptable_citations") or [expected_citation]
            )
            if expected_citation not in acceptable_citations:
                acceptable_citations.insert(0, expected_citation)
            expected_section: str = extract_section(expected_citation)
            expected_keywords: list[str] = item["expected_keywords"]

            try:
                chunks = retriever.retrieve(question, top_k=5)
            except Exception as exc:
                print(
                    f"[in_scope {idx + 1}/{total_in}] ERROR retrieval: {exc}",
                    flush=True,
                )
                rec = {
                    "index": idx,
                    "split": "in_scope",
                    "question": question,
                    "expected_citation": expected_citation,
                    "acceptable_citations": acceptable_citations,
                    "expected_section": expected_section,
                    "status": "error",
                    "error": f"Retrieval error: {exc}",
                }
                in_scope_results.append(rec)
                failures.append(
                    {
                        "split": "in_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"retrieval error: {exc}",
                        "refusal_reason": None,
                    }
                )
                continue

            retrieved_citations = [c.get("citation", "") for c in chunks]
            recall_at_5 = expected_citation in retrieved_citations
            expanded_chunks = expand_context(chunks, retriever.chunks)
            expanded_citations = [c.get("citation", "") for c in expanded_chunks]
            recall_at_context = expected_citation in expanded_citations

            if args.skip_llm:
                rec = {
                    "index": idx,
                    "split": "in_scope",
                    "question": question,
                    "expected_citation": expected_citation,
                    "acceptable_citations": acceptable_citations,
                    "expected_section": expected_section,
                    "retrieved_citations": retrieved_citations,
                    "expanded_citations": expanded_citations,
                    "recall_at_5": recall_at_5,
                    "recall_at_context": recall_at_context,
                    "status": "skipped_llm",
                }
                in_scope_results.append(rec)
                if not recall_at_5:
                    failures.append(
                        {
                            "split": "in_scope",
                            "index": idx,
                            "question": question,
                            "reason": (
                                f"retrieval miss (expected {expected_citation}, "
                                f"retrieved {retrieved_citations})"
                            ),
                            "refusal_reason": None,
                        }
                    )
                print(
                    f"[in_scope {idx + 1}/{total_in}] recall@5={recall_at_5} recall@context={recall_at_context}",
                    flush=True,
                )
                continue

            if llm_calls_made > 0 and args.sleep > 0:
                time.sleep(args.sleep)
            llm_calls_made += 1

            t0 = time.perf_counter()
            try:
                response = generator.generate(question, expanded_chunks)  # type: ignore[union-attr]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                print(
                    f"[in_scope {idx + 1}/{total_in}] ERROR LLM ({latency_ms:.0f} ms): {exc}",
                    flush=True,
                )
                rec = {
                    "index": idx,
                    "split": "in_scope",
                    "question": question,
                    "expected_citation": expected_citation,
                    "acceptable_citations": acceptable_citations,
                    "expected_section": expected_section,
                    "retrieved_citations": retrieved_citations,
                    "expanded_citations": expanded_citations,
                    "recall_at_5": recall_at_5,
                    "recall_at_context": recall_at_context,
                    "latency_ms": latency_ms,
                    "status": "error",
                    "error": str(exc),
                }
                in_scope_results.append(rec)
                failures.append(
                    {
                        "split": "in_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"API error: {exc}",
                        "refusal_reason": None,
                    }
                )
                continue

            latencies_ms.append(latency_ms)

            is_answered = bool(getattr(response, "is_answered", False))
            refusal_reason = getattr(response, "refusal_reason", None)
            answer_text = str(getattr(response, "answer", "") or "")
            raw_citations = getattr(response, "citations", None) or []

            returned_citations: list[str] = []
            returned_quotes: list[str] = []
            for cit_obj in raw_citations:
                if isinstance(cit_obj, dict):
                    c_val = str(cit_obj.get("citation", "") or "")
                    q_val = str(cit_obj.get("quote", "") or "")
                else:
                    c_val = str(getattr(cit_obj, "citation", "") or "")
                    q_val = str(getattr(cit_obj, "quote", "") or "")
                if c_val:
                    returned_citations.append(c_val)
                if q_val:
                    returned_quotes.append(q_val)

            returned_sections = {extract_section(c) for c in returned_citations}
            strict_citation_match = is_answered and (
                expected_citation in returned_citations
            )
            lenient_citation_match = is_answered and any(
                is_citation_lenient_match(ret_c, acc_c)
                for ret_c in returned_citations
                for acc_c in acceptable_citations
            )
            section_match = is_answered and (expected_section in returned_sections)

            combined_output = normalize_ws(answer_text + " " + " ".join(returned_quotes))
            matched_keywords = [
                kw for kw in expected_keywords if normalize_ws(kw) in combined_output
            ]
            keyword_coverage = (
                len(matched_keywords) / len(expected_keywords)
                if expected_keywords
                else 1.0
            )

            rec = {
                "index": idx,
                "split": "in_scope",
                "question": question,
                "expected_citation": expected_citation,
                "acceptable_citations": acceptable_citations,
                "expected_section": expected_section,
                "retrieved_citations": retrieved_citations,
                "expanded_citations": expanded_citations,
                "recall_at_5": recall_at_5,
                "recall_at_context": recall_at_context,
                "is_answered": is_answered,
                "refusal_reason": refusal_reason,
                "answer": answer_text,
                "returned_citations": returned_citations,
                "returned_quotes": returned_quotes,
                "exact_citation_match": strict_citation_match,
                "strict_citation_match": strict_citation_match,
                "lenient_citation_match": lenient_citation_match,
                "section_match": section_match,
                "keyword_coverage": round(keyword_coverage, 4),
                "latency_ms": latency_ms,
                "status": "ok",
            }
            in_scope_results.append(rec)

            print(
                f"[in_scope {idx + 1}/{total_in}] answered={is_answered} "
                f"strict_cite={strict_citation_match} "
                f"lenient_cite={lenient_citation_match} ({latency_ms:.0f} ms)",
                flush=True,
            )

            if not is_answered:
                retrieval_note = (
                    "expected citation retrieved"
                    if recall_at_5
                    else "expected citation NOT in top-5 retrieval"
                )
                failures.append(
                    {
                        "split": "in_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"false refusal ({retrieval_note})",
                        "refusal_reason": refusal_reason,
                    }
                )
            elif not lenient_citation_match:
                sec_note = " (section matched)" if section_match else ""
                failures.append(
                    {
                        "split": "in_scope",
                        "index": idx,
                        "question": question,
                        "reason": (
                            f"wrong citation{sec_note}: expected {expected_citation} "
                            f"(acceptable: {acceptable_citations}), "
                            f"got {returned_citations}"
                        ),
                        "refusal_reason": refusal_reason,
                    }
                )
            elif keyword_coverage == 0.0:
                failures.append(
                    {
                        "split": "in_scope",
                        "index": idx,
                        "question": question,
                        "reason": "zero keyword coverage despite matching citation",
                        "refusal_reason": refusal_reason,
                    }
                )

        for idx, item in enumerate(out_of_scope_raw):
            question = item["question"] if isinstance(item, dict) else str(item)

            try:
                chunks = retriever.retrieve(question, top_k=5)
            except Exception as exc:
                print(
                    f"[out_of_scope {idx + 1}/{total_oos}] ERROR retrieval: {exc}",
                    flush=True,
                )
                rec = {
                    "index": idx,
                    "split": "out_of_scope",
                    "question": question,
                    "status": "error",
                    "error": f"Retrieval error: {exc}",
                }
                out_of_scope_results.append(rec)
                failures.append(
                    {
                        "split": "out_of_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"retrieval error: {exc}",
                        "refusal_reason": None,
                    }
                )
                continue

            expanded_chunks = expand_context(chunks, retriever.chunks)
            retrieved_citations = [c.get("citation", "") for c in chunks]

            if len(chunks) == 0:
                rec = {
                    "index": idx,
                    "split": "out_of_scope",
                    "question": question,
                    "retrieved_citations": [],
                    "llm_skipped_empty_retrieval": True,
                    "refused": True,
                    "refusal_reason": None,
                    "status": "ok",
                }
                out_of_scope_results.append(rec)
                print(
                    f"[out_of_scope {idx + 1}/{total_oos}] refused=True (empty retrieval)",
                    flush=True,
                )
                continue

            if args.skip_llm:
                rec = {
                    "index": idx,
                    "split": "out_of_scope",
                    "question": question,
                    "retrieved_citations": retrieved_citations,
                    "llm_skipped_empty_retrieval": False,
                    "refused": None,
                    "status": "skipped_llm",
                }
                out_of_scope_results.append(rec)
                print(
                    f"[out_of_scope {idx + 1}/{total_oos}] retrieved={len(chunks)} (skipped_llm)",
                    flush=True,
                )
                continue

            if llm_calls_made > 0 and args.sleep > 0:
                time.sleep(args.sleep)
            llm_calls_made += 1

            t0 = time.perf_counter()
            try:
                response = generator.generate(question, expanded_chunks)  # type: ignore[union-attr]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                print(
                    f"[out_of_scope {idx + 1}/{total_oos}] ERROR LLM ({latency_ms:.0f} ms): {exc}",
                    flush=True,
                )
                rec = {
                    "index": idx,
                    "split": "out_of_scope",
                    "question": question,
                    "retrieved_citations": retrieved_citations,
                    "latency_ms": latency_ms,
                    "status": "error",
                    "error": str(exc),
                }
                out_of_scope_results.append(rec)
                failures.append(
                    {
                        "split": "out_of_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"API error: {exc}",
                        "refusal_reason": None,
                    }
                )
                continue

            latencies_ms.append(latency_ms)

            is_answered = bool(getattr(response, "is_answered", False))
            refusal_reason = getattr(response, "refusal_reason", None)
            answer_text = str(getattr(response, "answer", "") or "")
            raw_citations = getattr(response, "citations", None) or []
            returned_citations = [
                str(
                    cit_obj.get("citation", "")
                    if isinstance(cit_obj, dict)
                    else getattr(cit_obj, "citation", "")
                )
                for cit_obj in raw_citations
            ]
            refused = not is_answered

            rec = {
                "index": idx,
                "split": "out_of_scope",
                "question": question,
                "retrieved_citations": retrieved_citations,
                "llm_skipped_empty_retrieval": False,
                "is_answered": is_answered,
                "refusal_reason": refusal_reason,
                "answer": answer_text,
                "returned_citations": returned_citations,
                "refused": refused,
                "latency_ms": latency_ms,
                "status": "ok",
            }
            out_of_scope_results.append(rec)

            print(
                f"[out_of_scope {idx + 1}/{total_oos}] refused={refused} ({latency_ms:.0f} ms)",
                flush=True,
            )

            if not refused:
                failures.append(
                    {
                        "split": "out_of_scope",
                        "index": idx,
                        "question": question,
                        "reason": f"answered a trap question (cited {returned_citations})",
                        "refusal_reason": refusal_reason,
                    }
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user — saving partial results...", flush=True)

    finalize_and_report(
        args=args,
        timestamp=timestamp,
        output_path=output_path,
        in_scope_results=in_scope_results,
        out_of_scope_results=out_of_scope_results,
        failures=failures,
        latencies_ms=latencies_ms,
        interrupted=interrupted,
    )


if __name__ == "__main__":
    main()