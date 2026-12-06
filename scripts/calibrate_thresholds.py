import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MIN_BM25_SCORE, MIN_COSINE_SCORE
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(*args, **kwargs):
    res = _orig_getaddrinfo(*args, **kwargs)
    ipv4 = [r for r in res if r[0] == socket.AF_INET]
    return ipv4 or res
socket.getaddrinfo = _ipv4_getaddrinfo

from src.retriever import HybridRetriever

IN_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "in_scope.json"
OUT_OF_SCOPE_PATH = ROOT_DIR / "tests" / "data" / "out_of_scope.json"


@dataclass
class QueryScore:
    group: str
    index: int
    question: str
    cosine: float
    bm25: float
    citation: str


def load_questions(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = [
        item["question"].strip() if isinstance(item, dict) else str(item).strip()
        for item in raw
    ]
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions


def candidate_cutoffs(values: list[float], pad: float) -> list[float]:
    uniq = sorted(set(values))
    cutoffs = [max(0.0, round(uniq[0] - pad, 4))]
    for left, right in zip(uniq, uniq[1:]):
        cutoffs.append(round((left + right) / 2.0, 4))
    cutoffs.append(round(uniq[-1] + pad, 4))
    return sorted(set(cutoffs))


def find_best_thresholds(rows: list[QueryScore]) -> tuple[float, float, dict]:
    in_rows = [r for r in rows if r.group == "IN_SCOPE"]
    out_rows = [r for r in rows if r.group == "OUT_OF_SCOPE"]

    cos_values = [r.cosine for r in rows]
    bm25_values = [r.bm25 for r in rows]
    cos_span = (max(cos_values) - min(cos_values)) or 1.0
    bm25_span = (max(bm25_values) - min(bm25_values)) or 1.0

    cos_candidates = candidate_cutoffs(cos_values, pad=0.01)
    bm25_candidates = candidate_cutoffs(bm25_values, pad=0.05)

    best_key: tuple[float, int, float, float] | None = None
    best_pair = (MIN_COSINE_SCORE, MIN_BM25_SCORE)
    best_stats: dict = {}

    for t_cos in cos_candidates:
        for t_bm25 in bm25_candidates:
            tp = sum(1 for r in in_rows if r.cosine >= t_cos and r.bm25 >= t_bm25)
            fn = len(in_rows) - tp
            tn = sum(1 for r in out_rows if r.cosine < t_cos or r.bm25 < t_bm25)
            fp = len(out_rows) - tn

            tpr = tp / len(in_rows)
            tnr = tn / len(out_rows)
            balanced_acc = 0.5 * (tpr + tnr)
            total_correct = tp + tn

            cos_margin = min(abs(r.cosine - t_cos) for r in rows) / cos_span
            bm25_margin = min(abs(r.bm25 - t_bm25) for r in rows) / bm25_span
            key = (
                round(balanced_acc, 6),
                total_correct,
                min(cos_margin, bm25_margin),
                cos_margin + bm25_margin,
            )

            if best_key is None or key > best_key:
                best_key = key
                best_pair = (t_cos, t_bm25)
                best_stats = {
                    "tp": tp,
                    "fn": fn,
                    "tn": tn,
                    "fp": fp,
                    "n_in": len(in_rows),
                    "n_out": len(out_rows),
                    "balanced_acc": balanced_acc,
                }

    return best_pair[0], best_pair[1], best_stats


def format_question(text: str, width: int = 58) -> str:
    return text if len(text) <= width else f"{text[: width - 3]}..."


def main() -> None:
    in_questions = load_questions(IN_SCOPE_PATH)
    out_questions = load_questions(OUT_OF_SCOPE_PATH)

    retriever = HybridRetriever()
    if not retriever.embeddings:
        print(
            "WARNING: No embeddings loaded; cosine scores will be 0.0.",
            file=sys.stderr,
        )

    rows: list[QueryScore] = []
    for group, questions in (("IN_SCOPE", in_questions), ("OUT_OF_SCOPE", out_questions)):
        for idx, question in enumerate(questions, start=1):
            hits = retriever.retrieve(question, apply_gate=False)
            if hits:
                top1 = hits[0]
                c_score = float(top1["dense_score"])
                b_score = float(top1["bm25_score"])
                citation = str(top1.get("citation", "-"))
            else:
                c_score, b_score, citation = 0.0, 0.0, "-"

            rows.append(
                QueryScore(
                    group=group,
                    index=idx,
                    question=question,
                    cosine=c_score,
                    bm25=b_score,
                    citation=citation,
                )
            )

    header = (
        f"{'Group':<13} {'#':>2}  {'Top1 Cos':>8}  {'Top1 BM25':>9}  "
        f"{'CurGate':<7}  {'Question'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        cur_pass = r.cosine >= MIN_COSINE_SCORE and r.bm25 >= MIN_BM25_SCORE
        gate_label = "PASS" if cur_pass else "BLOCK"
        print(
            f"{r.group:<13} {r.index:>2}  {r.cosine:>8.4f}  {r.bm25:>9.4f}  "
            f"{gate_label:<7}  {format_question(r.question)}"
        )

    for group in ("IN_SCOPE", "OUT_OF_SCOPE"):
        g_rows = [r for r in rows if r.group == group]
        cos_vals = [r.cosine for r in g_rows]
        bm25_vals = [r.bm25 for r in g_rows]
        print(
            f"\n{group} (n={len(g_rows)}): "
            f"cosine=[{min(cos_vals):.4f}, {max(cos_vals):.4f}], "
            f"bm25=[{min(bm25_vals):.4f}, {max(bm25_vals):.4f}]"
        )

    sug_cos, sug_bm25, stats = find_best_thresholds(rows)
    print("\n=== Suggested Thresholds (AND Gate) ===")
    print(f"Current config.py : MIN_COSINE_SCORE = {MIN_COSINE_SCORE:.4f}, MIN_BM25_SCORE = {MIN_BM25_SCORE:.4f}")
    print(f"Suggested values  : MIN_COSINE_SCORE = {sug_cos:.4f}, MIN_BM25_SCORE = {sug_bm25:.4f}")
    print(
        f"Separation        : balanced_acc={stats['balanced_acc'] * 100:.1f}% | "
        f"in_scope_passed={stats['tp']}/{stats['n_in']} | "
        f"out_of_scope_blocked={stats['tn']}/{stats['n_out']}"
    )

    misclassified = [
        r
        for r in rows
        if (r.group == "IN_SCOPE" and not (r.cosine >= sug_cos and r.bm25 >= sug_bm25))
        or (r.group == "OUT_OF_SCOPE" and (r.cosine >= sug_cos and r.bm25 >= sug_bm25))
    ]
    if misclassified:
        print("\nMisclassified under suggested thresholds:")
        for r in misclassified:
            print(
                f"  - [{r.group} #{r.index}] cos={r.cosine:.4f}, bm25={r.bm25:.4f} | {r.question}"
            )


if __name__ == "__main__":
    main()