import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
import httpx

from src.config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
    MIN_BM25_SCORE,
    MIN_COSINE_SCORE,
    TOP_K,
)
from src.embeddings_store import load_embeddings

# Preserves CFR numbers like 1910.147 or 1904.39 as single tokens
TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)+\b|\b[a-z0-9]{2,}\b")

STOPWORDS: frozenset[str] = frozenset(
    {
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "may",
        "might",
        "much",
        "must",
        "of",
        "on",
        "or",
        "shall",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
    }
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class BM25Index:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.n_docs = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.n_docs, 1)
        self.doc_freqs: list[Counter[str]] = [Counter(d) for d in docs]
        self.idf: dict[str, float] = {}

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        for term, count in df.items():
            self.idf[term] = math.log(1.0 + (self.n_docs - count + 0.5) / (count + 0.5))

    def search(self, query: str, top_n: int = 25) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        scores: list[tuple[int, float]] = []

        for idx, freq in enumerate(self.doc_freqs):
            doc_len = len(self.docs[idx])
            score = 0.0
            for term in q_tokens:
                if term not in freq:
                    continue
                tf = freq[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _parent_citation(citation: str) -> str | None:
    """Return the parent citation by stripping the final parenthetical segment.

    Examples:
        '29 CFR 1910.147(c)(4)(i)' -> '29 CFR 1910.147(c)(4)'
        '29 CFR 1910.147(c)'       -> '29 CFR 1910.147'
        '29 CFR 1910.147'          -> None
    """
    c = citation.strip()
    if not c.endswith(")"):
        return None
    idx = c.rfind("(")
    if idx == -1:
        return None
    parent = c[:idx].strip()
    return parent or None


def expand_context(
    chunks: list[dict],
    all_chunks: list[dict],
    max_chunks: int = 12,
) -> list[dict]:
    """Expand retrieved chunks with parent, sibling, and child chunks.

    Never expands an empty retrieval. Original hits are kept first in order,
    duplicates (by citation) are skipped, and output is capped at max_chunks.
    """
    if not chunks or max_chunks <= 0:
        return []

    by_citation: dict[str, dict] = {}
    children_by_parent: dict[str, list[dict]] = {}
    for ch in all_chunks:
        cit = str(ch.get("citation", "")).strip()
        if not cit:
            continue
        by_citation.setdefault(cit, ch)
        parent = _parent_citation(cit)
        if parent is not None:
            children_by_parent.setdefault(parent, []).append(ch)

    expanded: list[dict] = []
    seen: set[str] = set()

    def _add(ch: dict) -> bool:
        if len(expanded) >= max_chunks:
            return False
        cit = str(ch.get("citation", "")).strip()
        if not cit or cit in seen:
            return True
        seen.add(cit)
        expanded.append(ch)
        return len(expanded) < max_chunks

    # 1. Original hits first
    for ch in chunks:
        if not _add(ch):
            return expanded

    # 2. For each retrieved chunk: parent, siblings (same parent), and children if text ends with ":"
    for ch in chunks:
        cit = str(ch.get("citation", "")).strip()
        parent_cit = _parent_citation(cit)

        if parent_cit is not None:
            parent_chunk = by_citation.get(parent_cit)
            if parent_chunk is not None and not _add(parent_chunk):
                return expanded
            for sibling in children_by_parent.get(parent_cit, []):
                if not _add(sibling):
                    return expanded

        if str(ch.get("text", "")).rstrip().endswith(":"):
            for child in children_by_parent.get(cit, []):
                if not _add(child):
                    return expanded

    return expanded


class HybridRetriever:
    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
    ) -> None:
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {chunks_path}. Run `python src/ingest.py` first."
            )

        self.chunks = [
            json.loads(line)
            for line in chunks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.bm25 = BM25Index([tokenize(c["text"]) for c in self.chunks])
        self.embeddings_path = embeddings_path
        self.embeddings = load_embeddings(
            chunks_path,
            embeddings_path,
            embeddings_path.with_suffix(".npy"),
            embeddings_path.with_name(embeddings_path.stem + ".meta.json"),
        )

    def _has_valid_api_key(self) -> bool:
        return bool(GEMINI_API_KEY) and not GEMINI_API_KEY.startswith("your_")

    def build_embeddings(self, batch_size: int = 25, pause_seconds: float = 16.0) -> None:
        if not self._has_valid_api_key():
            raise RuntimeError(
                "Set a valid GEMINI_API_KEY in your .env file before running --index."
            )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:batchEmbedContents"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        }

        vectors: list[list[float]] = []
        if self.embeddings_path.exists():
            existing = json.loads(self.embeddings_path.read_text(encoding="utf-8"))
            if len(existing) < len(self.chunks):
                vectors = existing
                print(f"Resuming from checkpoint: {len(vectors)}/{len(self.chunks)} chunks already embedded.")

        with httpx.Client(timeout=60.0) as client:
            for start in range(len(vectors), len(self.chunks), batch_size):
                batch = self.chunks[start : start + batch_size]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{EMBEDDING_MODEL}",
                            "content": {"parts": [{"text": c["text"]}]},
                            "taskType": "RETRIEVAL_DOCUMENT",
                        }
                        for c in batch
                    ]
                }

                for attempt in range(1, 6):
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 429:
                        wait_s = int(resp.headers.get("Retry-After", 65))
                        print(f"Rate limit hit (429). Waiting {wait_s}s before retry {attempt}/5...")
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()
                    break
                else:
                    raise RuntimeError("Exceeded max retries due to persistent 429 rate limits.")

                for emb in resp.json()["embeddings"]:
                    vectors.append(emb["values"])

                # Save checkpoint after every batch
                self.embeddings_path.write_text(json.dumps(vectors), encoding="utf-8")
                print(f"Embedded {len(vectors)}/{len(self.chunks)} chunks...")

                if len(vectors) < len(self.chunks):
                    time.sleep(pause_seconds)

        self.embeddings = vectors
        print(f"Done. Saved all {len(vectors)} embeddings to {self.embeddings_path}")
        print("Now run: python scripts/convert_embeddings.py")

    def _embed_query(self, query: str) -> list[float]:
        from datetime import datetime, timezone
        from email.utils import parsedate_to_datetime
        import hashlib

        cache_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "cache"
            / "query_embeddings.json"
        )
        cache_key = hashlib.sha256(query.encode("utf-8")).hexdigest()

        cache: dict[str, list[float]] = {}
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cache = loaded
                    if cache_key in cache:
                        return cache[cache_key]
            except (json.JSONDecodeError, OSError):
                cache = {}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBEDDING_MODEL}:embedContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        }
        payload = {
            "model": f"models/{EMBEDDING_MODEL}",
            "content": {"parts": [{"text": query}]},
            "taskType": "RETRIEVAL_QUERY",
        }

        with httpx.Client(timeout=30.0) as client:
            for attempt in range(6):
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    if attempt == 5:
                        resp.raise_for_status()
                    wait_s = 2.0 * (2**attempt)
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after is not None:
                        try:
                            wait_s = max(float(retry_after), 0.0)
                        except ValueError:
                            try:
                                retry_dt = parsedate_to_datetime(retry_after)
                                if retry_dt.tzinfo is None:
                                    retry_dt = retry_dt.replace(tzinfo=timezone.utc)
                                wait_s = max(
                                    (
                                        retry_dt - datetime.now(timezone.utc)
                                    ).total_seconds(),
                                    0.0,
                                )
                            except (TypeError, ValueError):
                                pass
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                vector: list[float] = resp.json()["embedding"]["values"]
                break

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            try:
                latest = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(latest, dict):
                    cache = latest
            except (json.JSONDecodeError, OSError):
                pass
        cache[cache_key] = vector
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        return vector

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        apply_gate: bool = True,
    ) -> list[dict]:
        bm25_hits = self.bm25.search(query, top_n=25)
        bm25_scores = dict(bm25_hits)

        dense_hits: list[tuple[int, float]] = []
        dense_scores: dict[int, float] = {}
        has_dense = bool(self.embeddings and self._has_valid_api_key())

        if has_dense and self.embeddings is not None:
            q_vec = self._embed_query(query)
            scored = [
                (idx, cosine_similarity(q_vec, vec))
                for idx, vec in enumerate(self.embeddings)
            ]
            dense_scores = dict(scored)
            scored.sort(key=lambda x: x[1], reverse=True)
            dense_hits = scored[:25]

        # Reciprocal Rank Fusion (RRF, k=60)
        rrf: dict[int, float] = {}
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, (idx, _) in enumerate(dense_hits, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)

        ranked_indices = sorted(rrf.keys(), key=lambda idx: rrf[idx], reverse=True)[:top_k]

        results: list[dict] = []
        for idx in ranked_indices:
            c_score = dense_scores.get(idx, 0.0)
            b_score = bm25_scores.get(idx, 0.0)

            # Out-of-scope refusal threshold gate (AND logic when embeddings exist)
            if apply_gate:
                if has_dense:
                    if c_score < MIN_COSINE_SCORE or b_score < MIN_BM25_SCORE:
                        continue
                elif b_score < MIN_BM25_SCORE:
                    continue

            results.append(
                {
                    **self.chunks[idx],
                    "rrf_score": round(rrf[idx], 5),
                    "dense_score": round(c_score, 4),
                    "bm25_score": round(b_score, 4),
                }
            )

        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    if "--index" in sys.argv:
        retriever.build_embeddings()
        sys.exit(0)

    sample_query = (
        " ".join(sys.argv[1:])
        or "Within how many hours must an employer report a work-related fatality to OSHA?"
    )
    hits = retriever.retrieve(sample_query)
    print(f"Query: {sample_query}\nReturned {len(hits)} grounded chunks:\n")
    for h in hits:
        print(
            f"- {h['citation']} (RRF={h['rrf_score']}, dense={h['dense_score']}, bm25={h['bm25_score']})"
        )
        print(f"  {h['text'][:180]}...\n")