import json

from src.embeddings_store import chunks_fingerprint, load_embeddings, save_compact

VECS = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]]


def _write_chunks(path, newline="\n"):
    lines = [json.dumps({"chunk_id": f"c{i}", "text": f"text {i}"}) for i in range(3)]
    path.write_bytes(newline.join(lines).encode("utf-8") + newline.encode("utf-8"))


def _paths(tmp_path):
    return (tmp_path / "chunks.jsonl", tmp_path / "emb.json", tmp_path / "emb.npy", tmp_path / "emb.meta.json")


def test_round_trip(tmp_path):
    chunks, js, npy, meta = _paths(tmp_path)
    _write_chunks(chunks)
    save_compact(VECS, chunks, npy, meta)
    out = load_embeddings(chunks, js, npy, meta)
    assert out is not None and len(out) == 3
    assert abs(out[1][2] - 0.7) < 1e-6


def test_stale_file_is_rejected(tmp_path):
    chunks, js, npy, meta = _paths(tmp_path)
    _write_chunks(chunks)
    save_compact(VECS, chunks, npy, meta)
    chunks.write_bytes(chunks.read_bytes() + b'{"chunk_id": "c3", "text": "new"}\n')
    assert load_embeddings(chunks, js, npy, meta) is None


def test_line_endings_do_not_change_fingerprint(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write_chunks(a, "\n")
    _write_chunks(b, "\r\n")
    assert chunks_fingerprint(a) == chunks_fingerprint(b)


def test_json_fallback_when_no_npy(tmp_path):
    chunks, js, npy, meta = _paths(tmp_path)
    _write_chunks(chunks)
    js.write_text(json.dumps(VECS), encoding="utf-8")
    out = load_embeddings(chunks, js, npy, meta)
    assert out == VECS


def test_returns_none_when_nothing_exists(tmp_path):
    chunks, js, npy, meta = _paths(tmp_path)
    _write_chunks(chunks)
    assert load_embeddings(chunks, js, npy, meta) is None