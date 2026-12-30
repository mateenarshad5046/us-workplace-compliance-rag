"""Compact storage for chunk embeddings.

The big JSON file (about 30 MB) is replaced by a small .npy file plus a meta file.
The meta file stores a fingerprint of the chunks file, so stale embeddings
(made for older chunks) are never used by mistake.
"""
import hashlib
import json
from pathlib import Path


def chunks_fingerprint(chunks_path: Path) -> str:
    """SHA-256 of the chunks file. Line endings are normalised so that a Windows
    checkout (CRLF) and a Linux checkout (LF) give the same fingerprint."""
    data = Path(chunks_path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def count_chunks(chunks_path: Path) -> int:
    text = Path(chunks_path).read_text(encoding="utf-8")
    return sum(1 for line in text.splitlines() if line.strip())


def save_compact(vectors, chunks_path: Path, npy_path: Path, meta_path: Path,
                 dtype: str = "float32") -> dict:
    import numpy as np

    arr = np.asarray(vectors, dtype=np.float32)
    n_chunks = count_chunks(chunks_path)
    if arr.ndim != 2 or arr.shape[0] != n_chunks:
        raise ValueError(
            f"Embeddings shape {arr.shape} does not match {n_chunks} chunks."
        )
    np.save(npy_path, arr.astype(dtype))
    meta = {
        "n_chunks": n_chunks,
        "dim": int(arr.shape[1]),
        "dtype": dtype,
        "chunks_sha256": chunks_fingerprint(chunks_path),
    }
    Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_embeddings(chunks_path: Path, json_path: Path, npy_path: Path, meta_path: Path):
    """Return a list of vectors (one per chunk) or None if no valid embeddings exist.

    Order of preference: compact .npy (checked against the chunks fingerprint),
    then the old JSON file (checked by length), otherwise None."""
    chunks_path, json_path = Path(chunks_path), Path(json_path)
    npy_path, meta_path = Path(npy_path), Path(meta_path)
    n_chunks = count_chunks(chunks_path)

    if npy_path.exists() and meta_path.exists():
        try:
            import numpy as np

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta.get("n_chunks") == n_chunks
                    and meta.get("chunks_sha256") == chunks_fingerprint(chunks_path)):
                arr = np.load(npy_path).astype(np.float32)
                if arr.shape[0] == n_chunks:
                    return arr.tolist()
            print("[embeddings] compact file is stale: re-run scripts/convert_embeddings.py")
        except ImportError:
            print("[embeddings] numpy is not installed; cannot read the compact file")

    if json_path.exists():
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        if len(loaded) == n_chunks:
            return loaded
        print("[embeddings] JSON file does not match the chunks; ignoring it")

    return None