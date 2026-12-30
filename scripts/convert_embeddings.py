"""Convert data/processed/osha_embeddings.json into a compact .npy file.

Run after `python -m src.retriever --index` and whenever the chunks change:
    python scripts/convert_embeddings.py            (float32, about 9 MB)
    python scripts/convert_embeddings.py --dtype float16   (about 4 MB, tiny precision loss)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402

from src.config import CHUNKS_PATH, EMBEDDINGS_PATH  # noqa: E402
from src.embeddings_store import load_embeddings, save_compact  # noqa: E402

NPY_PATH = EMBEDDINGS_PATH.with_suffix(".npy")
META_PATH = EMBEDDINGS_PATH.with_name(EMBEDDINGS_PATH.stem + ".meta.json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    args = parser.parse_args()

    if not EMBEDDINGS_PATH.exists():
        print(f"Not found: {EMBEDDINGS_PATH}. Run `python -m src.retriever --index` first.")
        return 1

    original = np.asarray(json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8")), dtype=np.float32)
    meta = save_compact(original, CHUNKS_PATH, NPY_PATH, META_PATH, dtype=args.dtype)

    # Verify by loading it back with the same loader the API uses
    reloaded = load_embeddings(CHUNKS_PATH, EMBEDDINGS_PATH.with_name("__missing__.json"), NPY_PATH, META_PATH)
    if reloaded is None:
        print("VERIFY FAILED: the compact file could not be loaded back.")
        return 1
    back = np.asarray(reloaded, dtype=np.float32)
    max_diff = float(np.abs(original - back).max())

    # Ranking check: use 30 chunk vectors as queries and compare the top-5
    norm = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    a, b = norm(original), norm(back)
    same = 0
    qs = range(0, len(a), max(1, len(a) // 30))
    for q in qs:
        top_a = np.argsort(-(a @ a[q]))[:5]
        top_b = np.argsort(-(b @ b[q]))[:5]
        same += int(list(top_a) == list(top_b))
    n_q = len(list(qs))

    print(f"Chunks: {meta['n_chunks']} | dim: {meta['dim']} | dtype: {meta['dtype']}")
    print(f"JSON size: {EMBEDDINGS_PATH.stat().st_size / 1e6:.1f} MB | "
          f"NPY size: {NPY_PATH.stat().st_size / 1e6:.1f} MB")
    print(f"Max absolute difference after reload: {max_diff:.6f}")
    print(f"Top-5 ranking identical for {same}/{n_q} test queries")
    print(f"Wrote {NPY_PATH.name} and {META_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())