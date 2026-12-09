"""Build a Proxima index from data/embeddings.npy + data/texts.jsonl and save it.

The saved index is what the API and the web demo will load at startup.

Usage:
    python scripts/build_index.py --out indexes/agnews
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proxima import HNSWIndex  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="indexes/agnews")
    ap.add_argument("--n", type=int, default=None, help="only index the first n items")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=100)
    args = ap.parse_args()

    data = Path(args.data)
    emb = np.load(data / "embeddings.npy")
    with open(data / "texts.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if args.n:
        emb, rows = emb[: args.n], rows[: args.n]

    idx = HNSWIndex(dim=emb.shape[1], metric="cosine", M=args.M, ef_construction=args.ef_construction)
    t = time.perf_counter()
    idx.add_items(
        emb,
        ids=[r["id"] for r in rows],
        metadatas=[{"text": r["text"], "category": r["category"]} for r in rows],
        progress=lambda i, n: print(f"\rIndexed {i:,}/{n:,}", end="", flush=True),
    )
    print(f"\nBuilt in {time.perf_counter() - t:.1f}s")
    idx.save(args.out)
    print(f"Saved to {args.out}")
    print(json.dumps(idx.describe(), indent=2))


if __name__ == "__main__":
    main()
