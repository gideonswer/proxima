"""Search the saved index by typing sentences.

Usage:
    python scripts/search.py                       # uses indexes/agnews
    python scripts/search.py --category Sports     # only search one category
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proxima import HNSWIndex  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="indexes/agnews")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ef", type=int, default=50)
    ap.add_argument("--category", choices=["World", "Sports", "Business", "Sci/Tech"])
    args = ap.parse_args()

    print("Loading index and model...")
    index = HNSWIndex.load(args.index)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    flt = (lambda _id, m: m["category"] == args.category) if args.category else None
    print(f"Ready: {index.count:,} headlines. Type a question (empty line to quit).\n")

    while True:
        try:
            text = input("Search> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        vec = model.encode(text, normalize_embeddings=True)
        t = time.perf_counter()
        hits, stats = index.search_with_stats(vec, k=args.k, ef=args.ef, filter=flt)
        ms = (time.perf_counter() - t) * 1000
        print(f"  {ms:.1f} ms | checked {stats.distance_computations:,} of {stats.total_vectors:,} vectors\n")
        for rank, h in enumerate(hits, 1):
            score = 1 - h.distance
            headline = h.metadata["text"]
            if len(headline) > 110:
                headline = headline[:107] + "..."
            print(f"  {rank}. [{h.metadata['category']}] {score:.3f}  {headline}")
        print()


if __name__ == "__main__":
    main()
