"""Download AG News headlines and turn them into embeddings.

Output:
    data/embeddings.npy   float32 (n, 384), normalised
    data/texts.jsonl      one {"id", "text", "category"} per line, same order

Runs on CPU. 100k sentences take a while on a laptop (roughly 15-40 min on an
i3). To save time, try --n 20000 first, or run this script on Google Colab and
download the two files into data/.

Usage:
    python scripts/embed_dataset.py --n 100000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default="data")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Downloading AG News...")
    ds = load_dataset("fancyzhx/ag_news", split="train")
    ds = ds.shuffle(seed=42).select(range(min(args.n, len(ds))))
    texts = [t.replace("\\", " ").strip() for t in ds["text"]]
    labels = ds["label"]

    print(f"Embedding {len(texts):,} texts with {args.model} ...")
    model = SentenceTransformer(args.model, device="cpu")
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    np.save(out / "embeddings.npy", emb)
    with open(out / "texts.jsonl", "w", encoding="utf-8") as f:
        for i, (text, label) in enumerate(zip(texts, labels)):
            f.write(json.dumps({"id": i, "text": text, "category": CATEGORIES[label]}, ensure_ascii=False) + "\n")
    print(f"Saved {emb.shape} to {out / 'embeddings.npy'} and texts to {out / 'texts.jsonl'}")


if __name__ == "__main__":
    main()
