"""Benchmark Proxima against FAISS and brute force.

Measures, for each engine:
  - build time      how long inserting every vector takes
  - recall@k        out of the true k nearest, how many were found (accuracy)
  - QPS             queries per second, one query at a time, single thread
  - disk size       size of the saved index

Proxima and FAISS are both run at several ef values, which gives the classic
recall-vs-speed curve.

Usage:
    python benchmarks/run_benchmark.py                          # synthetic data, quick
    python benchmarks/run_benchmark.py --data data/embeddings.npy --n 100000
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proxima import HNSWIndex  # noqa: E402

try:
    import faiss
except ImportError:
    faiss = None


def synthetic(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(100, dim)).astype(np.float32)
    labels = rng.integers(0, 100, size=n)
    return (centres[labels] + 0.5 * rng.normal(size=(n, dim))).astype(np.float32)


def normalise(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def folder_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def recall(found: list[list[int]], truth: np.ndarray) -> float:
    k = truth.shape[1]
    return sum(len(set(f) & set(t)) for f, t in zip(found, truth.tolist())) / (k * len(found))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help=".npy file of embeddings (rows = vectors)")
    ap.add_argument("--n", type=int, default=10_000, help="vectors to index")
    ap.add_argument("--dim", type=int, default=384, help="dimension for synthetic data")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=100)
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    if args.data:
        all_vecs = np.load(args.data).astype(np.float32)
        source = Path(args.data).name
    else:
        all_vecs = synthetic(args.n + args.queries, args.dim)
        source = "synthetic (100 clusters)"
    all_vecs = normalise(all_vecs)
    if len(all_vecs) < args.n + args.queries:
        raise SystemExit(f"need {args.n + args.queries} vectors, file has {len(all_vecs)}")
    # Queries are held out: they are never inserted, like real user questions.
    base, queries = all_vecs[: args.n], all_vecs[args.n : args.n + args.queries]
    dim, k = base.shape[1], args.k
    print(f"Data: {source} | {args.n:,} vectors x {dim} dims | {len(queries)} queries | k={k}\n")

    # ---- ground truth (exact) -------------------------------------------------
    t = time.perf_counter()
    sims = queries @ base.T
    truth = np.argsort(-sims, axis=1)[:, :k]
    del sims
    print(f"Ground truth computed in {time.perf_counter() - t:.1f}s")

    results: dict = {
        "dataset": source,
        "n": args.n,
        "dim": dim,
        "queries": len(queries),
        "k": k,
        "M": args.M,
        "ef_construction": args.ef_construction,
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()} / Python {platform.python_version()}",
        "engines": {},
    }

    # ---- brute force (numpy, one query at a time) -----------------------------
    t = time.perf_counter()
    for q in queries:
        d = base @ q
        np.argpartition(-d, k)[:k]
    qps = len(queries) / (time.perf_counter() - t)
    results["engines"]["brute_force"] = {
        "build_seconds": 0.0,
        "disk_bytes": int(base.nbytes),
        "curve": [{"ef": None, "recall": 1.0, "qps": round(qps, 1)}],
    }
    print(f"Brute force   recall 1.000   {qps:8.0f} QPS")

    # ---- Proxima ---------------------------------------------------------------
    idx = HNSWIndex(dim=dim, metric="cosine", M=args.M, ef_construction=args.ef_construction)
    t = time.perf_counter()
    idx.add_items(base, progress=lambda i, n: print(f"\r  Proxima building {i:,}/{n:,}", end="", flush=True))
    build = time.perf_counter() - t
    print(f"\r  Proxima built in {build:.1f}s ({args.n / build:.0f} inserts/s)          ")
    with tempfile.TemporaryDirectory() as tmp:
        idx.save(Path(tmp) / "idx")
        disk = folder_size(Path(tmp) / "idx")
    curve = []
    for ef in args.ef:
        found, comps = [], 0
        t = time.perf_counter()
        for q in queries:
            hits, stats = idx.search_with_stats(q, k, ef=ef)
            found.append([h.id for h in hits])
            comps += stats.distance_computations
        qps = len(queries) / (time.perf_counter() - t)
        r = recall(found, truth)
        avg_comps = comps / len(queries)
        curve.append({"ef": ef, "recall": round(r, 4), "qps": round(qps, 1), "avg_distance_computations": round(avg_comps)})
        print(f"Proxima ef={ef:<4} recall {r:.3f}   {qps:8.0f} QPS   checks {avg_comps:6.0f} of {args.n:,} vectors")
    results["engines"]["proxima"] = {"build_seconds": round(build, 2), "disk_bytes": disk, "curve": curve}

    # ---- FAISS -----------------------------------------------------------------
    if faiss is None:
        print("\nFAISS not installed; skipping. (pip install faiss-cpu)")
    else:
        faiss.omp_set_num_threads(1)  # fair: Proxima is single-threaded too
        f_idx = faiss.IndexHNSWFlat(dim, args.M, faiss.METRIC_INNER_PRODUCT)
        f_idx.hnsw.efConstruction = args.ef_construction
        t = time.perf_counter()
        f_idx.add(base)
        f_build = time.perf_counter() - t
        print(f"\n  FAISS built in {f_build:.1f}s")
        with tempfile.TemporaryDirectory() as tmp:
            faiss.write_index(f_idx, str(Path(tmp) / "faiss.index"))
            f_disk = (Path(tmp) / "faiss.index").stat().st_size
        f_curve = []
        for ef in args.ef:
            f_idx.hnsw.efSearch = max(ef, k)
            found = []
            t = time.perf_counter()
            for q in queries:
                _, ids = f_idx.search(q.reshape(1, -1), k)
                found.append(ids[0].tolist())
            qps = len(queries) / (time.perf_counter() - t)
            r = recall(found, truth)
            f_curve.append({"ef": ef, "recall": round(r, 4), "qps": round(qps, 1)})
            print(f"FAISS   ef={ef:<4} recall {r:.3f}   {qps:8.0f} QPS")
        results["engines"]["faiss_hnsw"] = {"build_seconds": round(f_build, 2), "disk_bytes": f_disk, "curve": f_curve}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
