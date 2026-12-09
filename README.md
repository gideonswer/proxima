# Proxima

**A vector database built from scratch.** Proxima stores embeddings and finds the nearest ones fast, using an HNSW graph index written in pure Python and NumPy, with no vector-search libraries. It is benchmarked against Meta's FAISS.

The name comes from Proxima Centauri, the nearest star to Earth. Proxima finds the nearest vectors.

> Status: core engine done (insert, search, delete, filters, save/load, benchmarks). API, web demo and live deployment are in progress.

---

## Why build this

Every RAG app depends on a vector database, and most developers only ever call one through an API. Proxima implements the algorithm underneath: how a search can look at about 300 out of 10,000 vectors and still return the right answer 99.9% of the time.

## How HNSW works, briefly

Think of finding a house in a city you don't know:

1. Take the **highway** to the right district (top layer: few nodes, long jumps)
2. Take the **main roads** to the right area (middle layers)
3. Walk the **small lanes** to the exact house (layer 0: every node, short steps)

Each vector is a node linked to its nearest neighbours. Each node gets a random level (most stay on layer 0, very few reach the top). A search starts at the top, walks greedily towards the query, drops a layer, and repeats. On layer 0 it does a wider best-first search controlled by `ef`.

New nodes choose their links with the **neighbour-selection heuristic** from the paper: a candidate is kept only if it is closer to the new node than to any neighbour already kept. This spreads links in different directions, so searches don't get stuck inside one cluster.

## Benchmark

10,000 vectors × 384 dims (synthetic, 100 clusters), 300 held-out queries, k = 10, M = 16, ef_construction = 100, single thread.

| ef | Proxima recall | Proxima QPS | Vectors checked | FAISS recall | FAISS QPS |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.914 | 3,992 | 193 of 10,000 | 0.917 | 31,209 |
| 20 | 0.985 | 2,733 | 255 of 10,000 | 0.987 | 26,956 |
| 40 | 0.999 | 1,933 | 347 of 10,000 | 0.999 | 20,458 |
| 80 | 1.000 | 1,309 | 495 of 10,000 | 1.000 | 12,877 |
| Brute force | 1.000 | 1,368 | 10,000 of 10,000 | | |

**What this shows**

- **Recall matches FAISS at every `ef`.** The graph Proxima builds is as good as the production one, so the algorithm is implemented correctly.
- **At ef=40, Proxima checks 3.5% of the vectors** and still finds 99.9% of the true top 10.
- **FAISS is about 8–10× faster per query.** That gap is the language, not the algorithm: FAISS runs tight C++ loops with SIMD, while Proxima pays Python's per-step overhead in the graph walk. Closing it (Numba on the hot loop, flat-array graph storage) is the next milestone.

Reproduce: `python benchmarks/run_benchmark.py --n 10000`

## Quick start

```bash
pip install -e .
```

```python
from proxima import HNSWIndex

index = HNSWIndex(dim=384, metric="cosine", M=16, ef_construction=100)

index.add(vector, id="doc-1", metadata={"category": "Sports"})
index.add_items(vectors, ids=ids, metadatas=metas)

hits = index.search(query_vector, k=10)
for h in hits:
    print(h.id, h.distance, h.metadata)

# only search inside one category
hits = index.search(query_vector, k=10, filter=lambda id, meta: meta["category"] == "Sports")

# see what the search cost, and the path it took through the layers
hits, stats = index.search_with_stats(query_vector, k=10, trace=True)
print(stats.distance_computations, "of", stats.total_vectors)

index.delete("doc-1")
index.save("indexes/my-index")
index = HNSWIndex.load("indexes/my-index")
```

## Features

- **HNSW index** with multi-layer graph, neighbour heuristic and link pruning
- **Metrics:** cosine, L2, inner product
- **Delete:** soft delete, so the node stays as a stepping stone and is never returned; the id can be reused
- **Metadata filters:** the search widens automatically if a filter removes too many results
- **Search stats and trace:** distance computations, nodes visited, and the path through each layer (powers the visualisation page)
- **Own on-disk format:** `vectors.npy`, `levels.npy`, `items.json`, `meta.json`, plus a custom binary `graph.bin`. Saves are written to a temp folder and swapped in, so a crash never leaves a half-written index.
- **Deterministic:** the same seed builds the same graph, even across save and load
- **Brute-force index** with the same API, used as ground truth
- **23 tests** covering recall against brute force, deletes, filters, persistence and corruption detection

## Project layout

```
proxima/
  hnsw.py          the HNSW index
  brute.py         exact brute-force index (ground truth)
  storage.py       save / load and the graph.bin format
  distance.py      cosine, L2, inner product
benchmarks/
  run_benchmark.py Proxima vs FAISS vs brute force
scripts/
  embed_dataset.py AG News -> sentence-transformers embeddings
  build_index.py   build and save the demo index
tests/
```

## Real data

```bash
pip install -e ".[embed,bench]"
python scripts/embed_dataset.py --n 100000        # AG News headlines -> data/
python benchmarks/run_benchmark.py --data data/embeddings.npy --n 99000 --queries 1000
python scripts/build_index.py --out indexes/agnews
```

## Roadmap

- [x] Core HNSW: insert, search, delete, filters
- [x] Persistence with custom binary graph format
- [x] Benchmark against FAISS and brute force
- [ ] Benchmark on 100k real embeddings (AG News)
- [ ] FastAPI service: `/insert`, `/search`, `/delete`, `/stats`
- [ ] Web demo: Search, Visualize (layer-hopping animation), Benchmarks
- [ ] Speed-up pass with Numba, with before/after numbers
- [ ] Live deployment on Hugging Face Spaces

## Reference

Yu. A. Malkov, D. A. Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, IEEE TPAMI, 2018.

---

Built by **Gideon Zion Swer** · [LinkedIn](https://www.linkedin.com/in/gideon-zion-swer-89a84a292) · [GitHub](https://github.com/gideonswer)
