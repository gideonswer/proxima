# Proxima

**Live demo:** https://proxima-42g2.onrender.com (free tier, so the first load after a quiet spell takes about a minute)

![Search: Proxima compared with brute force](docs/screenshots/search.png)

![A traced search walking the HNSW layers](docs/screenshots/how-it-searches.png)

![Recall against searches per second](docs/screenshots/benchmarks.png)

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

### Real data: AG News headlines

19,500 news headlines embedded with `all-MiniLM-L6-v2` (384 dims), 500 held-out headlines as queries, k = 10, M = 16, ef_construction = 100. Run on an Intel Core i3 laptop (8 GB RAM, Windows, Python 3.14).

| ef | Recall@10 | Proxima QPS | Vectors checked | Brute force QPS |
|---:|---:|---:|---:|---:|
| 10 | 0.889 | 933 | 266 of 19,500 | 381 |
| 20 | 0.952 | 615 | 393 of 19,500 | 381 |
| 40 | 0.982 | 339 | 628 of 19,500 | 381 |
| 80 | 0.995 | 149 | 1,044 of 19,500 | 381 |
| 160 | 0.998 | 117 | 1,769 of 19,500 | 381 |

At low `ef`, Proxima is **1.6–2.4× faster than brute force** while checking about 2% of the vectors. At 20k vectors, NumPy can still scan everything in one vectorised step, so from ef=40 up brute force catches up. Brute-force cost grows with the dataset size, while HNSW cost grows roughly with its logarithm, so the gap widens as the data grows. Build time: 139 s (141 inserts/s).

Example search, `oil prices fall`: 8.3 ms, 457 of 20,000 vectors checked, all top 5 results oil-price headlines (cosine similarity 0.77–0.83).

### Synthetic data, compared with FAISS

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

## Website

The FastAPI server also serves a small website (built files are in `web/dist`):

- **Search**: type a sentence, see the nearest headlines, and compare Proxima with brute force side by side: same results or not, time taken, and how much of the collection each one checked.
- **How it searches**: each HNSW layer drawn as a stacked plane (vectors flattened to 2D with PCA). A traced search animates across the layers: greedy hops on the upper layers, dashed drops between layers, and the wider search on layer 0.
- **Benchmarks**: recall against searches per second for every `ef` setting, read from `results/benchmark.json`.

```bash
uvicorn server.main:app --reload       # then open http://127.0.0.1:8000
```

To change the website, edit `web/src`, then rebuild (needs Node.js):

```bash
cd web
npm install
npm run dev      # live-reloading dev site on http://localhost:5173 (keep uvicorn running)
npm run build    # writes web/dist, which FastAPI serves
```

Stack: React + Vite, hand-written SVG for the graph and chart (no chart library), Inter and JetBrains Mono.

## Deployment

The live demo runs on Render's free tier (512 MB RAM). To fit, the deployed server embeds queries
with the same all-MiniLM-L6-v2 model exported to ONNX (`fastembed`) instead of PyTorch, and
brute-force search runs over the HNSW index's own vectors instead of a second copy. Measured on a
20,000-vector index: about 145 MB before the model, down from 372 MB.

- `render.yaml`: build and start commands, Python version, environment
- `deploy/render/requirements.txt`: the slim server dependencies
- `indexes/agnews/`: the saved demo index (about 38 MB) is committed so Render can load it

When hosted, insert/delete/save are locked automatically unless a `PROXIMA_API_KEY` secret is set,
so the public demo is read-only. `deploy/space/` and `scripts/deploy_space.py` deploy the same app
to a Hugging Face Docker Space instead (that needs a paid PRO account).

## HTTP API

```bash
pip install -e ".[api]"
uvicorn server.main:app --reload       # then open http://127.0.0.1:8000/docs
```

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/api/health` | Server status and item count |
| GET | `/api/stats` | Index settings, size, nodes per layer |
| POST | `/api/search` | Search by `text` or `vector`; `engine` = `proxima`, `brute_force` or `compare` |
| POST | `/api/items` | Insert an item (text is embedded on the server) |
| GET | `/api/items/{id}` | Fetch one item |
| DELETE | `/api/items/{id}` | Delete an item |
| POST | `/api/admin/save` | Write the index to disk |
| GET | `/api/graph` | 2D map of every layer, for the visualisation |
| POST | `/api/visualize` | One traced search with 2D positions for each step |
| GET | `/api/benchmark` | Latest benchmark results |

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"text": "oil prices fall", "k": 5, "engine": "compare"}'
```

`compare` runs the same query through Proxima and brute force and returns both result lists, the timings, the **recall** (share of the exact top-k Proxima found) and the **speedup**. Add `"category": "Sports"` to filter, or `"trace": true` to get the path the search took through each layer.

**Write protection:** set `PROXIMA_API_KEY` and every insert, delete and save must send a matching `X-API-Key` header. Searches stay open. **Concurrency:** one lock serialises all index operations, because the graph is plain Python lists and a search must never read a neighbour list while an insert is rewiring it. A readers-writer lock would allow parallel searches; that's a planned improvement.

## Features

- **HNSW index** with multi-layer graph, neighbour heuristic and link pruning
- **Metrics:** cosine, L2, inner product
- **Delete:** soft delete, so the node stays as a stepping stone and is never returned; the id can be reused
- **Metadata filters:** the search widens automatically if a filter removes too many results
- **Search stats and trace:** distance computations, nodes visited, and the path through each layer (powers the visualisation page)
- **Own on-disk format:** `vectors.npy`, `levels.npy`, `items.json`, `meta.json`, plus a custom binary `graph.bin`. Saves are written to a temp folder and swapped in, so a crash never leaves a half-written index.
- **Deterministic:** the same seed builds the same graph, even across save and load
- **Brute-force index** with the same API, used as ground truth
- **37 tests** covering recall against brute force, deletes, filters, persistence, corruption detection and every API endpoint

## Project layout

```
proxima/
  hnsw.py          the HNSW index
  brute.py         exact brute-force index (ground truth)
  storage.py       save / load and the graph.bin format
  distance.py      cosine, L2, inner product
server/
  app.py           FastAPI app: routes, locking, API key
  schemas.py       request / response models
  projection.py    PCA to 2D for the visualisation
  main.py          entry point (reads environment variables)
web/
  src/             React website (Search, How it searches, Benchmarks)
  dist/            built site, served by FastAPI
benchmarks/
  run_benchmark.py Proxima vs FAISS vs brute force
scripts/
  embed_dataset.py AG News -> sentence-transformers embeddings
  build_index.py   build and save the demo index
  search.py        type a sentence, get the nearest headlines
tests/
```

## Real data

```bash
pip install -e ".[embed,bench]"
python scripts/embed_dataset.py --n 20000         # AG News headlines -> data/
python benchmarks/run_benchmark.py --data data/embeddings.npy --n 19500 --queries 500
python scripts/build_index.py --out indexes/agnews
python scripts/search.py                          # try it: "oil prices fall"
python scripts/search.py --category Sports        # search one category only
```

## Roadmap

- [x] Core HNSW: insert, search, delete, filters
- [x] Persistence with custom binary graph format
- [x] Benchmark against FAISS and brute force
- [x] Benchmark on real embeddings (20k AG News headlines)
- [ ] Scale to 100k and tune M / ef_construction for higher recall
- [x] FastAPI service: search (with compare mode), insert, delete, stats, API-key protection
- [x] Website: Search with side-by-side compare, layer-hopping animation, benchmark chart
- [ ] Speed-up pass with Numba, with before/after numbers
- [x] Live deployment on Render (free tier, ONNX embeddings)

## Reference

Yu. A. Malkov, D. A. Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, IEEE TPAMI, 2018.

---

Built by **Gideon Zion Swer** · [LinkedIn](https://www.linkedin.com/in/gideon-zion-swer-89a84a292) · [GitHub](https://github.com/gideonswer)
