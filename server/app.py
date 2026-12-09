"""Proxima HTTP API.

Endpoints
---------
GET    /api/health          is the server up
GET    /api/stats           index settings, size, nodes per layer
POST   /api/search          search by text or vector; engine = proxima | brute_force | compare
POST   /api/items           insert an item              (needs X-API-Key if one is set)
GET    /api/items/{id}      fetch one item
DELETE /api/items/{id}      delete an item              (needs X-API-Key if one is set)
POST   /api/admin/save      write the index to disk     (needs X-API-Key if one is set)
GET    /api/graph           2D map of every layer (for the visualisation)
POST   /api/visualize       one traced search with 2D positions for each step
GET    /api/benchmark       latest benchmark results (results/benchmark.json)

Interactive docs: /docs
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from proxima import HNSWIndex

from .projection import Projector
from .schemas import (
    EngineResult,
    InsertRequest,
    InsertResponse,
    ItemOut,
    Result,
    SearchRequest,
    SearchResponse,
    SearchStatsOut,
    VisualizeRequest,
)

log = logging.getLogger("proxima.server")


class Embedder(Protocol):
    dim: int

    def encode(self, text: str) -> np.ndarray: ...


class SentenceEmbedder:
    """all-MiniLM-L6-v2 through PyTorch (sentence-transformers). Used locally."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True).astype(np.float32)


class FastEmbedder:
    """The same all-MiniLM-L6-v2 model exported to ONNX (fastembed). No PyTorch,
    a fraction of the memory, which is what lets the demo fit a 512 MB server."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.model_name = f"{model_name} (ONNX)"
        self._model = TextEmbedding(model_name, cache_dir=cache_dir, threads=1)
        self.dim = len(self.encode("dimension check"))

    def encode(self, text: str) -> np.ndarray:
        v = np.asarray(next(iter(self._model.embed([text]))), dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v


def default_embedder(model_name: str, cache_dir: str | None = None, kind: str = "auto") -> Embedder:
    """sentence-transformers if installed (local dev), otherwise fastembed (deployment)."""
    if kind in ("auto", "sentence-transformers"):
        try:
            return SentenceEmbedder(model_name)
        except ImportError:
            if kind != "auto":
                raise
    return FastEmbedder(model_name, cache_dir)


class _ExactEngine:
    """Brute force over the HNSW index's own vectors, so nothing is stored twice."""

    def __init__(self, index: HNSWIndex) -> None:
        self._index = index

    def search_with_stats(self, vector, k, **kwargs):
        return self._index.exact_search_with_stats(vector, k, **kwargs)


@dataclass
class Settings:
    index_path: Path = Path("indexes/agnews")
    benchmark_path: Path = Path("results/benchmark.json")
    web_dir: Path = Path("web/dist")
    api_key: Optional[str] = None
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_cache: Optional[str] = None
    embedder: str = "auto"


def _release_memory() -> None:
    """Hand freed memory back to the OS after startup (Linux only, harmless elsewhere)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or Settings()
    if embedder is None:
        embedder = default_embedder(settings.model_name, settings.model_cache, settings.embedder)

    # ---- load or create the index, and mirror it into a brute-force index ----
    if (settings.index_path / "meta.json").exists():
        index = HNSWIndex.load(settings.index_path)
        log.info("Loaded %s items from %s", index.count, settings.index_path)
    else:
        index = HNSWIndex(dim=embedder.dim, metric="cosine")
        log.warning("No index at %s; starting empty", settings.index_path)
    if index.dim != embedder.dim:
        raise RuntimeError(f"index has {index.dim} dims but the embedding model makes {embedder.dim}")

    brute = _ExactEngine(index)

    # 2D map for the visualisation page, fitted once at startup on a sample.
    projector = Projector(index.vectors_view())
    graph_cache: dict[str, Any] = {}
    _release_memory()

    # One lock for everything. The graph is plain Python lists, so a search
    # running while an insert rewires links could read a half-updated list.
    lock = threading.Lock()
    if not settings.api_key:
        log.warning("PROXIMA_API_KEY is not set: anyone can insert and delete. Fine locally, not online.")

    app = FastAPI(
        title="Proxima",
        version="0.1.0",
        description="A vector database built from scratch around an HNSW index.",
        docs_url="/docs",
        redoc_url=None,
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.index, app.state.brute, app.state.settings = index, brute, settings

    # ------------------------------------------------------------- helpers
    def require_key(x_api_key: Optional[str] = Header(None)) -> None:
        if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def resolve_id(raw: str):
        if raw in index:
            return raw
        try:
            as_int = int(raw)
        except ValueError:
            as_int = None
        if as_int is not None and as_int in index:
            return as_int
        raise HTTPException(404, f"no item with id {raw!r}")

    def to_vector(text: Optional[str], vector: Optional[list[float]]) -> np.ndarray:
        if vector is not None:
            if len(vector) != index.dim:
                raise HTTPException(422, f"vector must have {index.dim} values, got {len(vector)}")
            return np.asarray(vector, dtype=np.float32)
        return embedder.encode(text)

    def split_meta(meta: Optional[dict[str, Any]]):
        if not meta:
            return None, None, None
        extra = {k: v for k, v in meta.items() if k not in ("text", "category")}
        return meta.get("text"), meta.get("category"), extra or None

    def to_result(hit) -> Result:
        text, category, extra = split_meta(hit.metadata)
        score = 1.0 - hit.distance if index.metric == "cosine" else -hit.distance
        return Result(id=hit.id, score=round(score, 5), distance=round(hit.distance, 6),
                      text=text, category=category, metadata=extra)

    def run(engine_name: str, engine, vec, req: SearchRequest, flt) -> EngineResult:
        kwargs: dict[str, Any] = {"filter": flt}
        if engine_name == "proxima":
            kwargs.update(ef=req.ef, trace=req.trace)
        t = time.perf_counter()
        hits, stats = engine.search_with_stats(vec, req.k, **kwargs)
        ms = (time.perf_counter() - t) * 1000
        total = stats.total_vectors or 1
        return EngineResult(
            engine=engine_name,
            results=[to_result(h) for h in hits],
            stats=SearchStatsOut(
                ms=round(ms, 3),
                distance_computations=stats.distance_computations,
                total_vectors=stats.total_vectors,
                percent_checked=round(100 * stats.distance_computations / total, 2),
                ef=stats.ef or None,
            ),
            trace=stats.trace,
        )

    # ------------------------------------------------------------- routes
    @app.get("/api/health")
    def health():
        return {"status": "ok", "count": index.count}

    @app.get("/api/stats")
    def stats():
        with lock:
            info = index.describe()
        info["writes_protected"] = bool(settings.api_key)
        info["embedding_model"] = getattr(embedder, "model_name", type(embedder).__name__)
        return info

    @app.post("/api/search", response_model=SearchResponse, response_model_exclude_none=True)
    def search(req: SearchRequest):
        vec = to_vector(req.text, req.vector)  # embed outside the lock: it's the slow part
        flt = (lambda _id, m: bool(m) and m.get("category") == req.category) if req.category else None
        out = SearchResponse(query=req.text, k=req.k)
        try:
            with lock:
                if req.engine in ("proxima", "compare"):
                    out.proxima = run("proxima", index, vec, req, flt)
                if req.engine in ("brute_force", "compare"):
                    out.brute_force = run("brute_force", brute, vec, req, flt)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if req.engine == "compare":
            exact = {r.id for r in out.brute_force.results}
            found = {r.id for r in out.proxima.results}
            out.recall = round(len(exact & found) / len(exact), 4) if exact else 1.0
            out.speedup = round(out.brute_force.stats.ms / max(out.proxima.stats.ms, 1e-6), 2)
        return out

    @app.post("/api/items", response_model=InsertResponse, status_code=201, dependencies=[Depends(require_key)])
    def insert(req: InsertRequest):
        vec = to_vector(req.text, req.vector)
        meta = dict(req.metadata or {})
        if req.text is not None:
            meta["text"] = req.text
        if req.category is not None:
            meta["category"] = req.category
        item_id = req.id if req.id is not None else uuid.uuid4().hex[:12]
        with lock:
            if item_id in index:
                raise HTTPException(409, f"id {item_id!r} already exists")
            try:
                index.add(vec, id=item_id, metadata=meta or None)
            except (ValueError, TypeError) as e:
                raise HTTPException(422, str(e))
            graph_cache.clear()
            return InsertResponse(id=item_id, count=index.count)

    @app.get("/api/items/{item_id}", response_model=ItemOut, response_model_exclude_none=True)
    def get_item(item_id: str):
        with lock:
            real_id = resolve_id(item_id)
            _, meta = index.get(real_id)
        text, category, extra = split_meta(meta)
        return ItemOut(id=real_id, text=text, category=category, metadata=extra)

    @app.delete("/api/items/{item_id}", dependencies=[Depends(require_key)])
    def delete_item(item_id: str):
        with lock:
            real_id = resolve_id(item_id)
            index.delete(real_id)
            graph_cache.clear()
            return {"deleted": real_id, "count": index.count}

    @app.post("/api/admin/save", dependencies=[Depends(require_key)])
    def save():
        with lock:
            t = time.perf_counter()
            index.save(settings.index_path)
        return {"saved_to": str(settings.index_path), "count": index.count,
                "seconds": round(time.perf_counter() - t, 2)}

    @app.get("/api/graph")
    def graph(sample: int = 1500):
        """Every node on the upper layers, plus a sample of layer 0, as 2D points."""
        sample = max(100, min(sample, 5000))
        key = f"s{sample}"
        with lock:
            if key not in graph_cache:
                vecs = index.vectors_view()
                live = index.live_nodes()
                levels_arr = index.levels_array()[live]
                layers = []
                for layer in range(max(index.max_level, 0), -1, -1):
                    members = live[levels_arr >= layer]
                    total = int(len(members))
                    if layer == 0 and total > sample:
                        members = np.sort(np.random.default_rng(0).choice(members, sample, replace=False))
                    xy = np.round(projector(vecs[members]), 4) if total else np.zeros((0, 2))
                    layers.append({"layer": layer, "total": total, "points": xy.tolist()})
                graph_cache[key] = {"count": index.count, "max_level": index.max_level, "layers": layers}
            return graph_cache[key]

    @app.post("/api/visualize")
    def visualize(req: VisualizeRequest):
        """Run one traced search and return the path it took, with 2D positions for every step."""
        vec = to_vector(req.text, req.vector)
        with lock:
            if index.count == 0:
                raise HTTPException(409, "the index is empty")
            t = time.perf_counter()
            hits, stats = index.search_with_stats(vec, req.k, ef=req.ef, trace=True)
            ms = (time.perf_counter() - t) * 1000

            def point(item_id):
                if item_id not in index:
                    return None  # deleted node used as a stepping stone
                v, meta = index.get(item_id)
                x, y = projector(v)
                return {"id": item_id, "x": round(float(x), 4), "y": round(float(y), 4),
                        "text": (meta or {}).get("text")}

            path = []
            for step in stats.trace:
                pts = [p for p in (point(i) for i in step["nodes"]) if p is not None]
                path.append({"layer": step["layer"], "nodes": pts})
            results = []
            for h in hits:
                p = point(h.id)
                p["score"] = round(1.0 - h.distance, 5) if index.metric == "cosine" else round(-h.distance, 5)
                p["category"] = (h.metadata or {}).get("category")
                results.append(p)
        qx, qy = projector(prepare_query(vec))
        return {
            "query": req.text,
            "query_point": {"x": round(float(qx), 4), "y": round(float(qy), 4)},
            "path": path,
            "results": results,
            "stats": {"ms": round(ms, 3), "distance_computations": stats.distance_computations,
                      "total_vectors": stats.total_vectors, "ef": stats.ef,
                      "percent_checked": round(100 * stats.distance_computations / max(stats.total_vectors, 1), 2)},
        }

    def prepare_query(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        if index.metric == "cosine":
            n = float(np.linalg.norm(v))
            v = v / n if n else v
        return v

    @app.get("/api/benchmark")
    def benchmark():
        if not settings.benchmark_path.exists():
            raise HTTPException(404, "no benchmark results yet; run benchmarks/run_benchmark.py")
        return json.loads(settings.benchmark_path.read_text(encoding="utf-8"))

    # The built website (later) is served from the same server.
    if settings.web_dir.exists():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    else:
        @app.get("/")
        def root():
            return {"name": "Proxima", "docs": "/docs", "stats": "/api/stats"}

    return app
