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

from proxima import BruteForceIndex, HNSWIndex

from .schemas import (
    EngineResult,
    InsertRequest,
    InsertResponse,
    ItemOut,
    Result,
    SearchRequest,
    SearchResponse,
    SearchStatsOut,
)

log = logging.getLogger("proxima.server")


class Embedder(Protocol):
    dim: int

    def encode(self, text: str) -> np.ndarray: ...


class SentenceEmbedder:
    """all-MiniLM-L6-v2 on CPU, the same model used to build the index."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True).astype(np.float32)


@dataclass
class Settings:
    index_path: Path = Path("indexes/agnews")
    benchmark_path: Path = Path("results/benchmark.json")
    web_dir: Path = Path("web/dist")
    api_key: Optional[str] = None
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or Settings()
    if embedder is None:
        embedder = SentenceEmbedder(settings.model_name)

    # ---- load or create the index, and mirror it into a brute-force index ----
    if (settings.index_path / "meta.json").exists():
        index = HNSWIndex.load(settings.index_path)
        log.info("Loaded %s items from %s", index.count, settings.index_path)
    else:
        index = HNSWIndex(dim=embedder.dim, metric="cosine")
        log.warning("No index at %s; starting empty", settings.index_path)
    if index.dim != embedder.dim:
        raise RuntimeError(f"index has {index.dim} dims but the embedding model makes {embedder.dim}")

    brute = BruteForceIndex(dim=index.dim, metric=index.metric, initial_capacity=max(index.count, 1))
    if index.count:
        ids = index.ids()
        pairs = [index.get(i) for i in ids]
        brute.add_items(np.stack([v for v, _ in pairs]), ids=ids, metadatas=[m for _, m in pairs])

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
            brute.add(vec, id=item_id, metadata=meta or None)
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
            brute.delete(real_id)
            return {"deleted": real_id, "count": index.count}

    @app.post("/api/admin/save", dependencies=[Depends(require_key)])
    def save():
        with lock:
            t = time.perf_counter()
            index.save(settings.index_path)
        return {"saved_to": str(settings.index_path), "count": index.count,
                "seconds": round(time.perf_counter() - t, 2)}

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
