"""Brute-force index: compares the query with every stored vector.

Slow on big data, but always 100% correct, so it is the ground truth that
the HNSW index is measured against.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .distance import distances, prepare_vector, validate_metric
from .types import Hit, ItemId, SearchStats, check_id


class BruteForceIndex:
    def __init__(self, dim: int, metric: str = "cosine", initial_capacity: int = 1024) -> None:
        self.dim = dim
        self.metric = validate_metric(metric)
        self._vectors = np.zeros((max(initial_capacity, 1), dim), dtype=np.float32)
        self._alive = np.zeros(max(initial_capacity, 1), dtype=bool)
        self._n = 0
        self._ids: list[ItemId] = []
        self._meta: list[dict[str, Any] | None] = []
        self._id_to_row: dict[ItemId, int] = {}

    def __len__(self) -> int:
        return len(self._id_to_row)

    @property
    def count(self) -> int:
        return len(self._id_to_row)

    def _ensure_capacity(self, needed: int) -> None:
        cap = self._vectors.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2)
        vecs = np.zeros((new_cap, self.dim), dtype=np.float32)
        vecs[: self._n] = self._vectors[: self._n]
        alive = np.zeros(new_cap, dtype=bool)
        alive[: self._n] = self._alive[: self._n]
        self._vectors, self._alive = vecs, alive

    def add(self, vector, id: ItemId | None = None, metadata: dict[str, Any] | None = None) -> ItemId:
        item_id = check_id(self._n if id is None else id)
        if item_id in self._id_to_row:
            raise KeyError(f"id {item_id!r} already exists")
        v = prepare_vector(vector, self.dim, self.metric)
        row = self._n
        self._ensure_capacity(row + 1)
        self._vectors[row] = v
        self._alive[row] = True
        self._ids.append(item_id)
        self._meta.append(metadata)
        self._id_to_row[item_id] = row
        self._n += 1
        return item_id

    def add_items(self, vectors, ids: Iterable[ItemId] | None = None, metadatas=None) -> list[ItemId]:
        vectors = np.asarray(vectors, dtype=np.float32)
        n = vectors.shape[0]
        ids = list(ids) if ids is not None else [None] * n
        metadatas = list(metadatas) if metadatas is not None else [None] * n
        self._ensure_capacity(self._n + n)
        return [self.add(vectors[i], ids[i], metadatas[i]) for i in range(n)]

    def delete(self, item_id: ItemId) -> None:
        row = self._id_to_row.pop(item_id)
        self._alive[row] = False
        self._meta[row] = None

    def search(self, vector, k: int = 10, filter=None) -> list[Hit]:
        hits, _ = self.search_with_stats(vector, k, filter=filter)
        return hits

    def search_with_stats(self, vector, k: int = 10, filter=None, **_ignored) -> tuple[list[Hit], SearchStats]:
        if k <= 0:
            raise ValueError("k must be positive")
        q = prepare_vector(vector, self.dim, self.metric)
        stats = SearchStats(total_vectors=self.count)
        if self.count == 0:
            return [], stats
        d = distances(q, self._vectors[: self._n], self.metric)
        d = np.where(self._alive[: self._n], d, np.inf)
        stats.distance_computations = stats.nodes_visited = self._n
        if filter is None:
            take = min(k, self.count)
            top = np.argpartition(d, take - 1)[:take]
            order = top[np.argsort(d[top], kind="stable")]
        else:
            order = np.argsort(d, kind="stable")
        hits = []
        for row in order.tolist():
            if not np.isfinite(d[row]):
                break
            if filter is not None and not filter(self._ids[row], self._meta[row]):
                continue
            hits.append(Hit(self._ids[row], float(d[row]), self._meta[row]))
            if len(hits) == k:
                break
        return hits, stats
