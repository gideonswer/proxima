"""HNSW (Hierarchical Navigable Small World) index, written from scratch.

The idea in one paragraph
-------------------------
Every vector becomes a node in a graph and is linked to its nearest
neighbours. Nodes are also given a random "level": most live only on layer 0,
fewer reach layer 1, even fewer layer 2, and so on. The top layers are sparse
(highways with long jumps), the bottom layer holds everyone (small lanes).
A search starts at the top, greedily walks towards the query, drops down a
layer, walks again, and finally does a wider search on layer 0. Instead of
comparing the query with every vector, it only looks at a few hundred.

Reference: Malkov & Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs" (2016).
"""

from __future__ import annotations

import heapq
import math
import random
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .distance import distances, prepare_vector, validate_metric
from .types import Hit, ItemId, SearchStats, check_id

FilterFn = Callable[[ItemId, "dict[str, Any] | None"], bool]


class HNSWIndex:
    """Approximate nearest-neighbour index.

    Parameters
    ----------
    dim:             length of every vector
    metric:          "cosine" (default), "l2" or "ip" (inner product)
    M:               links per node on upper layers (layer 0 gets 2*M)
    ef_construction: how wide the search is while inserting (higher = better graph, slower build)
    ef_search:       how wide the search is while querying (higher = better recall, slower search)
    seed:            makes level assignment repeatable
    """

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        seed: int = 42,
        initial_capacity: int = 1024,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = dim
        self.metric = validate_metric(metric)
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = max(ef_construction, M)
        self.ef_search = ef_search
        self.seed = seed
        self._mL = 1.0 / math.log(M)
        self._rng = random.Random(seed)

        self._vectors = np.zeros((max(initial_capacity, 1), dim), dtype=np.float32)
        self._n = 0  # number of nodes ever created (deleted ones stay in the graph)
        self._levels: list[int] = []
        self._links: list[list[list[int]]] = []  # _links[node][layer] -> neighbour nodes
        self._ids: list[ItemId] = []
        self._meta: list[dict[str, Any] | None] = []
        self._deleted: set[int] = set()
        self._id_to_node: dict[ItemId, int] = {}
        self._entry = -1
        self._max_level = -1

        # counters for the current operation
        self._dist_count = 0
        self._visited_count = 0

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self._id_to_node)

    def __contains__(self, item_id) -> bool:
        return item_id in self._id_to_node

    @property
    def count(self) -> int:
        return len(self._id_to_node)

    @property
    def max_level(self) -> int:
        return self._max_level

    def get(self, item_id: ItemId) -> tuple[np.ndarray, dict[str, Any] | None]:
        node = self._id_to_node[item_id]
        return self._vectors[node].copy(), self._meta[node]

    def ids(self) -> list[ItemId]:
        return list(self._id_to_node.keys())

    def node_table(self) -> tuple[list[ItemId], np.ndarray, list[int]]:
        """(ids, vectors, levels) for every live item, in insertion order."""
        alive = [n for n in range(self._n) if n not in self._deleted]
        return [self._ids[n] for n in alive], self._vectors[alive], [self._levels[n] for n in alive]

    def live_nodes(self) -> np.ndarray:
        """Internal positions of every item that hasn't been deleted."""
        alive = np.ones(self._n, dtype=bool)
        if self._deleted:
            alive[list(self._deleted)] = False
        return np.flatnonzero(alive)

    def levels_array(self) -> np.ndarray:
        return np.asarray(self._levels, dtype=np.int32)

    def level_of(self, item_id: ItemId) -> int:
        return self._levels[self._id_to_node[item_id]]

    def _ensure_capacity(self, needed: int) -> None:
        cap = self._vectors.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2)
        grown = np.zeros((new_cap, self.dim), dtype=np.float32)
        grown[: self._n] = self._vectors[: self._n]
        self._vectors = grown

    def _dists(self, query: np.ndarray, nodes: list[int]) -> np.ndarray:
        self._dist_count += len(nodes)
        return distances(query, self._vectors[nodes], self.metric)

    def _random_level(self) -> int:
        # Exponentially decaying: P(level >= L) = M^-L
        return int(-math.log(1.0 - self._rng.random()) * self._mL)

    # ------------------------------------------------------------ graph search
    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: list[tuple[float, int]],
        ef: int,
        layer: int,
        trace: list[int] | None = None,
    ) -> list[tuple[float, int]]:
        """Best-first search on one layer. Returns up to `ef` (distance, node) pairs, closest first."""
        visited = {node for _, node in entry_points}
        candidates = list(entry_points)  # min-heap: closest first
        heapq.heapify(candidates)
        results = [(-d, node) for d, node in entry_points]  # max-heap: furthest first
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            dist, node = heapq.heappop(candidates)
            if len(results) >= ef and dist > -results[0][0]:
                break  # every remaining candidate is worse than our worst result
            if trace is not None:
                trace.append(node)

            fresh = [nb for nb in self._links[node][layer] if nb not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            fresh_d = self._dists(query, fresh)
            worst = -results[0][0]
            for nb, d in zip(fresh, fresh_d.tolist()):
                if len(results) < ef or d < worst:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(results, (-d, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
                    worst = -results[0][0]

        self._visited_count += len(visited)
        return sorted((-d, node) for d, node in results)

    def _select_neighbors(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """The HNSW neighbour heuristic.

        Walk candidates from closest to furthest and keep one only if it is
        closer to the base node than to any neighbour already kept. This keeps
        links pointing in different directions instead of all into one cluster,
        which is what lets search escape local dead ends.
        """
        if len(candidates) <= m:
            return [node for _, node in candidates]
        selected: list[int] = []
        for dist, node in candidates:
            if len(selected) >= m:
                break
            if selected:
                to_selected = self._dists(self._vectors[node], selected)
                if np.any(to_selected < dist):
                    continue
            selected.append(node)
        return selected

    # ----------------------------------------------------------------- writes
    def add(self, vector, id: ItemId | None = None, metadata: dict[str, Any] | None = None) -> ItemId:
        """Insert one vector. Returns its id."""
        item_id = check_id(self._n if id is None else id)
        if item_id in self._id_to_node:
            raise KeyError(f"id {item_id!r} already exists; delete it first to replace it")
        query = prepare_vector(vector, self.dim, self.metric)

        node = self._n
        self._ensure_capacity(node + 1)
        self._vectors[node] = query
        level = self._random_level()
        self._levels.append(level)
        self._links.append([[] for _ in range(level + 1)])
        self._ids.append(item_id)
        self._meta.append(metadata)
        self._id_to_node[item_id] = node
        self._n += 1

        if self._entry == -1:  # first node ever
            self._entry, self._max_level = node, level
            return item_id

        entry = [(float(self._dists(query, [self._entry])[0]), self._entry)]

        # 1) Greedy descent through layers above the new node's level.
        for layer in range(self._max_level, level, -1):
            entry = self._search_layer(query, entry, 1, layer)[:1]

        # 2) On each layer the node lives on: find neighbours and link both ways.
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(query, entry, self.ef_construction, layer)
            neighbours = self._select_neighbors(found, self.M)
            self._links[node][layer] = neighbours
            max_links = self.M0 if layer == 0 else self.M
            for nb in neighbours:
                links = self._links[nb][layer]
                links.append(node)
                if len(links) > max_links:  # too many links: prune with the same heuristic
                    d = self._dists(self._vectors[nb], links)
                    ranked = sorted(zip(d.tolist(), links))
                    self._links[nb][layer] = self._select_neighbors(ranked, max_links)
            entry = found

        if level > self._max_level:
            self._entry, self._max_level = node, level
        return item_id

    def add_items(
        self,
        vectors,
        ids: Iterable[ItemId] | None = None,
        metadatas: Iterable[dict[str, Any] | None] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[ItemId]:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array (n, dim)")
        n = vectors.shape[0]
        ids = list(ids) if ids is not None else [None] * n
        metadatas = list(metadatas) if metadatas is not None else [None] * n
        if len(ids) != n or len(metadatas) != n:
            raise ValueError("vectors, ids and metadatas must have the same length")
        self._ensure_capacity(self._n + n)
        out = []
        for i in range(n):
            out.append(self.add(vectors[i], ids[i], metadatas[i]))
            if progress is not None and ((i + 1) % 1000 == 0 or i + 1 == n):
                progress(i + 1, n)
        return out

    def delete(self, item_id: ItemId) -> None:
        """Soft delete: the node stays in the graph as a stepping stone but is never returned."""
        node = self._id_to_node.pop(item_id)  # KeyError if missing
        self._deleted.add(node)
        self._meta[node] = None

    # ------------------------------------------------------------------ reads
    def search(
        self,
        vector,
        k: int = 10,
        ef: int | None = None,
        filter: FilterFn | None = None,
    ) -> list[Hit]:
        hits, _ = self.search_with_stats(vector, k, ef, filter)
        return hits

    def search_with_stats(
        self,
        vector,
        k: int = 10,
        ef: int | None = None,
        filter: FilterFn | None = None,
        trace: bool = False,
    ) -> tuple[list[Hit], SearchStats]:
        if k <= 0:
            raise ValueError("k must be positive")
        query = prepare_vector(vector, self.dim, self.metric)
        self._dist_count = 0
        self._visited_count = 0
        stats = SearchStats(total_vectors=self.count)
        if self.count == 0:
            return [], stats

        ef = max(ef or self.ef_search, k)
        trace_log: list[dict[str, Any]] | None = [] if trace else None

        entry = [(float(self._dists(query, [self._entry])[0]), self._entry)]
        for layer in range(self._max_level, 0, -1):
            path: list[int] | None = [] if trace else None
            entry = self._search_layer(query, entry, 1, layer, trace=path)[:1]
            if trace_log is not None:
                trace_log.append({"layer": layer, "nodes": [self._ids[n] for n in path]})

        # Layer 0. If deletions or a filter remove too many results, widen and retry.
        while True:
            base_path: list[int] | None = [] if trace else None
            found = self._search_layer(query, entry, ef, 0, trace=base_path)
            hits = []
            for d, node in found:
                if node in self._deleted:
                    continue
                item_id, meta = self._ids[node], self._meta[node]
                if filter is not None and not filter(item_id, meta):
                    continue
                hits.append(Hit(item_id, float(d), meta))
            if len(hits) >= k or ef >= self._n:
                break
            ef = min(ef * 2, self._n)

        if trace_log is not None:
            trace_log.append({"layer": 0, "nodes": [self._ids[n] for n in base_path]})
        stats.distance_computations = self._dist_count
        stats.nodes_visited = self._visited_count
        stats.ef = ef
        stats.trace = trace_log
        return hits[:k], stats

    def exact_search_with_stats(
        self,
        vector,
        k: int = 10,
        filter: FilterFn | None = None,
        **_ignored,
    ) -> tuple[list[Hit], SearchStats]:
        """Brute force over this index's own vectors: exact, no graph, no extra copy.

        Used as ground truth next to the HNSW search without storing the
        vectors twice.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        query = prepare_vector(vector, self.dim, self.metric)
        stats = SearchStats(total_vectors=self.count)
        if self.count == 0:
            return [], stats
        d = distances(query, self._vectors[: self._n], self.metric)
        if self._deleted:
            d[list(self._deleted)] = np.inf
        stats.distance_computations = stats.nodes_visited = self.count
        if filter is None:
            take = min(k, self.count)
            top = np.argpartition(d, take - 1)[:take]
            order = top[np.argsort(d[top], kind="stable")]
        else:
            order = np.argsort(d, kind="stable")
        hits: list[Hit] = []
        for node in order.tolist():
            if not np.isfinite(d[node]):
                break
            if filter is not None and not filter(self._ids[node], self._meta[node]):
                continue
            hits.append(Hit(self._ids[node], float(d[node]), self._meta[node]))
            if len(hits) == k:
                break
        return hits, stats

    def vectors_view(self) -> np.ndarray:
        """Read-only view of every stored vector (deleted ones included). No copy."""
        v = self._vectors[: self._n]
        v.flags.writeable = False
        return v

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        from .storage import save_hnsw

        save_hnsw(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "HNSWIndex":
        from .storage import load_hnsw

        return load_hnsw(Path(path))

    def describe(self) -> dict[str, Any]:
        per_level: dict[int, int] = {}
        for node, lvl in enumerate(self._levels):
            if node in self._deleted:
                continue
            per_level[lvl] = per_level.get(lvl, 0) + 1
        return {
            "type": "hnsw",
            "dim": self.dim,
            "metric": self.metric,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "count": self.count,
            "deleted": len(self._deleted),
            "max_level": self._max_level,
            "nodes_per_level": dict(sorted(per_level.items())),
        }
