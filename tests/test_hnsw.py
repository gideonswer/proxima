import numpy as np
import pytest

from proxima import BruteForceIndex, HNSWIndex


def recall_at_k(hnsw, brute, queries, k=10, ef=None):
    found = 0
    for q in queries:
        truth = {h.id for h in brute.search(q, k)}
        got = {h.id for h in hnsw.search(q, k, ef=ef)}
        found += len(truth & got)
    return found / (k * len(queries))


@pytest.mark.parametrize("metric", ["cosine", "l2", "ip"])
def test_recall_matches_brute_force(metric, data, queries):
    if metric == "ip":
        # Inner product is not a true distance (a vector isn't always closest to itself),
        # so HNSW is only reliable with it on normalised vectors, which is how
        # embedding models are normally used.
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    hnsw = HNSWIndex(dim=32, metric=metric, M=12, ef_construction=100)
    brute = BruteForceIndex(dim=32, metric=metric)
    hnsw.add_items(data)
    brute.add_items(data)
    assert recall_at_k(hnsw, brute, queries, k=10, ef=64) >= 0.95


def test_higher_ef_does_not_hurt_recall(data, queries):
    hnsw = HNSWIndex(dim=32, M=8, ef_construction=64)
    brute = BruteForceIndex(dim=32)
    hnsw.add_items(data)
    brute.add_items(data)
    low = recall_at_k(hnsw, brute, queries, ef=10)
    high = recall_at_k(hnsw, brute, queries, ef=200)
    assert high >= low
    assert high >= 0.97


def test_finds_itself_first(data):
    hnsw = HNSWIndex(dim=32)
    hnsw.add_items(data)
    for i in range(0, 2000, 97):
        top = hnsw.search(data[i], k=1)[0]
        assert top.id == i
        assert top.distance == pytest.approx(0.0, abs=1e-5)


def test_results_sorted_and_k_respected(data):
    hnsw = HNSWIndex(dim=32)
    hnsw.add_items(data[:50])
    hits = hnsw.search(data[0], k=10)
    assert len(hits) == 10
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)
    assert len(hnsw.search(data[0], k=500)) == 50  # can't return more than we have


def test_empty_index_returns_nothing():
    assert HNSWIndex(dim=4).search([1, 2, 3, 4], k=5) == []


def test_metadata_and_string_ids():
    idx = HNSWIndex(dim=3)
    idx.add([1, 0, 0], id="apple", metadata={"kind": "fruit"})
    idx.add([0, 1, 0], id="car", metadata={"kind": "vehicle"})
    hit = idx.search([0.9, 0.1, 0], k=1)[0]
    assert hit.id == "apple" and hit.metadata == {"kind": "fruit"}
    assert "apple" in idx and len(idx) == 2


def test_duplicate_id_rejected():
    idx = HNSWIndex(dim=2)
    idx.add([1, 0], id=7)
    with pytest.raises(KeyError):
        idx.add([0, 1], id=7)


def test_bad_input_rejected():
    idx = HNSWIndex(dim=3)
    with pytest.raises(ValueError):
        idx.add([1, 2])  # wrong size
    with pytest.raises(ValueError):
        idx.add([0, 0, 0])  # zero vector with cosine
    with pytest.raises(ValueError):
        idx.add([1, float("nan"), 0])
    with pytest.raises(TypeError):
        idx.add([1, 0, 0], id=1.5)
    with pytest.raises(ValueError):
        HNSWIndex(dim=3, metric="manhattan")


def test_delete_hides_item_and_allows_reinsert(data):
    idx = HNSWIndex(dim=32)
    idx.add_items(data[:500])
    idx.delete(10)
    assert 10 not in idx and len(idx) == 499
    assert all(h.id != 10 for h in idx.search(data[10], k=20))
    with pytest.raises(KeyError):
        idx.delete(10)
    idx.add(data[10], id=10)
    assert idx.search(data[10], k=1)[0].id == 10


def test_delete_most_items_still_returns_k(data):
    idx = HNSWIndex(dim=32)
    idx.add_items(data[:300])
    for i in range(280):
        idx.delete(i)
    hits = idx.search(data[0], k=10)
    assert len(hits) == 10
    assert all(h.id >= 280 for h in hits)


def test_filter(data):
    meta = [{"group": "even" if i % 2 == 0 else "odd"} for i in range(1000)]
    idx = HNSWIndex(dim=32)
    brute = BruteForceIndex(dim=32)
    idx.add_items(data[:1000], metadatas=meta)
    brute.add_items(data[:1000], metadatas=meta)
    only_odd = lambda _id, m: m["group"] == "odd"
    hits = idx.search(data[0], k=10, filter=only_odd)
    assert len(hits) == 10 and all(h.id % 2 == 1 for h in hits)
    truth = {h.id for h in brute.search(data[0], k=10, filter=only_odd)}
    assert len(truth & {h.id for h in hits}) >= 9


def test_stats_and_trace(data):
    idx = HNSWIndex(dim=32)
    idx.add_items(data)
    hits, stats = idx.search_with_stats(data[5], k=5, trace=True)
    assert stats.total_vectors == 2000
    assert 0 < stats.distance_computations < 2000  # the whole point: we skip most vectors
    assert stats.trace[-1]["layer"] == 0
    assert [t["layer"] for t in stats.trace] == list(range(idx.max_level, -1, -1))


def test_level_distribution_is_exponential(data):
    idx = HNSWIndex(dim=32, M=16)
    idx.add_items(data)
    levels = idx.describe()["nodes_per_level"]
    assert levels[0] > 1700  # about 15/16 of nodes stay on layer 0
    assert idx.max_level >= 1


def test_same_seed_same_graph(data):
    a, b = HNSWIndex(dim=32, seed=3), HNSWIndex(dim=32, seed=3)
    a.add_items(data[:300])
    b.add_items(data[:300])
    assert a._links == b._links


def test_exact_search_matches_brute_force(data, queries):
    idx = HNSWIndex(dim=32)
    brute = BruteForceIndex(dim=32)
    idx.add_items(data[:500])
    brute.add_items(data[:500])
    idx.delete(7)
    brute.delete(7)
    for q in queries[:10]:
        a, stats = idx.exact_search_with_stats(q, k=10)
        b = brute.search(q, k=10)
        assert [h.id for h in a] == [h.id for h in b]
        assert stats.distance_computations == 499
    odd = lambda _id, m: _id % 2 == 1
    assert all(h.id % 2 == 1 for h in idx.exact_search_with_stats(queries[0], k=5, filter=odd)[0])
