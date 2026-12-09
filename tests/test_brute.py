import numpy as np

from proxima import BruteForceIndex


def test_exact_top_k(data):
    idx = BruteForceIndex(dim=32, metric="l2")
    idx.add_items(data)
    q = data[7]
    d = ((data - q) ** 2).sum(axis=1)
    expected = np.argsort(d, kind="stable")[:10].tolist()
    assert [h.id for h in idx.search(q, k=10)] == expected


def test_delete_and_filter(data):
    idx = BruteForceIndex(dim=32)
    idx.add_items(data[:100], metadatas=[{"i": i} for i in range(100)])
    idx.delete(0)
    hits = idx.search(data[0], k=5, filter=lambda _id, m: m["i"] % 2 == 0)
    assert all(h.id != 0 and h.id % 2 == 0 for h in hits)
    assert len(idx) == 99
