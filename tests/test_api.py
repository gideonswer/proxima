import hashlib

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from proxima import HNSWIndex  # noqa: E402
from server.app import Settings, create_app  # noqa: E402

DIM = 32


class FakeEmbedder:
    """Bag of words: each word gets a fixed random vector, so shared words = similar texts."""

    dim = DIM
    model_name = "fake-bag-of-words"

    def encode(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for word in text.lower().split():
            seed = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
            v += np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
        return v / (np.linalg.norm(v) or 1.0)


HEADLINES = [
    ("oil prices fall sharply", "Business"),
    ("oil prices rise again", "Business"),
    ("stocks rally on bank earnings", "Business"),
    ("india wins cricket test match", "Sports"),
    ("australia wins cricket series", "Sports"),
    ("football club signs new striker", "Sports"),
    ("new smartphone launch by nokia", "Sci/Tech"),
    ("samsung phone with hard drive", "Sci/Tech"),
    ("election results announced today", "World"),
    ("peace talks resume in the region", "World"),
]


@pytest.fixture
def make_client(tmp_path):
    def _make(api_key=None, with_bench=False):
        emb = FakeEmbedder()
        idx = HNSWIndex(dim=DIM, M=4, ef_construction=20)
        for i, (text, cat) in enumerate(HEADLINES):
            idx.add(emb.encode(text), id=i, metadata={"text": text, "category": cat})
        idx.save(tmp_path / "idx")
        bench = tmp_path / "bench.json"
        if with_bench:
            bench.write_text('{"n": 10}')
        settings = Settings(index_path=tmp_path / "idx", benchmark_path=bench,
                            web_dir=tmp_path / "no-web", api_key=api_key)
        return TestClient(create_app(settings, embedder=emb))

    return _make


def test_health_and_stats(make_client):
    c = make_client()
    assert c.get("/api/health").json() == {"status": "ok", "count": 10}
    s = c.get("/api/stats").json()
    assert s["count"] == 10 and s["dim"] == DIM and s["writes_protected"] is False


def test_search_text(make_client):
    r = make_client().post("/api/search", json={"text": "oil prices fall", "k": 3})
    assert r.status_code == 200
    body = r.json()
    top = body["proxima"]["results"][0]
    assert top["text"] == "oil prices fall sharply" and top["category"] == "Business"
    assert top["score"] == pytest.approx(1 - top["distance"], abs=1e-4)
    assert body["proxima"]["stats"]["total_vectors"] == 10
    assert "brute_force" not in body


def test_search_category_filter(make_client):
    r = make_client().post("/api/search", json={"text": "wins", "k": 5, "category": "Sports"})
    assert all(x["category"] == "Sports" for x in r.json()["proxima"]["results"])


def test_compare_mode(make_client):
    body = make_client().post("/api/search", json={"text": "cricket", "k": 3, "engine": "compare"}).json()
    assert len(body["proxima"]["results"]) == 3 and len(body["brute_force"]["results"]) == 3
    assert 0 <= body["recall"] <= 1 and body["speedup"] > 0
    assert body["brute_force"]["stats"]["distance_computations"] == 10


def test_trace(make_client):
    body = make_client().post("/api/search", json={"text": "phone", "trace": True}).json()
    trace = body["proxima"]["trace"]
    assert trace[-1]["layer"] == 0 and len(trace[-1]["nodes"]) > 0


def test_search_validation(make_client):
    c = make_client()
    assert c.post("/api/search", json={}).status_code == 422
    assert c.post("/api/search", json={"text": "a", "vector": [0.1] * DIM}).status_code == 422
    assert c.post("/api/search", json={"vector": [0.1, 0.2]}).status_code == 422
    assert c.post("/api/search", json={"text": "  "}).status_code == 422
    assert c.post("/api/search", json={"text": "x", "k": 0}).status_code == 422


def test_insert_get_delete(make_client):
    c = make_client()
    r = c.post("/api/items", json={"text": "meghalaya tourism grows", "category": "World", "metadata": {"source": "test"}})
    assert r.status_code == 201
    new_id = r.json()["id"]
    assert r.json()["count"] == 11

    item = c.get(f"/api/items/{new_id}").json()
    assert item["text"] == "meghalaya tourism grows" and item["metadata"] == {"source": "test"}

    hits = c.post("/api/search", json={"text": "meghalaya tourism", "k": 1, "engine": "compare"}).json()
    assert hits["proxima"]["results"][0]["id"] == new_id
    assert hits["brute_force"]["results"][0]["id"] == new_id  # both engines stay in sync

    assert c.delete(f"/api/items/{new_id}").json()["count"] == 10
    assert c.get(f"/api/items/{new_id}").status_code == 404
    assert c.delete(f"/api/items/{new_id}").status_code == 404


def test_int_ids_from_url(make_client):
    c = make_client()
    assert c.get("/api/items/3").json()["text"] == "india wins cricket test match"
    assert c.post("/api/items", json={"id": 3, "text": "dup"}).status_code == 409


def test_api_key_protects_writes(make_client):
    c = make_client(api_key="secret")
    assert c.post("/api/items", json={"text": "x"}).status_code == 401
    assert c.post("/api/items", json={"text": "x"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/api/items", json={"text": "x"}, headers={"X-API-Key": "secret"}).status_code == 201
    assert c.delete("/api/items/0").status_code == 401
    assert c.post("/api/admin/save").status_code == 401
    # reads stay open
    assert c.post("/api/search", json={"text": "oil"}).status_code == 200


def test_save_persists(make_client, tmp_path):
    c = make_client()
    c.post("/api/items", json={"id": "new", "text": "saved item"})
    assert c.post("/api/admin/save").json()["count"] == 11
    assert "new" in HNSWIndex.load(tmp_path / "idx")


def test_benchmark_endpoint(make_client):
    assert make_client().get("/api/benchmark").status_code == 404
    assert make_client(with_bench=True).get("/api/benchmark").json() == {"n": 10}


def test_graph(make_client):
    g = make_client().get("/api/graph").json()
    assert g["count"] == 10
    assert [l["layer"] for l in g["layers"]] == list(range(g["max_level"], -1, -1))
    base = g["layers"][-1]
    assert base["total"] == 10 and len(base["points"]) == 10
    assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in base["points"])


def test_visualize(make_client):
    c = make_client()
    v = c.post("/api/visualize", json={"text": "oil prices fall", "k": 3}).json()
    assert v["results"][0]["text"] == "oil prices fall sharply"
    assert len(v["results"]) == 3 and "x" in v["results"][0]
    assert v["path"][-1]["layer"] == 0 and len(v["path"][-1]["nodes"]) > 0
    assert 0 <= v["query_point"]["x"] <= 1
    assert c.post("/api/visualize", json={}).status_code == 422


def test_graph_refreshes_after_insert(make_client):
    c = make_client()
    assert c.get("/api/graph").json()["count"] == 10
    c.post("/api/items", json={"text": "new item here"})
    assert c.get("/api/graph").json()["count"] == 11
