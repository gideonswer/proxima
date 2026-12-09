import json

import numpy as np
import pytest

from proxima import HNSWIndex


def test_save_load_round_trip(tmp_path, data, queries):
    idx = HNSWIndex(dim=32, M=10)
    idx.add_items(data[:800], metadatas=[{"n": i} for i in range(800)])
    idx.delete(3)
    idx.add(data[3], id="three", metadata={"name": "re-added"})
    idx.save(tmp_path / "idx")

    loaded = HNSWIndex.load(tmp_path / "idx")
    assert loaded.describe() == idx.describe()
    assert 3 not in loaded and "three" in loaded
    for q in queries[:20]:
        assert [(h.id, round(h.distance, 6), h.metadata) for h in idx.search(q, k=10)] == [
            (h.id, round(h.distance, 6), h.metadata) for h in loaded.search(q, k=10)
        ]


def test_loaded_index_keeps_growing_identically(tmp_path, data):
    a = HNSWIndex(dim=32)
    a.add_items(data[:400])
    a.save(tmp_path / "a")
    b = HNSWIndex.load(tmp_path / "a")
    a.add_items(data[400:600], ids=range(400, 600))
    b.add_items(data[400:600], ids=range(400, 600))
    assert a._links == b._links  # same random levels after reload


def test_overwrite_existing_save(tmp_path, data):
    idx = HNSWIndex(dim=32)
    idx.add_items(data[:10])
    idx.save(tmp_path / "x")
    idx.add_items(data[10:20], ids=range(10, 20))
    idx.save(tmp_path / "x")
    assert len(HNSWIndex.load(tmp_path / "x")) == 20
    assert not (tmp_path / "x.tmp").exists()


def test_missing_and_corrupted(tmp_path, data):
    with pytest.raises(FileNotFoundError):
        HNSWIndex.load(tmp_path / "nothing")
    idx = HNSWIndex(dim=32)
    idx.add_items(data[:50])
    idx.save(tmp_path / "c")
    graph = tmp_path / "c" / "graph.bin"
    graph.write_bytes(b"JUNK" + graph.read_bytes()[4:])
    with pytest.raises(ValueError):
        HNSWIndex.load(tmp_path / "c")


def test_files_are_what_the_docs_say(tmp_path, data):
    idx = HNSWIndex(dim=32)
    idx.add_items(data[:20])
    idx.save(tmp_path / "f")
    names = sorted(p.name for p in (tmp_path / "f").iterdir())
    assert names == ["graph.bin", "items.json", "levels.npy", "meta.json", "vectors.npy"]
    meta = json.loads((tmp_path / "f" / "meta.json").read_text())
    assert meta["format_version"] == 1 and meta["n_nodes"] == 20
    assert np.load(tmp_path / "f" / "vectors.npy").dtype == np.float32
