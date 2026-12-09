"""Proxima's on-disk format.

An index is saved as a folder:

    meta.json      settings, entry point, random-generator state
    vectors.npy    float32 matrix (n_nodes, dim)
    levels.npy     int32 level of every node
    graph.bin      the links, in Proxima's own binary format (below)
    items.json     external ids, metadata, deleted nodes

graph.bin layout (little-endian):

    header   magic b"PRXG" | version u32 | n_nodes u32 | n_lists u64 | n_links u64
    lengths  u32 * n_lists   one entry per (node, layer), node-major, layer 0 first
    links    u32 * n_links   all neighbour lists concatenated in the same order

Files are written to a temporary folder first and swapped in at the end, so a
crash halfway through never leaves a half-written index behind.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
_MAGIC = b"PRXG"
_HEADER = struct.Struct("<4sIIQQ")


def save_hnsw(index, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    n = index._n
    rng_state = index._rng.getstate()
    meta = {
        "format": "proxima-hnsw",
        "format_version": FORMAT_VERSION,
        "dim": index.dim,
        "metric": index.metric,
        "M": index.M,
        "ef_construction": index.ef_construction,
        "ef_search": index.ef_search,
        "seed": index.seed,
        "entry": index._entry,
        "max_level": index._max_level,
        "n_nodes": n,
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.save(tmp / "vectors.npy", index._vectors[:n])
    np.save(tmp / "levels.npy", np.asarray(index._levels, dtype=np.int32))

    lengths = [len(layer) for node_links in index._links for layer in node_links]
    flat = [nb for node_links in index._links for layer in node_links for nb in layer]
    with open(tmp / "graph.bin", "wb") as f:
        f.write(_HEADER.pack(_MAGIC, FORMAT_VERSION, n, len(lengths), len(flat)))
        f.write(np.asarray(lengths, dtype="<u4").tobytes())
        f.write(np.asarray(flat, dtype="<u4").tobytes())

    items = {
        "ids": index._ids,
        "metadata": index._meta,
        "deleted": sorted(index._deleted),
    }
    (tmp / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def load_hnsw(path: Path):
    from .hnsw import HNSWIndex

    path = Path(path)
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"no Proxima index found at {path}")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "proxima-hnsw":
        raise ValueError("not a Proxima HNSW index")
    if meta["format_version"] > FORMAT_VERSION:
        raise ValueError(f"index format v{meta['format_version']} is newer than this Proxima (v{FORMAT_VERSION})")

    n = meta["n_nodes"]
    index = HNSWIndex(
        dim=meta["dim"],
        metric=meta["metric"],
        M=meta["M"],
        ef_construction=meta["ef_construction"],
        ef_search=meta["ef_search"],
        seed=meta["seed"],
        initial_capacity=max(n, 1),
    )
    vectors = np.load(path / "vectors.npy")
    levels = np.load(path / "levels.npy").tolist()
    if vectors.shape != (n, meta["dim"]) or len(levels) != n:
        raise ValueError("index files do not match each other (corrupted save?)")
    index._vectors[:n] = vectors

    raw = (path / "graph.bin").read_bytes()
    magic, version, n_nodes, n_lists, n_links = _HEADER.unpack_from(raw, 0)
    if magic != _MAGIC or n_nodes != n:
        raise ValueError("graph.bin is not a valid Proxima graph file")
    off = _HEADER.size
    lengths = np.frombuffer(raw, dtype="<u4", count=n_lists, offset=off)
    off += 4 * n_lists
    flat = np.frombuffer(raw, dtype="<u4", count=n_links, offset=off).tolist()
    if int(lengths.sum()) != n_links or n_lists != sum(lv + 1 for lv in levels):
        raise ValueError("graph.bin is corrupted")

    links: list[list[list[int]]] = []
    li = pos = 0
    lengths_list = lengths.tolist()
    for lvl in levels:
        node_links = []
        for _ in range(lvl + 1):
            length = lengths_list[li]
            node_links.append(flat[pos : pos + length])
            pos += length
            li += 1
        links.append(node_links)

    items = json.loads((path / "items.json").read_text(encoding="utf-8"))
    index._n = n
    index._levels = levels
    index._links = links
    index._ids = items["ids"]
    index._meta = items["metadata"]
    index._deleted = set(items["deleted"])
    index._id_to_node = {
        item_id: node for node, item_id in enumerate(index._ids) if node not in index._deleted
    }
    index._entry = meta["entry"]
    index._max_level = meta["max_level"]
    version_, internal, gauss = meta["rng_state"]
    index._rng.setstate((version_, tuple(internal), gauss))
    return index
