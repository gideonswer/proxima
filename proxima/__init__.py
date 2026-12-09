"""Proxima: a vector database built from scratch around an HNSW index."""

from .brute import BruteForceIndex
from .hnsw import HNSWIndex
from .types import Hit, SearchStats

__all__ = ["HNSWIndex", "BruteForceIndex", "Hit", "SearchStats"]
__version__ = "0.1.0"
