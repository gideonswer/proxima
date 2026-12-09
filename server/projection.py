"""Flatten 384-dim vectors to 2D for the visualisation, using PCA.

PCA finds the two directions in which the vectors vary the most and projects
everything onto them. Nearby points in 2D are not always neighbours in 384D,
but the overall layout (clusters of similar headlines) survives, which is
enough to watch a search walk across the map.
"""

from __future__ import annotations

import numpy as np


class Projector:
    def __init__(self, vectors: np.ndarray, sample: int = 5000, seed: int = 0) -> None:
        dim = vectors.shape[1] if vectors.ndim == 2 else 2
        if len(vectors) < 3:
            self.mean = np.zeros(dim, dtype=np.float32)
            self.components = np.eye(2, dim, dtype=np.float32)
            self.lo, self.hi = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
            return
        rng = np.random.default_rng(seed)
        fit = vectors if len(vectors) <= sample else vectors[rng.choice(len(vectors), sample, replace=False)]
        self.mean = fit.mean(axis=0)
        _, _, vt = np.linalg.svd(fit - self.mean, full_matrices=False)
        self.components = vt[:2].astype(np.float32)
        raw = (fit - self.mean) @ self.components.T
        # Scale so the middle 98% of points fill the unit square; outliers get clipped to the edge.
        self.lo = np.percentile(raw, 1, axis=0)
        self.hi = np.percentile(raw, 99, axis=0)
        self.hi = np.where(self.hi - self.lo < 1e-9, self.lo + 1.0, self.hi)

    def __call__(self, vectors: np.ndarray) -> np.ndarray:
        """Map (n, dim) or (dim,) vectors to coordinates in [0, 1]."""
        single = vectors.ndim == 1
        v = vectors.reshape(1, -1) if single else vectors
        xy = ((v - self.mean) @ self.components.T - self.lo) / (self.hi - self.lo)
        xy = np.clip(xy, 0.0, 1.0)
        return xy[0] if single else xy
