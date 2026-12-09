"""Distance helpers shared by every index in Proxima.

All indexes store vectors as float32. For the "cosine" metric, vectors are
normalised to length 1 when they are added, so cosine distance becomes
1 - dot(a, b), which is much cheaper to compute.
"""

from __future__ import annotations

import numpy as np

METRICS = ("cosine", "l2", "ip")


def validate_metric(metric: str) -> str:
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    return metric


def prepare_vector(vector, dim: int, metric: str) -> np.ndarray:
    """Turn user input into a clean float32 vector of the right size."""
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    if v.shape[0] != dim:
        raise ValueError(f"expected a vector with {dim} values, got {v.shape[0]}")
    if not np.all(np.isfinite(v)):
        raise ValueError("vector contains NaN or infinite values")
    if metric == "cosine":
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            raise ValueError("a zero vector has no direction, so cosine distance is undefined")
        v = v / norm
    return v


def distances(query: np.ndarray, vectors: np.ndarray, metric: str) -> np.ndarray:
    """Distance from one query to many vectors. Smaller always means closer."""
    if metric == "cosine":
        return 1.0 - vectors @ query
    if metric == "ip":
        return -(vectors @ query)
    diff = vectors - query
    return np.einsum("ij,ij->i", diff, diff)  # squared L2
