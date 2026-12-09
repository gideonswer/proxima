import numpy as np
import pytest


def clustered(n: int, dim: int, clusters: int = 20, seed: int = 0) -> np.ndarray:
    """Points grouped around random centres, which is closer to real embeddings than pure noise."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim)).astype(np.float32)
    labels = rng.integers(0, clusters, size=n)
    return (centres[labels] + 0.35 * rng.normal(size=(n, dim))).astype(np.float32)


@pytest.fixture
def data():
    return clustered(2000, 32, seed=1)


@pytest.fixture
def queries():
    return clustered(100, 32, seed=2)
