from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union

ItemId = Union[int, str]


@dataclass
class Hit:
    """One search result."""

    id: ItemId
    distance: float
    metadata: dict[str, Any] | None = None


@dataclass
class SearchStats:
    """What a search cost. Used by the benchmark and the web demo."""

    distance_computations: int = 0
    nodes_visited: int = 0
    total_vectors: int = 0
    ef: int = 0
    trace: list[dict[str, Any]] | None = field(default=None)


def check_id(item_id) -> ItemId:
    # bool is a subclass of int; reject it so True/1 don't collide.
    if isinstance(item_id, bool) or not isinstance(item_id, (int, str)):
        raise TypeError(f"ids must be int or str, got {type(item_id).__name__}")
    return item_id
