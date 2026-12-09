"""Request and response shapes for the Proxima API."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

ItemId = Union[int, str]
Engine = Literal["proxima", "brute_force", "compare"]


class SearchRequest(BaseModel):
    text: Optional[str] = Field(None, description="Sentence to search for (embedded on the server)")
    vector: Optional[list[float]] = Field(None, description="Or send your own embedding")
    k: int = Field(10, ge=1, le=100)
    ef: Optional[int] = Field(None, ge=1, le=2000, description="Search width; higher = more accurate, slower")
    category: Optional[str] = Field(None, description="Only return items whose metadata.category matches")
    engine: Engine = "proxima"
    trace: bool = Field(False, description="Return the path the search took through each layer")

    @model_validator(mode="after")
    def text_or_vector(self):
        if (self.text is None) == (self.vector is None):
            raise ValueError("send exactly one of 'text' or 'vector'")
        if self.text is not None and not self.text.strip():
            raise ValueError("'text' is empty")
        return self


class VisualizeRequest(BaseModel):
    text: Optional[str] = None
    vector: Optional[list[float]] = None
    k: int = Field(5, ge=1, le=20)
    ef: Optional[int] = Field(None, ge=1, le=500)

    @model_validator(mode="after")
    def text_or_vector(self):
        if (self.text is None) == (self.vector is None):
            raise ValueError("send exactly one of 'text' or 'vector'")
        if self.text is not None and not self.text.strip():
            raise ValueError("'text' is empty")
        return self


class Result(BaseModel):
    id: ItemId
    score: float = Field(description="Similarity: 1 = identical, 0 = unrelated (cosine)")
    distance: float
    text: Optional[str] = None
    category: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


class SearchStatsOut(BaseModel):
    ms: float
    distance_computations: int
    total_vectors: int
    percent_checked: float
    ef: Optional[int] = None


class EngineResult(BaseModel):
    engine: str
    results: list[Result]
    stats: SearchStatsOut
    trace: Optional[list[dict[str, Any]]] = None


class SearchResponse(BaseModel):
    query: Optional[str]
    k: int
    proxima: Optional[EngineResult] = None
    brute_force: Optional[EngineResult] = None
    recall: Optional[float] = Field(None, description="In compare mode: share of the exact top-k that Proxima found")
    speedup: Optional[float] = Field(None, description="In compare mode: brute-force time / Proxima time")


class InsertRequest(BaseModel):
    id: Optional[ItemId] = None
    text: Optional[str] = None
    vector: Optional[list[float]] = None
    category: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def needs_content(self):
        if self.text is None and self.vector is None:
            raise ValueError("send 'text', 'vector', or both")
        return self


class InsertResponse(BaseModel):
    id: ItemId
    count: int


class ItemOut(BaseModel):
    id: ItemId
    text: Optional[str] = None
    category: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None
