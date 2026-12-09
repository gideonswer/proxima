"""Entry point: reads settings from environment variables and builds the app.

Run locally:
    uvicorn server.main:app --reload

Environment variables (all optional):
    PROXIMA_INDEX       folder of the saved index        (default indexes/agnews)
    PROXIMA_BENCHMARK   benchmark results file           (default results/benchmark.json)
    PROXIMA_API_KEY     key required for insert/delete/save. When hosted (Render or
                        Hugging Face), writes are locked unless you set this secret.
    PROXIMA_MODEL       embedding model name (default all-MiniLM-L6-v2)
    PROXIMA_EMBEDDER    auto (default), sentence-transformers, or fastembed (ONNX)
    PROXIMA_MODEL_CACHE folder for downloaded fastembed models
"""

import logging
import os
import secrets
from pathlib import Path

from .app import Settings, create_app

HOSTED = bool(os.getenv("RENDER") or os.getenv("SPACE_ID"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")

app = create_app(
    Settings(
        index_path=Path(os.getenv("PROXIMA_INDEX", "indexes/agnews")),
        benchmark_path=Path(os.getenv("PROXIMA_BENCHMARK", "results/benchmark.json")),
        # When hosted (Render sets RENDER, Hugging Face sets SPACE_ID), never leave writes
        # open: without a configured key, use a random one nobody knows, so the demo is read-only.
        api_key=os.getenv("PROXIMA_API_KEY") or (secrets.token_hex(32) if HOSTED else None),
        model_name=os.getenv("PROXIMA_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        model_cache=os.getenv("PROXIMA_MODEL_CACHE") or None,
        embedder=os.getenv("PROXIMA_EMBEDDER", "auto"),
    )
)
