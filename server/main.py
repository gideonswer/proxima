"""Entry point: reads settings from environment variables and builds the app.

Run locally:
    uvicorn server.main:app --reload

Environment variables (all optional):
    PROXIMA_INDEX       folder of the saved index        (default indexes/agnews)
    PROXIMA_BENCHMARK   benchmark results file           (default results/benchmark.json)
    PROXIMA_API_KEY     key required for insert/delete/save; set this when deployed
    PROXIMA_MODEL       sentence-transformers model name (default all-MiniLM-L6-v2)
"""

import logging
import os
from pathlib import Path

from .app import Settings, create_app

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")

app = create_app(
    Settings(
        index_path=Path(os.getenv("PROXIMA_INDEX", "indexes/agnews")),
        benchmark_path=Path(os.getenv("PROXIMA_BENCHMARK", "results/benchmark.json")),
        api_key=os.getenv("PROXIMA_API_KEY") or None,
        model_name=os.getenv("PROXIMA_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )
)
