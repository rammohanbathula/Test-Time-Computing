"""Server configuration. Experiment constants live in `ttc_core`, not here.

The API layer is a wrapper: anything that changes what the experiment measures
belongs in the ported core module, so there is exactly one place where the
notebook's settings live.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(REPO_ROOT / "backend" / ".env")
load_dotenv(REPO_ROOT / ".env")

CACHE_DIR = Path(os.environ.get("TTC_CACHE_DIR", REPO_ROOT / "run_cache"))

# Real, completed runs shipped with the repo. They are copied into the cache at
# startup so the page is fully explorable with no API key and no spend, the
# difference between "a demo you can read about" and "a demo you can use".
FIXTURES_DIR = REPO_ROOT / "fixtures"

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if origin.strip()
]


def together_api_key() -> str:
    """Server-side only. This value never leaves the process."""
    return os.environ.get("TOGETHER_API_KEY", "").strip()


def model_name() -> str:
    """Defaults to the notebook's model; overridable for a deliberate comparison.

    The model is part of the cache key, so overriding it produces a separate
    cached result rather than silently mixing two models into one chart.
    """
    from ttc_core import MODEL

    return os.environ.get("TTC_MODEL", MODEL).strip() or MODEL
