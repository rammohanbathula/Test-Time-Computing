"""Result cache, keyed by (question set, model, parameters).

Every full run is ~20 billed Together AI calls per question. A visitor who runs
the same configuration twice should get the first run's real trace back, not a
second bill. GSM8K questions and their gold answers do not change, so entries
never expire.

What goes into the key matters. It is not just the question count: it is the
resolved GSM8K row indices, the model, every sampling parameter, and a
fingerprint of the two prompts. If any of those change the experiment is a
different experiment, and serving the old trace for it would be a quiet lie
about what produced the numbers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import CACHE_DIR, FIXTURES_DIR


def cache_key(
    *,
    model: str,
    seed: int,
    question_indices: list[int],
    parallel_n: int,
    sequential_rounds: int,
    max_tokens_per_call: int,
    checkpoints: list[int],
    system_prompt: str,
    revise_prompt: str,
) -> str:
    payload = {
        "model": model,
        "seed": seed,
        "question_indices": question_indices,
        "parallel_n": parallel_n,
        "sequential_rounds": sequential_rounds,
        "max_tokens_per_call": max_tokens_per_call,
        "checkpoints": checkpoints,
        # The prompts are part of the experiment. Hash them so an edit to either
        # invalidates the cache instead of silently reusing pre-edit results.
        "prompts": hashlib.sha256((system_prompt + "\x00" + revise_prompt).encode()).hexdigest(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:32]


def _path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{key}.json"


def load(key: str) -> dict[str, Any] | None:
    if not key.isalnum():
        return None
    path = _path(key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save(key: str, payload: dict[str, Any]) -> None:
    # Write-then-rename so a crash mid-write cannot leave a truncated entry that
    # would later be served as if it were a complete run.
    path = _path(key)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def entries() -> list[dict[str, Any]]:
    """Index of cached runs, newest first, what the UI shows as 'already paid for'."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for path in CACHE_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(data, dict) or "config" not in data:
            continue
        config = data.get("config", {})
        items.append(
            {
                "cache_key": path.stem,
                "run_id": data.get("run_id"),
                "question_count": config.get("question_count"),
                "seed": config.get("seed"),
                "model": config.get("model"),
                # Runs from tools/run_task.py use another dataset; the same seed and
                # count there select different questions, so they must not be
                # compared with GSM8K runs as if the questions matched.
                "task": config.get("task", "gsm8k"),
                "created_at": data.get("created_at"),
                "api_calls": data.get("meta", {}).get("api_calls"),
                "headline": (data.get("summary") or {}).get("headline"),
                # Surfaced so a picker can prefer the run with the most hard
                # questions, the only place the interesting comparison exists.
                "easy": (data.get("chart_data") or {}).get("easy", {}).get("n"),
                "hard": (data.get("chart_data") or {}).get("hard", {}).get("n"),
                "bundled": bool(data.get("bundled_fixture")),
            }
        )
    items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return items


def seed_from_fixtures() -> list[str]:
    """Copy shipped runs into the cache, without overwriting anything local.

    These are real runs with real billed calls behind them, committed so that a
    visitor with no key still gets real data rather than a simulation. A local run
    of the same configuration always wins: never clobber something the user paid
    for with a bundled copy.
    """
    if not FIXTURES_DIR.exists():
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    added: list[str] = []
    for path in sorted(FIXTURES_DIR.glob("*.json")):
        target = CACHE_DIR / path.name
        if target.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        # fixtures/ also holds analysis outputs that are not runs. Only completed
        # runs belong in the cache; anything else would surface in the run index
        # and break every reader that assumes a run shape.
        if not isinstance(payload, dict) or "config" not in payload or payload.get("status") != "done":
            continue
        payload["bundled_fixture"] = True
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        added.append(path.stem)
    return added


def fixture_keys() -> list[str]:
    if not FIXTURES_DIR.exists():
        return []
    return sorted(p.stem for p in FIXTURES_DIR.glob("*.json"))
