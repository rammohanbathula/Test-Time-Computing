"""FastAPI entrypoint for the Test-Time Compute Playground.

The browser talks only to this service, so `TOGETHER_API_KEY` never leaves the
server. Routes are a thin wrapper: they validate, consult the cache, and hand
off to `runner`, which calls the ported notebook logic in `ttc_core`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))  # so `import ttc_core` resolves to the port

from .env_fix import repair_ssl_env  # noqa: E402

SSL_NOTES = repair_ssl_env()  # must run before httpx/datasets build any TLS context

import ttc_core as core  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from . import adaptive, cache, lesson, runner  # noqa: E402
from .config import CORS_ORIGINS, REPO_ROOT, model_name, together_api_key  # noqa: E402

REPO_ROOT_RESULTS = REPO_ROOT / "results"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Make the bundled runs available before the first request.

    The page must be explorable with no key, so the shipped fixtures are loaded
    into the cache at startup rather than on demand.
    """
    seeded = cache.seed_from_fixtures()
    for note in SSL_NOTES:
        print(f"[env] {note}", flush=True)
    for key in seeded:
        print(f"[fixture] loaded bundled run {key}", flush=True)
    if not together_api_key():
        print("[warn] TOGETHER_API_KEY not set, new runs are disabled; "
              "bundled runs are still fully explorable.", flush=True)
    yield


app = FastAPI(
    title="Test-Time Compute Playground",
    description=(
        "Parallel (majority vote) vs. sequential (self-revision) test-time scaling on real "
        "GSM8K questions, per Snell et al. 2024. A direct port of test_time_compute.ipynb. "
        "Every number comes from a real Together AI call; nothing is simulated."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    # The cap is enforced here AND clamped again in runner.prepare. A frontend
    # slider is a suggestion; this is the limit.
    question_count: int = Field(default=core.DEFAULT_QUESTIONS, ge=1, le=core.MAX_QUESTIONS)
    seed: int = Field(default=core.RNG_SEED, ge=0, le=2**31 - 1)
    force_refresh: bool = Field(
        default=False,
        description="Re-run and re-bill even if this exact configuration is cached.",
    )
    model: str | None = Field(
        default=None,
        description="Override the pinned model. Part of the cache key, so two models "
        "produce two separate cached runs rather than one mixed result.",
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "llm": {
            "provider": "together",
            "model": model_name(),
            "configured": bool(together_api_key()),
        },
        "experiment": {
            "parallel_n": core.PARALLEL_N,
            "parallel_checkpoints": core.PARALLEL_CHECKPOINTS,
            "sequential_rounds": core.SEQUENTIAL_ROUNDS,
            "max_tokens_per_call": core.MAX_TOKENS_PER_CALL,
            "max_concurrency": core.MAX_CONCURRENCY,
            "calls_per_question": core.CALLS_PER_QUESTION,
            "max_questions": core.MAX_QUESTIONS,
            "default_questions": core.DEFAULT_QUESTIONS,
            "preview_questions": core.DRY_RUN_QUESTIONS,
            "dataset": "openai/gsm8k · main · test split",
        },
        "cached_runs": len(cache.entries()),
        "env_notes": SSL_NOTES,
    }


@app.get("/api/ttc/cache")
async def cached_runs():
    """Configurations already paid for, re-running any of them bills nothing."""
    return {"entries": cache.entries()}


@app.get("/api/ttc/estimate")
async def estimate(question_count: int = core.DEFAULT_QUESTIONS, seed: int = core.RNG_SEED):
    """What this configuration will actually cost, before anything is fired.

    Resolves the same cache key the run would use, so "already cached" here means
    the run really will be free, not a guess from the question count alone.
    """
    count = max(1, min(int(question_count), core.MAX_QUESTIONS))
    calls = count * core.CALLS_PER_QUESTION
    try:
        _questions, key, _config = await asyncio.to_thread(runner.prepare, count, seed)
    except Exception as exc:  # noqa: BLE001
        # The dataset is not loadable yet (first use downloads it). The call count
        # is still exact; only the cache lookup is unavailable, and saying so beats
        # reporting "not cached" as if it were a fact.
        return {
            "question_count": count,
            "seed": int(seed),
            "model": model_name(),
            "estimated_api_calls": calls,
            "cached": False,
            "cache_key": None,
            "detail": f"Cache status unknown: GSM8K not loaded yet ({type(exc).__name__}).",
        }
    hit = cache.load(key) is not None
    return {
        "question_count": count,
        "seed": int(seed),
        "model": model_name(),
        "estimated_api_calls": 0 if hit else calls,
        "cached": hit,
        "cache_key": key,
    }


@app.post("/api/ttc/run")
async def start_run(request: RunRequest):
    if not together_api_key():
        raise HTTPException(
            status_code=503,
            detail="TOGETHER_API_KEY is not set on the server. Copy backend/.env.example to "
            "backend/.env and add your key, this demo makes real API calls and has no offline mode.",
        )

    # Resolving the question set touches the Hugging Face dataset, which can block
    # on first use while it downloads; keep it off the event loop.
    try:
        questions, key, config = await asyncio.to_thread(
            runner.prepare, request.question_count, request.seed, request.model
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"Could not load the GSM8K test split from Hugging Face: {type(exc).__name__}: {exc}",
        ) from exc

    cached = None if request.force_refresh else cache.load(key)
    if cached:
        state = runner.from_cache(cached, questions, key)
    else:
        state = runner.start(questions, key, config)

    return {
        "run_id": state.run_id,
        "questions": state.questions,
        "config": state.config,
        "served_from_cache": state.served_from_cache,
        "estimated_api_calls": 0 if state.served_from_cache else config["estimated_api_calls"],
        "poll_url": f"/api/ttc/run/{state.run_id}",
    }


@app.get("/api/ttc/run/{run_id}")
async def poll_run(run_id: str):
    state = runner.get_run(run_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"No run with id {run_id!r} in this process.")
    return state.snapshot()


@app.get("/api/ttc/lessons")
async def lesson_index():
    """Bundled runs a visitor can learn from without a key or a bill."""
    entries = [e for e in cache.entries() if e["cache_key"] in set(cache.fixture_keys())]
    return {"entries": entries}


@app.get("/api/ttc/lesson/{cache_key}")
async def lesson_for(cache_key: str):
    """A completed run, re-read as a lesson: the questions that show the mechanism.

    Works with no API key, it reads a run that was already paid for.
    """
    run = cache.load(cache_key)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No cached run {cache_key!r}.")
    if run.get("status") != "done":
        raise HTTPException(status_code=409, detail="That run did not complete, so it has no lesson.")
    return lesson.build(run, cache_key)


@app.get("/api/ttc/cached/{cache_key}")
async def cached_run(cache_key: str):
    """A stored run in the same shape GET /api/ttc/run/{run_id} returns.

    Cached payloads were written from `RunState.snapshot()`, so a reader needs no
    special case: Learn mode renders a bundled run through exactly the components
    that render a live one. The summary is recomputed for the reason given in
    runner.from_cache.
    """
    run = cache.load(cache_key)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No cached run {cache_key!r}.")
    run["summary"] = core.interpret(run["chart_data"]) if run.get("chart_data") else None
    return run


@app.get("/api/ttc/compare")
async def compare(seed: int, question_count: int, task: str = "gsm8k"):
    """Every cached run over the same question set, side by side.

    Because the question set is fixed by (seed, question_count), two runs that
    differ only in model are a controlled comparison: same questions, same
    prompts, same checkpoints. That is what separates "self-revision is weak"
    from "this model is weak at self-revision", a distinction the single-model
    lesson cannot make on its own.
    """
    rows = []
    for entry in cache.entries():
        if entry["seed"] != seed or entry["question_count"] != question_count:
            continue
        if entry.get("task", "gsm8k") != task:
            continue
        run = cache.load(entry["cache_key"])
        if not run or run.get("status") != "done":
            continue
        rows.append(
            {
                "cache_key": entry["cache_key"],
                "model": run["config"]["model"],
                "run_id": run["run_id"],
                "rescue": lesson.rescue_stats(run),
                "revision_behaviour": lesson.revision_behaviour(run),
                "truncation": lesson.truncation_stats(run),
                "chart_data": run["chart_data"],
                "headline": core.interpret(run["chart_data"])["headline"],
            }
        )
    rows.sort(key=lambda r: r["model"])
    return {"seed": seed, "question_count": question_count, "runs": rows}


# Adaptive evaluation replays every pool a few hundred times, which is fast but
# not free, and the answer never changes for a given run. Memoised per process.
_ADAPTIVE_CACHE: dict[str, dict] = {}


@app.get("/api/ttc/adaptive/{cache_key}")
async def adaptive_for(cache_key: str):
    """How much of the fixed-N accuracy an early-stopping policy keeps, and for
    how many fewer samples. Replays recorded samples; makes no API calls."""
    if cache_key in _ADAPTIVE_CACHE:
        return _ADAPTIVE_CACHE[cache_key]
    run = cache.load(cache_key)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No cached run {cache_key!r}.")
    if run.get("status") != "done":
        raise HTTPException(status_code=409, detail="That run did not complete.")
    result = await asyncio.to_thread(adaptive.evaluate, run)
    result["model"] = run["config"]["model"]
    _ADAPTIVE_CACHE[cache_key] = result
    return result


@app.get("/api/ttc/summary")
async def results_summary():
    """The aggregated results table, straight from results/summary.json.

    The lesson renders numbers from this rather than recomputing them, so the web
    page, the figures and the write-up cannot drift apart: they all read the
    output of experiments/analyse.py. If the file is missing, the page says so
    instead of falling back to numbers computed a second, different way.
    """
    path = REPO_ROOT_RESULTS / "summary.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="results/summary.json not found. Run: python3 experiments/run_all.py",
        )
    summary = json.loads(path.read_text(encoding="utf-8"))
    # Paired tests and the truncation audit, from experiments/diagnostics.py.
    # Optional: an older results/ without it still serves the tables.
    diagnostics = REPO_ROOT_RESULTS / "diagnostics.json"
    if diagnostics.exists():
        summary["diagnostics"] = json.loads(diagnostics.read_text(encoding="utf-8"))["models"]
    return summary
