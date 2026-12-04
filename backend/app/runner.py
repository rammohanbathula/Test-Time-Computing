"""Run orchestration: turns the ported core into a live, pollable experiment.

This module contains no experiment logic. It calls `ttc_core` in the notebook's
order, baselines, then the parallel arm, then the sequential arm, and records
what comes back so the page can show it happening. Every number it stores was
computed by a `ttc_core` function.

The progressive view and the final result cannot disagree. Per-question
checkpoint rows are filled in as each question finishes, using the same
`parallel_checkpoint_rows` / `sequential_checkpoint_rows` functions on a
one-element list; when the run completes, both tables are recomputed in one batch
over the full lists. Rows are independent of one another, so the batch result is
the streamed result, recomputing is a guarantee, not a correction.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import ttc_core as core

from . import cache
from .config import model_name, together_api_key


class RunState:
    """Everything known about one run, in the shape the API returns."""

    def __init__(self, run_id: str, config: dict[str, Any], questions: list[dict], cache_key: str):
        self.run_id = run_id
        self.config = config
        self.cache_key = cache_key
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.status = "running"          # running | done | error
        self.phase = "baseline"          # baseline | parallel | sequential | done
        self.error: str | None = None
        self.served_from_cache = False
        self.origin_run_id: str | None = None

        n = len(questions)
        self.questions = [
            {
                "index": i,
                "gsm8k_index": q["gsm8k_index"],
                "question": q["question"],
                "gold": core.gold_answer(q["answer"]),
                # The full worked solution from GSM8K, ending in "#### <number>".
                # Kept verbatim so a viewer can check the grading, and so
                # tools/verify_port.py can replay the notebook's own
                # `gold_answer(q["answer"])` against a recorded run.
                "answer": q["answer"],
            }
            for i, q in enumerate(questions)
        ]
        self._raw_questions = questions

        # Progressive stores, index-aligned with `questions`.
        self.baselines: list[dict | None] = [None] * n
        self.parallel_samples: list[list[dict | None]] = [[None] * config["parallel_n"] for _ in range(n)]
        self.parallel: list[dict | None] = [None] * n
        self.sequential: list[list[dict]] = [[] for _ in range(n)]

        self.chart_data: dict | None = None
        self.summary: dict | None = None
        self.api_calls = 0
        self._started = time.perf_counter()
        self.duration_s: float | None = None

    #, progress -----------------------------------------------------------

    def progress(self) -> dict[str, Any]:
        n = len(self.questions)
        baselines_done = sum(1 for b in self.baselines if b is not None)
        samples_done = sum(1 for pool in self.parallel_samples for s in pool if s is not None)
        rounds_done = sum(len(chain) for chain in self.sequential)
        return {
            "questions": n,
            "baselines_done": baselines_done,
            "parallel_samples_done": samples_done,
            "parallel_samples_total": n * self.config["parallel_n"],
            "parallel_questions_done": sum(1 for row in self.parallel if row is not None),
            "sequential_rounds_done": rounds_done,
            "sequential_rounds_total": n * self.config["sequential_rounds"],
            # The split is counted from real baselines as they land, so a viewer
            # watches it emerge rather than being shown a preset ratio.
            "easy_so_far": sum(1 for b in self.baselines if b and b["correct"]),
            "hard_so_far": sum(1 for b in self.baselines if b and not b["correct"]),
            "api_calls_so_far": self.api_calls,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "phase": self.phase,
            "error": self.error,
            "created_at": self.created_at,
            "config": self.config,
            "questions": self.questions,
            "baselines": self.baselines,
            "parallel": self.parallel,
            "parallel_samples": self.parallel_samples,
            "sequential": self.sequential,
            "chart_data": self.chart_data,
            "summary": self.summary,
            "progress": self.progress(),
            "meta": {
                "api_calls": self.api_calls,
                "duration_s": self.duration_s,
                "served_from_cache": self.served_from_cache,
                "origin_run_id": self.origin_run_id,
                "cache_key": self.cache_key,
            },
        }


_RUNS: dict[str, RunState] = {}
_RUN_ORDER: list[str] = []
_MAX_LIVE_RUNS = 50


def get_run(run_id: str) -> RunState | None:
    return _RUNS.get(run_id)


def _register(state: RunState) -> None:
    _RUNS[state.run_id] = state
    _RUN_ORDER.append(state.run_id)
    while len(_RUN_ORDER) > _MAX_LIVE_RUNS:
        _RUNS.pop(_RUN_ORDER.pop(0), None)


def prepare(question_count: int, seed: int, model: str | None = None) -> tuple[list[dict], str, dict[str, Any]]:
    """Resolve the question set and the cache key without calling the model.

    The GSM8K row indices are part of the key, so the cache is keyed by the actual
    question set rather than by the count that happened to produce it.
    """
    count = max(1, min(int(question_count), core.MAX_QUESTIONS))
    questions, indices = core.sample_questions(count, seed)
    for question, index in zip(questions, indices):
        question["gsm8k_index"] = index

    model = (model or "").strip() or model_name()
    config = {
        "question_count": count,
        "seed": int(seed),
        "model": model,
        "parallel_n": core.PARALLEL_N,
        "sequential_rounds": core.SEQUENTIAL_ROUNDS,
        "checkpoints": list(core.PARALLEL_CHECKPOINTS),
        "max_tokens_per_call": core.MAX_TOKENS_PER_CALL,
        "max_concurrency": core.MAX_CONCURRENCY,
        "question_indices": indices,
        "estimated_api_calls": count * core.CALLS_PER_QUESTION,
    }
    key = cache.cache_key(
        model=model,
        seed=int(seed),
        question_indices=indices,
        parallel_n=core.PARALLEL_N,
        sequential_rounds=core.SEQUENTIAL_ROUNDS,
        max_tokens_per_call=core.MAX_TOKENS_PER_CALL,
        checkpoints=list(core.PARALLEL_CHECKPOINTS),
        system_prompt=core.SYSTEM_PROMPT,
        revise_prompt=core.REVISE_PROMPT,
    )
    return questions, key, config


def from_cache(payload: dict[str, Any], questions: list[dict], key: str) -> RunState:
    """Rebuild a finished run from a cached trace. Bills nothing."""
    state = RunState(uuid.uuid4().hex[:12], payload["config"], questions, key)
    state.status = "done"
    state.phase = "done"
    state.baselines = payload["baselines"]
    state.parallel = payload["parallel"]
    state.parallel_samples = payload["parallel_samples"]
    state.sequential = payload["sequential"]
    state.chart_data = payload["chart_data"]
    # Recomputed rather than replayed: the interpretation is a pure function of
    # chart_data, so a cached run picks up improvements to the wording without
    # re-billing, and can never show prose that disagrees with its own numbers.
    state.summary = core.interpret(payload["chart_data"])
    state.api_calls = payload.get("meta", {}).get("api_calls", 0)
    state.duration_s = payload.get("meta", {}).get("duration_s")
    state.served_from_cache = True
    # The trace being shown was produced by that earlier run's real API calls.
    # Saying so keeps "this is real output" true without implying it was billed now.
    state.origin_run_id = payload.get("run_id")
    state.created_at = payload.get("created_at", state.created_at)
    _register(state)
    return state


def start(questions: list[dict], key: str, config: dict[str, Any]) -> RunState:
    """Kick off a real run in the background and return immediately."""
    state = RunState(uuid.uuid4().hex[:12], config, questions, key)
    _register(state)
    asyncio.create_task(_execute(state))
    return state


async def _execute(state: RunState) -> None:
    api_key = together_api_key()
    model = state.config["model"]
    questions = state._raw_questions

    def emit(kind: str, payload: dict) -> None:
        """Record one completed unit of real work.

        Called from inside the gathered tasks on the event loop, so it runs
        single-threaded with respect to the poll handler, no locking needed,
        and a poll always sees a consistent snapshot.
        """
        index = payload["index"]
        if kind == "baseline":
            state.baselines[index] = {
                "index": index,
                "answer": payload["answer"],
                "gold": payload["gold"],
                "correct": payload["correct"],
                "tokens": payload["tokens"],
                "text": payload["text"],
            }
            state.api_calls += 1
        elif kind == "parallel_sample":
            state.parallel_samples[index][payload["slot"]] = {
                "answer": payload["answer"],
                "tokens": payload["tokens"],
            }
            state.api_calls += 1
        elif kind == "parallel_done":
            # Same function the batch pass uses, on this question alone.
            state.parallel[index] = core.parallel_checkpoint_rows(
                [questions[index]], [payload["samples"]], state.config["checkpoints"]
            )[0]
        elif kind == "sequential_round":
            state.sequential[index].append(
                {
                    "round": payload["round"],
                    "answer": payload["answer"],
                    "tokens": payload["tokens"],
                    "correct": payload["correct"],
                    "text": payload["text"],
                }
            )
            # Round 1 is the baseline call, already counted; only revisions are new calls.
            if payload["round"] > 1:
                state.api_calls += 1

    try:
        state.phase = "baseline"
        baselines = await core.run_all_baselines(questions, api_key, model, emit)

        state.phase = "parallel"
        pools = await core.run_all_parallel(
            questions, api_key, model, state.config["parallel_n"], emit
        )

        state.phase = "sequential"
        chains = await core.run_all_sequential(
            baselines, api_key, model, state.config["sequential_rounds"], emit
        )

        # Authoritative batch pass, identical to the notebook's Cells 15, 18, 20.
        parallel_results = core.parallel_checkpoint_rows(questions, pools, state.config["checkpoints"])
        sequential_results = core.sequential_checkpoint_rows(questions, baselines, chains)
        chart_data = core.build_chart_data(
            parallel_results, sequential_results,
            state.config["checkpoints"], state.config["sequential_rounds"],
        )

        state.parallel = parallel_results
        state.chart_data = chart_data
        state.summary = core.interpret(chart_data)
        state.duration_s = round(time.perf_counter() - state._started, 2)
        state.phase = "done"
        state.status = "done"

        payload = state.snapshot()
        payload["parallel_results"] = parallel_results
        payload["sequential_results"] = sequential_results
        cache.save(state.cache_key, payload)
    except Exception as exc:  # noqa: BLE001, the failure is the result; report it verbatim
        state.status = "error"
        state.phase = "done"
        state.error = f"{type(exc).__name__}: {exc}"
        state.duration_s = round(time.perf_counter() - state._started, 2)
        # A partial run is not cached: half a trace served as a complete one would
        # be a fabricated result.
