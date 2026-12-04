"""Ported experiment core for the Test-Time Compute Playground.

This module is a **direct port of `test_time_compute.ipynb`**, which is the
source of truth for this artifact. The prompts, the grading functions, the
majority-vote rule, the baseline-then-branch structure and the prefix-reuse
trick for parallel checkpoints are carried over near-verbatim from the notebook
cells noted above each section. Where a line differs from the notebook at all,
there is a comment saying why.

Two deliberate, behaviour-preserving differences from the notebook:

1. `emit` callbacks. The notebook prints; a web page needs to show progress as
   it happens. The callbacks are pure side channels, removing every `emit(...)`
   line would leave the computation bit-for-bit identical.
2. Aggregation uses plain Python means instead of `pandas`. `df.loc[mask, col].mean()`
   over a boolean/int column is the arithmetic mean of that column, which is what
   `_mean` computes. `tools/verify_port.py` checks this equivalence against the
   notebook's own pandas code on real recorded runs rather than asserting it here.

Nothing in this module simulates a model. Every number it produces comes from a
real Together AI completion over a real GSM8K question.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

import httpx

# ---------------------------------------------------------------------------
# Config, notebook Cell 4
# ---------------------------------------------------------------------------
# The model is pinned to the notebook's model on purpose: holding it fixed is
# what lets any difference between the two arms be attributed to the strategy
# (parallel vs. sequential) rather than to a model swap.

TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
# Re-pinned repeatedly now, each for a different reason Together's serverless
# catalog changed under us: Qwen/Qwen2.5-7B-Instruct-Turbo and
# google/gemma-3n-E4B-it (both pulled from serverless entirely), briefly
# google/gemma-4-31B-it and zai-org/GLM-5.3-Flash (both rejected after direct
# testing: reasoning models that can burn their entire token budget on
# internal reasoning and leave `content` empty on harder questions -- this
# turned out to be a recurring failure mode across several current serverless
# models, not one bad pick), then openai/gpt-oss-20b (worked, a full
# 100-question run was collected against it -- see results/records.csv --
# but Together emailed a deprecation notice for it, effective 2026-09-15;
# Together's own suggested replacement, Qwen/Qwen3.5-9B, failed the exact
# same empty-content test even at 2048 max_tokens). Now this: a
# non-reasoning, direct-answer model, confirmed 40/40 reliable at real
# concurrency and correct across 6 sequential revision rounds before
# committing to a paid run (meta-llama/Llama-3.3-70B-Instruct-Turbo). By
# November 2026 that too had left serverless, and every model Together still
# served without a dedicated endpoint was a reasoning model. So: a reasoning
# model, with a per-call cap large enough that hidden reasoning cannot cut the
# visible answer off, which is the confound results/diagnostics.md documents for
# the original 512-token runs. Tested on MATH-500 at 8192 tokens (1 of 1,600
# samples hit the cap). openai/gpt-oss-120b keeps its own separate history.
# Every prior run's data stays valid regardless of what MODEL points to now
# -- each run's own `config.model` and `config.max_tokens_per_call` record
# which model and cap produced it.
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

PARALLEL_N = 16           # max parallel samples per question
SEQUENTIAL_ROUNDS = 4     # total rounds per question, including the baseline as round 1
MAX_CONCURRENCY = 8       # simultaneous in-flight API calls
# New runs only. The three bundled GSM8K runs used 512 (recorded in each run's
# config), which cut off most gpt-oss answers; a reasoning model needs room.
MAX_TOKENS_PER_CALL = 8192
RNG_SEED = 7

# The notebook hardcodes `for attempt in range(3)`. Kept as the default so the
# ported behaviour is identical, but named because it does not scale: a single
# transient provider error after the last retry discards an entire run, and at
# 2000 calls that is close to a certainty rather than an edge case. Offline
# fixture builds raise it via TTC_MAX_RETRIES.
MAX_RETRIES = int(os.environ.get("TTC_MAX_RETRIES", "3"))

# The API cap on question count. 30 is what the build spec asks for, and it is
# what the served app enforces. An operator running large offline builds against
# their own key can raise it; visitors cannot.
MAX_QUESTIONS = int(os.environ.get("TTC_MAX_QUESTIONS", "30"))

# Notebook Cell 15. Four checkpoints computed from prefixes of ONE pool of 16
# samples, not four separate sampling runs, which would cost 4x for the same
# information.
PARALLEL_CHECKPOINTS = [1, 4, 8, 16]

# Calls billed per question: 1 baseline + PARALLEL_N samples + (SEQUENTIAL_ROUNDS - 1)
# revisions. The baseline doubles as the sequential K=1 checkpoint, so the
# sequential arm only pays for the revisions, 16 + 4 = 20 per question.
CALLS_PER_QUESTION = 1 + PARALLEL_N + (SEQUENTIAL_ROUNDS - 1)

DEFAULT_QUESTIONS = 10
DRY_RUN_QUESTIONS = 3     # the notebook's DRY_RUN size, for a cheap pipeline check


# ---------------------------------------------------------------------------
# Prompts, notebook Cell 8, verbatim
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "Solve the math word problem step by step, showing your reasoning. "
    "End your response with a final line in exactly this format:\n"
    "Final Answer: <number>"
)

REVISE_PROMPT = (
    "Check your previous answer carefully for mistakes in reasoning or "
    "arithmetic. If you find an error, explain what was wrong and give a "
    "corrected solution. If it's already correct, briefly confirm why and "
    "restate it. End with a final line in exactly this format:\n"
    "Final Answer: <number>"
)


# ---------------------------------------------------------------------------
# Grading helpers, notebook Cell 8, verbatim
# ---------------------------------------------------------------------------

def gold_answer(answer_field: str) -> float:
    return float(answer_field.split("####")[-1].strip().replace(",", ""))


def extract_answer(text: str):
    m = re.search(r"Final Answer:\s*\$?(-?[\d,]+\.?\d*)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if nums:
        return float(nums[-1].replace(",", ""))
    return None


def is_correct(pred, gold, tol=1e-4) -> bool:
    return pred is not None and abs(pred - gold) < tol


def is_complete(text: str | None) -> bool:
    """Did the response reach the required final line?

    `extract_answer` falls back to the last number in the text, so a response cut
    off at MAX_TOKENS_PER_CALL still gets an answer, usually an intermediate
    value. Grading keeps that behaviour (it is what the runs were scored with);
    this lets the analysis separate "stopped early" from "finished and was wrong".
    """
    # Tolerates markdown around the marker, e.g. "**Final Answer:** 2180".
    return bool(text) and re.search(r"Final Answer[:*\s$]*-?[\d,]*\d", text) is not None


# GSM8K test rows whose gold label we believe is wrong, keyed by dataset index:
# (dataset label, arithmetically correct answer). Grading still uses the dataset
# label, so no reported accuracy is changed by this table. It exists so teaching
# examples never present a label error as a model error, and so the analysis can
# report results with and without these rows.
KNOWN_LABEL_ERRORS = {
    1309: (2280.0, 2180.0),
}


# ---------------------------------------------------------------------------
# Majority vote, notebook Cell 15, verbatim
# ---------------------------------------------------------------------------

def majority_vote(samples):
    valid = [s["answer"] for s in samples if s["answer"] is not None]
    if not valid:
        return None
    rounded = [round(a, 2) for a in valid]
    return Counter(rounded).most_common(1)[0][0]


# ---------------------------------------------------------------------------
# Question sampling, notebook Cell 6
# ---------------------------------------------------------------------------

_GSM8K_SPLIT: Any = None


def load_gsm8k_test():
    """The real GSM8K test split from Hugging Face, loaded once per process.

    Not "GSM8K-style" questions written by hand, the actual `openai/gsm8k`
    test split the papers evaluate on.
    """
    global _GSM8K_SPLIT
    if _GSM8K_SPLIT is None:
        from datasets import load_dataset

        _GSM8K_SPLIT = load_dataset("openai/gsm8k", "main", split="test")
    return _GSM8K_SPLIT


def sample_questions(n: int, seed: int = RNG_SEED) -> tuple[list[dict], list[int]]:
    """Sample `n` questions reproducibly.

    The notebook does `random.seed(RNG_SEED)` once, then
    `random.sample(range(len(gsm8k_test)), n)`. A dedicated `random.Random(seed)`
    produces the identical sequence for that seed, and cannot be perturbed by
    any other code in the process that happens to draw from the global RNG --
    which matters here because a long-lived server does many things between runs.
    """
    split = load_gsm8k_test()
    indices = random.Random(seed).sample(range(len(split)), n)
    return [dict(split[i]) for i in indices], indices


# ---------------------------------------------------------------------------
# Model call helper, notebook Cell 10
# ---------------------------------------------------------------------------

class TTCError(RuntimeError):
    """Raised when the provider call fails after every retry."""


async def call_model(
    client: httpx.AsyncClient,
    messages: list,
    temperature: float,
    semaphore: asyncio.Semaphore,
    api_key: str,
    model: str = MODEL,
    max_tokens: int = MAX_TOKENS_PER_CALL,
    url: str = TOGETHER_URL,
    extra_body: dict | None = None,
):
    """One shared function for every call, baseline, parallel samples and
    sequential rounds all go through it, so token accounting and retry behaviour
    stay consistent across strategies.

    The notebook read `TOGETHER_API_KEY`/`MODEL` from module globals; here they
    are arguments so the server never depends on process-wide mutable state.
    `max_tokens` defaults to the experiment's cap; only the truncation control
    (tools/truncation_control.py) raises it. `url` and `extra_body` let that
    control reach an OpenAI-compatible host other than Together (e.g. OpenRouter
    with a pinned provider) for a model Together no longer serves.
    """
    async with semaphore:
        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                        **(extra_body or {}),
                    },
                    # Longer generations need longer to arrive.
                    timeout=max(60, max_tokens // 8),
                )
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                message = choice.get("message", {})
                if message.get("content") is None and choice.get("finish_reason") == "length":
                    # A reasoning model that spent the whole budget on hidden
                    # reasoning: some hosts send content "" (as Together did for
                    # the original runs), others omit it or send null. All three
                    # are the same outcome, a cut-off response with nothing to
                    # grade, so record it as one instead of failing the run.
                    return "", data["usage"]["completion_tokens"]
                if "content" not in message:
                    # Seen under concurrent load against zai-org/GLM-5.3-Flash: a
                    # 200 response whose message has no `content` key at all (not
                    # even empty), shape otherwise valid. Surface the truncated
                    # body so a persistent case (all retries fail identically) is
                    # diagnosable instead of a bare KeyError.
                    raise TTCError(
                        f"200 response missing message.content: "
                        f"finish_reason={choice.get('finish_reason')!r} "
                        f"body={json.dumps(data)[:300]!r}"
                    )
                text = choice["message"]["content"]
                tokens = data["usage"]["completion_tokens"]
                return text, tokens
            except Exception as e:  # noqa: BLE001, retried, then surfaced verbatim
                last_err = e
                await asyncio.sleep(2 ** attempt)
        raise TTCError(f"{type(last_err).__name__}: {last_err}") from last_err


# ---------------------------------------------------------------------------
# Progress side channel
# ---------------------------------------------------------------------------
# `emit(kind, payload)` is how the running experiment tells the API layer what
# has finished so far. It is a pure side channel: it never feeds back into the
# computation, so the numbers are the notebook's numbers whether anyone is
# watching or not.

Emit = Callable[[str, dict], None]


def _noop(kind: str, payload: dict) -> None:  # pragma: no cover - trivial
    return None


# ---------------------------------------------------------------------------
# Step 2, Baseline pass (notebook Cells 11-12)
# ---------------------------------------------------------------------------
# One greedy (temperature 0) call per question, doing two jobs at once:
#   1. Easy/hard split, correct on this first try = "easy", wrong = "hard".
#      The model's own performance sorts the questions; nothing is hand-picked.
#   2. Sequential K=1 checkpoint, "one attempt, no revision yet" IS what K=1
#      means, so the sequential arm continues from this conversation rather than
#      re-running it from scratch.

async def run_baseline(client, semaphore, question_text, api_key, model=MODEL):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question_text},
    ]
    text, tokens = await call_model(
        client, messages, temperature=0.0, semaphore=semaphore, api_key=api_key, model=model
    )
    messages.append({"role": "assistant", "content": text})
    return {"messages": messages, "answer": extract_answer(text), "tokens": tokens, "text": text}


async def run_all_baselines(questions, api_key, model=MODEL, emit: Emit = _noop):
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with httpx.AsyncClient() as client:

        async def one(index: int, question: dict):
            result = await run_baseline(client, semaphore, question["question"], api_key, model)
            # Grade immediately so the easy/hard split can be shown emerging from
            # real results as each baseline lands, rather than all at the end.
            gold = gold_answer(question["answer"])
            result["gold"] = gold
            result["correct"] = is_correct(result["answer"], gold)
            emit(
                "baseline",
                {
                    "index": index,
                    "answer": result["answer"],
                    "gold": gold,
                    "correct": result["correct"],
                    "tokens": result["tokens"],
                    "text": result["text"],
                },
            )
            return result

        tasks = [one(i, q) for i, q in enumerate(questions)]
        return await asyncio.gather(*tasks)


# ---------------------------------------------------------------------------
# Step 3, Parallel arm (notebook Cells 13-15)
# ---------------------------------------------------------------------------
# 16 independent samples per question, generated in ONE batch. Majority vote is
# then computed four times over prefixes of that same pool, first 1, first 4,
# first 8, all 16, so the four checkpoints cost 16 calls, not 29.

async def run_parallel_samples(
    client, semaphore, question_text, api_key, model=MODEL, n=PARALLEL_N,
    on_sample: Callable[[int, dict], None] | None = None,
):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question_text},
    ]

    async def one(slot: int):
        text, tokens = await call_model(
            client, messages, temperature=0.7, semaphore=semaphore, api_key=api_key, model=model
        )
        sample = {"answer": extract_answer(text), "tokens": tokens}
        if on_sample:
            on_sample(slot, sample)
        return sample

    # gather preserves argument order, so the pool is in slot order and the
    # prefix checkpoints below are stable regardless of completion order.
    return await asyncio.gather(*[one(i) for i in range(n)])


async def run_all_parallel(questions, api_key, model=MODEL, n=PARALLEL_N, emit: Emit = _noop):
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with httpx.AsyncClient() as client:

        async def one(index: int, question: dict):
            def on_sample(slot: int, sample: dict) -> None:
                emit("parallel_sample", {"index": index, "slot": slot, **sample})

            pool = await run_parallel_samples(
                client, semaphore, question["question"], api_key, model, n, on_sample
            )
            emit("parallel_done", {"index": index, "samples": list(pool)})
            return list(pool)

        return await asyncio.gather(*[one(i, q) for i, q in enumerate(questions)])


def parallel_checkpoint_rows(questions, parallel_pools, checkpoints=PARALLEL_CHECKPOINTS):
    """Notebook Cell 15, majority vote at each checkpoint, over prefixes of the
    same sample pool."""
    parallel_results = []
    for q, pool in zip(questions, parallel_pools):
        gold = gold_answer(q["answer"])
        row = {"question": q["question"], "gold": gold}
        for n in checkpoints:
            prefix = pool[:n]
            vote = majority_vote(prefix)
            row[f"parallel_n{n}_correct"] = is_correct(vote, gold)
            row[f"parallel_n{n}_tokens"] = sum(s["tokens"] for s in prefix)
            # Not in the notebook, which had the pool in scope for inspection;
            # the web trace needs the vote itself to show what was decided.
            row[f"parallel_n{n}_vote"] = vote
        parallel_results.append(row)
    return parallel_results


# ---------------------------------------------------------------------------
# Step 4, Sequential arm (notebook Cells 16-18)
# ---------------------------------------------------------------------------
# Continues each question's baseline conversation (round 1 already exists)
# through 3 more rounds of self-revision, one continuous chain, graded at every
# checkpoint as it goes, rather than four separate conversations.

async def run_sequential_rounds(
    client, semaphore, baseline, api_key, model=MODEL, rounds=SEQUENTIAL_ROUNDS,
    on_round: Callable[[dict], None] | None = None,
):
    messages = list(baseline["messages"])  # copy, don't mutate the baseline record
    cumulative_tokens = baseline["tokens"]
    checkpoints = [
        {"round": 1, "answer": baseline["answer"], "tokens": cumulative_tokens, "text": baseline.get("text")}
    ]
    if on_round:
        on_round(checkpoints[0])

    for r in range(2, rounds + 1):
        messages.append({"role": "user", "content": REVISE_PROMPT})
        text, tokens = await call_model(
            client, messages, temperature=0.0, semaphore=semaphore, api_key=api_key, model=model
        )
        cumulative_tokens += tokens
        messages.append({"role": "assistant", "content": text})
        checkpoint = {
            "round": r,
            "answer": extract_answer(text),
            "tokens": cumulative_tokens,
            "text": text,
        }
        checkpoints.append(checkpoint)
        if on_round:
            on_round(checkpoint)

    return checkpoints


async def run_all_sequential(baselines, api_key, model=MODEL, rounds=SEQUENTIAL_ROUNDS, emit: Emit = _noop):
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    async with httpx.AsyncClient() as client:

        async def one(index: int, baseline: dict):
            gold = baseline["gold"]

            def on_round(checkpoint: dict) -> None:
                emit(
                    "sequential_round",
                    {
                        "index": index,
                        "round": checkpoint["round"],
                        "answer": checkpoint["answer"],
                        "tokens": checkpoint["tokens"],
                        "correct": is_correct(checkpoint["answer"], gold),
                        "text": checkpoint.get("text"),
                    },
                )

            return await run_sequential_rounds(
                client, semaphore, baseline, api_key, model, rounds, on_round
            )

        return await asyncio.gather(*[one(i, b) for i, b in enumerate(baselines)])


def sequential_checkpoint_rows(questions, baselines, sequential_chains):
    """Notebook Cell 18."""
    sequential_results = []
    for q, b, chain in zip(questions, baselines, sequential_chains):
        gold = b["gold"]
        row = {"question": q["question"], "gold": gold}
        for cp in chain:
            row[f"sequential_k{cp['round']}_correct"] = is_correct(cp["answer"], gold)
            row[f"sequential_k{cp['round']}_tokens"] = cp["tokens"]
            row[f"sequential_k{cp['round']}_answer"] = cp["answer"]
        row["easy"] = b["correct"]
        sequential_results.append(row)
    return sequential_results


# ---------------------------------------------------------------------------
# Steps 5 & 6, token-normalized comparison (notebook Cells 19-20)
# ---------------------------------------------------------------------------
# Two panels (easy subset, hard subset, defined by the baseline pass in Step 2,
# not chosen by us), two lines each, tokens on the x-axis so an "N=16" point and
# a "K=4" point are genuinely comparable rather than two different units on one
# chart.

def _mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean, or None for an empty subset.

    pandas would return NaN here; JSON has no NaN, and a null is what the chart
    needs to draw nothing rather than a zero that looks like a real measurement.
    """
    values = list(values)
    if not values:
        return None
    return sum(float(v) for v in values) / len(values)


def _column(rows: Iterable[dict], mask: Sequence[bool], key: str) -> list[float]:
    return [float(row[key]) for row, keep in zip(rows, mask) if keep]


def build_chart_data(
    parallel_results: list[dict],
    sequential_results: list[dict],
    checkpoints: Sequence[int] = PARALLEL_CHECKPOINTS,
    rounds: int = SEQUENTIAL_ROUNDS,
) -> dict:
    """Exactly what the notebook's plotting cell computes, as JSON.

    `x` is mean cumulative completion tokens per question, `y` is mean accuracy,
    both over the subset mask, the same `df.loc[mask, col].mean()` the notebook
    takes, in the same order, so the two charts are the same chart drawn by two
    different tools.
    """
    easy_mask = [bool(row["easy"]) for row in sequential_results]
    hard_mask = [not flag for flag in easy_mask]

    panels: dict[str, dict] = {}
    for key, mask, label in (
        ("easy", easy_mask, "Easy (baseline-correct)"),
        ("hard", hard_mask, "Hard (baseline-wrong)"),
    ):
        panels[key] = {
            "label": label,
            "n": sum(1 for flag in mask if flag),
            "parallel": {
                "checkpoints": list(checkpoints),
                "x": [_mean(_column(parallel_results, mask, f"parallel_n{n}_tokens")) for n in checkpoints],
                "y": [_mean(_column(parallel_results, mask, f"parallel_n{n}_correct")) for n in checkpoints],
            },
            "sequential": {
                "checkpoints": list(range(1, rounds + 1)),
                "x": [_mean(_column(sequential_results, mask, f"sequential_k{k}_tokens")) for k in range(1, rounds + 1)],
                "y": [_mean(_column(sequential_results, mask, f"sequential_k{k}_correct")) for k in range(1, rounds + 1)],
            },
        }
    return panels


# ---------------------------------------------------------------------------
# Reading the result honestly
# ---------------------------------------------------------------------------

def _panel_findings(panel: dict) -> dict:
    """Machine-readable reading of one panel. No interpretation, just what the
    two curves did relative to each other."""
    n = panel["n"]
    par, seq = panel["parallel"], panel["sequential"]
    if n == 0 or par["y"][-1] is None or seq["y"][-1] is None:
        return {"n": n, "empty": True}

    par_best_i = max(range(len(par["y"])), key=lambda i: par["y"][i])
    seq_best_i = max(range(len(seq["y"])), key=lambda i: seq["y"][i])

    # Did sequential reach parallel's best accuracy for fewer tokens? That is the
    # cost-normalized version of "winning", and the only one the x-axis supports.
    cheaper_at_equal = any(
        seq["y"][i] >= par["y"][par_best_i] and seq["x"][i] < par["x"][par_best_i]
        for i in range(len(seq["y"]))
    )
    return {
        "n": n,
        "empty": False,
        "parallel_final": {"checkpoint": par["checkpoints"][-1], "accuracy": par["y"][-1], "tokens": par["x"][-1]},
        "sequential_final": {"checkpoint": seq["checkpoints"][-1], "accuracy": seq["y"][-1], "tokens": seq["x"][-1]},
        "parallel_best": {"checkpoint": par["checkpoints"][par_best_i], "accuracy": par["y"][par_best_i], "tokens": par["x"][par_best_i]},
        "sequential_best": {"checkpoint": seq["checkpoints"][seq_best_i], "accuracy": seq["y"][seq_best_i], "tokens": seq["x"][seq_best_i]},
        "final_margin": seq["y"][-1] - par["y"][-1],   # positive = sequential ahead
        "sequential_ahead_at_end": seq["y"][-1] > par["y"][-1],
        "sequential_cheaper_at_equal_accuracy": cheaper_at_equal,
        "sequential_improved_over_own_start": seq["y"][-1] > seq["y"][0],
        "parallel_improved_over_own_start": par["y"][-1] > par["y"][0],
        "small_subset": n < 5,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value * 100)}%"


def _plural(n: int, word: str = "question") -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def interpret(chart_data: dict) -> dict:
    """A plain-language reading generated from this run's numbers.

    The headline is assembled from what the curves actually did. If the hard-subset
    crossover does not appear, this says so, it is a reportable finding, not a
    failure to write around.
    """
    easy = _panel_findings(chart_data["easy"])
    hard = _panel_findings(chart_data["hard"])
    notes: list[str] = []

    if hard["empty"]:
        headline = (
            f"The model answered all {easy['n']} questions correctly on the first try, so there is "
            "no hard subset to test sequential revision on. The crossover this experiment looks for "
            "cannot appear in a run with nothing for revision to fix."
        )
    elif hard["sequential_ahead_at_end"]:
        headline = (
            f"On the {_plural(hard['n'])} the model got wrong first time, sequential self-revision "
            f"finished ahead of parallel "
            f"majority vote, {_pct(hard['sequential_final']['accuracy'])} at K=4 against "
            f"{_pct(hard['parallel_final']['accuracy'])} at N=16. That is the crossover this "
            "experiment looks for."
        )
    elif abs(hard["final_margin"]) < 1e-9:
        headline = (
            f"On the {_plural(hard['n'])} the model got wrong first time, the two strategies "
            f"finished level, both at "
            f"{_pct(hard['parallel_final']['accuracy'])}. No crossover appeared in this run."
        )
    else:
        headline = (
            f"On the {_plural(hard['n'])} the model got wrong first time, parallel majority vote "
            f"finished ahead of sequential "
            f"self-revision, {_pct(hard['parallel_final']['accuracy'])} at N=16 against "
            f"{_pct(hard['sequential_final']['accuracy'])} at K=4. The crossover did not appear in "
            "this run."
        )

    if not easy["empty"]:
        notes.append(
            f"Easy subset (n={easy['n']}): parallel {_pct(easy['parallel_final']['accuracy'])} at N=16 for "
            f"~{round(easy['parallel_final']['tokens'] or 0):,} tokens; sequential "
            f"{_pct(easy['sequential_final']['accuracy'])} at K=4 for ~{round(easy['sequential_final']['tokens'] or 0):,} tokens."
        )
    if not hard["empty"]:
        notes.append(
            f"Hard subset (n={hard['n']}): parallel {_pct(hard['parallel_final']['accuracy'])} at N=16 for "
            f"~{round(hard['parallel_final']['tokens'] or 0):,} tokens; sequential "
            f"{_pct(hard['sequential_final']['accuracy'])} at K=4 for ~{round(hard['sequential_final']['tokens'] or 0):,} tokens."
        )
        if hard["sequential_cheaper_at_equal_accuracy"]:
            notes.append(
                "Sequential matched or beat parallel's best hard-subset accuracy at a lower average token "
                "cost, so on this run revision was the better buy per token."
            )
        if hard["small_subset"]:
            notes.append(
                f"The hard subset holds {_plural(hard['n'])}. One question moves the accuracy by "
                f"{round(100 / hard['n'])} points, so treat the hard panel as an illustration of the "
                "method, not as evidence about the strategies."
            )

    # Parallel's first checkpoint is a single temperature-0.7 sample, while the
    # baseline behind sequential's K=1 is greedy. When the sampled one is worse,
    # the early parallel points are the cost of sampling, and the climb after them
    # is majority vote buying that accuracy back, which is worth naming, because
    # it looks like "parallel is bad" if you only read the leftmost point.
    if not easy["empty"]:
        par, seq = chart_data["easy"]["parallel"], chart_data["easy"]["sequential"]
        if par["y"][0] is not None and seq["y"][0] is not None and par["y"][0] < seq["y"][0]:
            recovered = next(
                (i for i, y in enumerate(par["y"]) if y is not None and y >= seq["y"][0]), None
            )
            if recovered is None:
                notes.append(
                    f"On the easy subset a single temperature-0.7 sample scored {_pct(par['y'][0])} "
                    f"against the greedy baseline's {_pct(seq['y'][0])}, and majority vote never fully "
                    f"recovered the difference within {par['checkpoints'][-1]} samples."
                )
            else:
                notes.append(
                    f"On the easy subset a single temperature-0.7 sample scored {_pct(par['y'][0])} "
                    f"against the greedy baseline's {_pct(seq['y'][0])}: sampling costs accuracy up "
                    f"front. Majority vote bought it back by N={par['checkpoints'][recovered]}, at "
                    f"~{round(par['x'][recovered] or 0):,} tokens against the baseline's "
                    f"~{round(seq['x'][0] or 0):,}."
                )

    # A methodological caveat that is easy to miss and would otherwise let a
    # reader over-read the left-hand end of the sequential curve.
    notes.append(
        "The sequential curve starts at 100% on the easy panel and 0% on the hard panel by construction: "
        "K=1 is the baseline call, and the baseline is what defines the split. Only the movement after "
        "K=1 is evidence about revision."
    )

    return {"headline": headline, "notes": notes, "easy": easy, "hard": hard}
