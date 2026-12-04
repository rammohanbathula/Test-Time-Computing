#!/usr/bin/env python3
"""Run the main experiment on a task other than GSM8K.

The reported runs use GSM8K only, which reviewers flagged as narrow. This runs
the identical protocol (one greedy baseline, 16 samples at temperature 0.7, a
4-round revision chain, same prompts) on a second task, through the same
`app.runner._execute` that produced every bundled run, so the output is an
ordinary run file the rest of the pipeline already reads.

    math500   HuggingFaceH4/MATH-500, restricted to its 311 problems whose answer
              is a plain integer, so grading stays exact-match like GSM8K.

Two deliberate differences from the original runs, both recorded in the run's
config: `task`, and a per-call token cap (default 8192), because the original
512-token cap turned out to cut off most gpt-oss answers (results/diagnostics.md).

    python3 tools/run_task.py --model=<together model> [--task=math500] [--n=100]
                              [--seed=42] [--max-tokens=8192] [--pilot=3]

--pilot=N runs N questions and writes the run to the scratch path given by
TTC_PILOT_OUT (default: not saved) instead of run_cache/, so a cost check never
lands in the analysed results. Billed: about 20 calls per question.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sys
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.env_fix import repair_ssl_env  # noqa: E402

repair_ssl_env()

import ttc_core as core  # noqa: E402
from app import cache, runner  # noqa: E402

TASKS = {
    "math500": {
        "dataset": "HuggingFaceH4/MATH-500 (test), integer-answer problems only",
        "hf": ("HuggingFaceH4/MATH-500", None, "test"),
    },
}


def arg(name: str, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(f"--{name}=")), default)


def load_questions(task: str, n: int, seed: int) -> list[dict]:
    """Same shape the GSM8K loader produces, so the runner needs no changes.

    `answer` is the reference solution followed by "#### <answer>", the GSM8K
    convention `ttc_core.gold_answer` parses. `gsm8k_index` is the field every
    downstream step uses as the problem id; for this task it holds the row index
    in the task's own dataset (the run's `config.task` says which dataset).
    """
    from datasets import load_dataset

    name, subset, split = TASKS[task]["hf"]
    rows = load_dataset(name, subset, split=split)
    eligible = [i for i, r in enumerate(rows) if re.fullmatch(r"-?\d+", r["answer"].strip())]
    chosen = random.Random(seed).sample(eligible, n)
    return [
        {
            "question": rows[i]["problem"],
            "answer": f"{rows[i]['solution']}\n#### {rows[i]['answer'].strip()}",
            "gsm8k_index": i,
            "level": rows[i]["level"],
            "subject": rows[i]["subject"],
        }
        for i in chosen
    ]


async def main() -> int:
    model = arg("model")
    task = arg("task", "math500")
    if not model or task not in TASKS:
        print(__doc__)
        return 2
    seed = int(arg("seed", 42))
    cap = int(arg("max-tokens", 8192))
    pilot = arg("pilot")
    n = int(pilot) if pilot else int(arg("n", 100))

    questions = load_questions(task, n, seed)
    indices = [q["gsm8k_index"] for q in questions]
    config = {
        "task": task,
        "dataset": TASKS[task]["dataset"],
        "question_count": n,
        "seed": seed,
        "model": model,
        "parallel_n": core.PARALLEL_N,
        "sequential_rounds": core.SEQUENTIAL_ROUNDS,
        "checkpoints": list(core.PARALLEL_CHECKPOINTS),
        "max_tokens_per_call": cap,
        "max_concurrency": core.MAX_CONCURRENCY,
        "question_indices": indices,
        "estimated_api_calls": n * core.CALLS_PER_QUESTION,
    }
    base = cache.cache_key(
        model=model, seed=seed, question_indices=indices, parallel_n=core.PARALLEL_N,
        sequential_rounds=core.SEQUENTIAL_ROUNDS, max_tokens_per_call=cap,
        checkpoints=list(core.PARALLEL_CHECKPOINTS), system_prompt=core.SYSTEM_PROMPT,
        revise_prompt=core.REVISE_PROMPT,
    )
    # The task is part of the experiment, so it is part of the key.
    key = hashlib.md5(f"{base}:{task}".encode()).hexdigest()

    # Every core call goes through call_model, whose default cap is the original
    # experiment's 512; raise it for this run only, without touching the core.
    # Each completed call is also appended to a checkpoint, because the runner
    # discards a whole run when one call finally fails (out of credit, network),
    # and those calls are already paid for. A rerun replays the checkpoint: the
    # k-th identical request gets the k-th saved response, which is exact for
    # greedy calls and an equally valid draw for the 16 exchangeable samples.
    checkpoint = (None if pilot else REPO_ROOT / "run_cache" / f"partial_{key}.jsonl")
    saved: dict[str, list] = {}
    if checkpoint and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            saved.setdefault(entry["h"], []).append((entry["text"], entry["tokens"]))
    replayed = {"n": 0}
    seen: dict[str, int] = {}
    original_call = core.call_model

    async def capped(client, messages, temperature, *args, **kwargs):
        kwargs.setdefault("max_tokens", cap)
        h = hashlib.sha256(json.dumps([model, messages, temperature, kwargs["max_tokens"]],
                                      sort_keys=True).encode()).hexdigest()
        k = seen.get(h, 0)
        seen[h] = k + 1
        if k < len(saved.get(h, [])):
            replayed["n"] += 1
            return saved[h][k]
        text, tokens = await original_call(client, messages, temperature, *args, **kwargs)
        if checkpoint:
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"h": h, "text": text, "tokens": tokens}) + "\n")
        return text, tokens

    core.call_model = capped
    if saved:
        print(f"resuming: {sum(len(v) for v in saved.values())} saved calls in {checkpoint.name}", flush=True)

    if pilot:
        target = os.environ.get("TTC_PILOT_OUT")

        def save_pilot(_key, payload):
            if target:
                Path(target).write_text(json.dumps(payload, indent=2), encoding="utf-8")

        cache.save = save_pilot
        runner.cache.save = save_pilot

    state = runner.RunState(uuid.uuid4().hex[:12], config, questions, key)
    print(f"{model} on {task}: {n} questions, cap {cap} tokens, key {key}", flush=True)
    await runner._execute(state)
    if state.status != "done":
        print(f"FAILED: {state.error}", file=sys.stderr)
        if checkpoint and checkpoint.exists():
            print(f"completed calls are kept in run_cache/{checkpoint.name}; rerun the same "
                  f"command to resume", file=sys.stderr)
        return 1
    print(f"done in {state.duration_s}s, {state.api_calls} calls "
          f"({replayed['n']} replayed from the checkpoint, not re-billed)"
          + ("" if pilot else f" -> run_cache/{key}.json"))
    if checkpoint and checkpoint.exists():
        checkpoint.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
