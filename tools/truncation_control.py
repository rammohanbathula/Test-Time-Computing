#!/usr/bin/env python3
"""Was revision correcting answers, or finishing ones the token cap cut off?

On gpt-oss-120b, 16 of the 17 hard questions are baselines cut off at the
512-token cap, and every revision rescue started from one. Each revision round
gets a fresh 512 tokens, so "revision rescued it" is consistent with two
different stories: the model noticed and fixed an error, or it simply got room
to finish. This runs the controls that separate them, on the SAME hard questions:

    one_shot_2048    one greedy answer with a 2048-token cap. If most hard
                     questions come out right, they were never hard, only long.
    parallel_2048    16 samples at temperature 0.7, 2048-token cap: the matched
                     parallel arm once truncation is removed.
    sequential_2048  the one_shot_2048 answer revised 3 times with the original
                     REVISE_PROMPT, 2048-token cap: the matched sequential arm.
    continue_512     the ORIGINAL cut-off baseline conversation, followed by a
                     prompt that only says "continue", 3 rounds at the original
                     512 cap. No critique, no request to check. If this rescues
                     as much as revision did, the rescues were completion.

Nothing here changes the main experiment or its numbers. Output goes to
fixtures/truncation_control_<cache_key>.json, saved after every arm so a failure
part-way does not discard calls already paid for.

    python3 tools/truncation_control.py [cache_key]   # default: the gpt-oss-120b run
    python3 tools/truncation_control.py <cache_key> --openrouter=deepinfra/bf16 [--calibrate-only]
    python3 tools/truncation_control.py <cache_key> --openrouter=coreweave/fp4 --short-only

Calls: 17 + 17*16 + 17*3 + 17*3 = 391 for the bundled run.

--openrouter=<provider tag> reaches the model through OpenRouter, pinned to one
provider with no fallback, for a model Together no longer serves (gpt-oss-20b).
A different host cannot replay the original Together baselines, so three extra
arms start from a fresh baseline on that host instead:

    baseline_512     one greedy answer at the original 512 cap. Doubles as the
                     calibration: if this host does not cut off the hard
                     questions the way the original run did, the control is
                     not comparable, and --calibrate-only stops here.
    revise_512       baseline_512 revised with the original REVISE_PROMPT, the
                     original sequential arm replayed on this host.
    continue_512     baseline_512 continued with CONTINUE_PROMPT.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.env_fix import repair_ssl_env  # noqa: E402

repair_ssl_env()

import httpx  # noqa: E402
import ttc_core as core  # noqa: E402

FIXTURES = REPO_ROOT / "fixtures"
DEFAULT_KEY = "7287f26a1860f3184ed8eb076fa59e83"  # openai/gpt-oss-120b, 100 questions
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
LONG_CAP = 2048
SAMPLES = 16
ROUNDS = 4  # including the first answer, as in the main experiment

CONTINUE_PROMPT = (
    "Your previous response was cut off before you finished. Continue exactly where "
    "you left off. Do not re-check or change anything you already wrote. End with a "
    "final line in exactly this format:\nFinal Answer: <number>"
)


def record(text: str | None, tokens: int, gold: float, cap: int) -> dict:
    # Some hosts return null content when hidden reasoning used the whole token
    # budget; Together returned "". Same outcome: nothing visible to grade.
    text = text or ""
    answer = core.extract_answer(text)
    return {
        "answer": answer,
        "correct": core.is_correct(answer, gold),
        "complete": core.is_complete(text),
        "tokens": tokens,
        "at_cap": tokens >= cap,
        "text": text,
    }


async def chain(call, messages, first, prompt, gold, cap):
    """Rounds 2..ROUNDS appended to an existing conversation."""
    messages = list(messages)
    rounds = [first]
    for _ in range(2, ROUNDS + 1):
        messages.append({"role": "user", "content": prompt})
        text, tokens = await call(messages, 0.0, cap)
        messages.append({"role": "assistant", "content": text})
        rounds.append(record(text, tokens, gold, cap))
    return rounds


def env_key(name: str) -> str:
    return [l.split("=", 1)[1].strip() for l in open(REPO_ROOT / "backend" / ".env")
            if l.startswith(f"{name}=")][0]


async def main() -> int:
    key = next((a for a in sys.argv[1:] if not a.startswith("--")), DEFAULT_KEY)
    pinned = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--openrouter=")), None)
    calibrate_only = "--calibrate-only" in sys.argv
    # --short-only: only the 512-token arms (fresh baseline, continue, revise),
    # written to their own file. Used when the host that ran the 2048-token arms
    # cannot finish the 512-token ones, so the two hosts never mix in one table.
    short_only = "--short-only" in sys.argv
    run = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    model = run["config"]["model"]
    if pinned:
        api_key = env_key("OPENROUTER_API_KEY")
        host = {"url": OPENROUTER_URL,
                "extra_body": {"provider": {"order": [pinned], "allow_fallbacks": False}}}
        host_name = f"OpenRouter, pinned to {pinned}"
    else:
        api_key = env_key("TOGETHER_API_KEY")
        host = {}
        host_name = "Together AI"
    hard = [i for i, b in enumerate(run["baselines"]) if not b["correct"]]
    out_path = FIXTURES / f"truncation_control_{key}{'_short' if short_only else ''}.json"
    out = {
        "source_run": key,
        "model": model,
        "host": host_name,
        "date": time.strftime("%Y-%m-%d"),
        "long_cap": LONG_CAP,
        "short_cap": run["config"]["max_tokens_per_call"],
        "hard_indices": hard,
        "gsm8k_indices": [run["questions"][i]["gsm8k_index"] for i in hard],
        "golds": [run["questions"][i]["gold"] for i in hard],
        "arms": {},
        "calls": 0,
    }

    # Resume: arms already saved by an interrupted run on the same host are kept,
    # not re-billed, and the run date stays the date those calls were made.
    if out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if previous.get("host", "Together AI") == host_name:
            out["arms"], out["calls"] = previous["arms"], previous["calls"]
            out["date"] = previous.get("date", out["date"])

    def save():
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    async def stage(name, make, calls_per_question):
        if name in out["arms"]:
            print(f"  {name}: already saved, skipped", flush=True)
            return
        out["arms"][name] = await asyncio.gather(*[make(k, i) for k, i in enumerate(hard)])
        out["calls"] += len(hard) * calls_per_question
        save()
        print(f"  {name} done ({time.time() - started:.0f}s)", flush=True)

    # OpenRouter rate-limits bursts harder than Together did; lower it if a run 429s.
    sem = asyncio.Semaphore(int(os.environ.get("TTC_CONTROL_CONCURRENCY", core.MAX_CONCURRENCY)))
    started = time.time()
    async with httpx.AsyncClient() as client:

        async def call(messages, temperature, cap):
            return await core.call_model(client, messages, temperature, sem, api_key, model,
                                         max_tokens=cap, **host)

        def prompt_for(i):
            return [{"role": "system", "content": core.SYSTEM_PROMPT},
                    {"role": "user", "content": run["questions"][i]["question"]}]

        async def one(i, temperature, cap=LONG_CAP):
            text, tokens = await call(prompt_for(i), temperature, cap)
            return record(text, tokens, run["questions"][i]["gold"], cap)

        print(f"{model} via {host_name}: {len(hard)} hard questions", flush=True)

        if pinned:
            short = out["short_cap"]
            await stage("baseline_512", lambda k, i: one(i, 0.0, short), 1)
            base = out["arms"]["baseline_512"]
            original_cut = sum(1 for i in hard if not core.is_complete(run["baselines"][i]["text"]))
            print(f"  calibration at {short} tokens: {sum(not r['complete'] for r in base)}/{len(hard)} "
                  f"cut off (original run: {original_cut}/{len(hard)}), "
                  f"{sum(r['correct'] for r in base)}/{len(hard)} correct (original: 0)", flush=True)
            if calibrate_only:
                print(f"{out['calls']} calls -> {out_path.relative_to(REPO_ROOT)}")
                return 0

        if not short_only:
            await stage("one_shot_2048", lambda k, i: one(i, 0.0), 1)

        async def pool(k, i):
            return await asyncio.gather(*[one(i, 0.7) for _ in range(SAMPLES)])

        if not short_only:
            await stage("parallel_2048", pool, SAMPLES)

        async def deep(k, i):
            first = out["arms"]["one_shot_2048"][k]
            messages = prompt_for(i) + [{"role": "assistant", "content": first["text"]}]
            return await chain(call, messages, first, core.REVISE_PROMPT,
                               run["questions"][i]["gold"], LONG_CAP)

        if not short_only:
            await stage("sequential_2048", deep, ROUNDS - 1)

        short = out["short_cap"]

        def short_start(k, i):
            # The original Together baseline where it can be replayed; on another
            # host, that host's own baseline, so both 512 arms share a start.
            if pinned:
                return out["arms"]["baseline_512"][k]
            b = run["baselines"][i]
            return record(b["text"], b["tokens"], b["gold"], short)

        async def from_short(k, i, prompt):
            first = short_start(k, i)
            messages = prompt_for(i) + [{"role": "assistant", "content": first["text"]}]
            return await chain(call, messages, first, prompt, run["questions"][i]["gold"], short)

        await stage("continue_512", lambda k, i: from_short(k, i, CONTINUE_PROMPT), ROUNDS - 1)
        if pinned:
            await stage("revise_512", lambda k, i: from_short(k, i, core.REVISE_PROMPT), ROUNDS - 1)

    print(f"{out['calls']} calls -> {out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
