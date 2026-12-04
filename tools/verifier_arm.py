#!/usr/bin/env python3
"""A third way to spend test-time compute: choose instead of count.

The main experiment has two arms. Parallel counts its samples (majority vote)
and sequential rewrites its answer (self-revision). This adds the arm the
literature actually uses and the lesson otherwise only talks about: keep the same
pool of samples, and pick from it with a judge rather than by frequency.

It is worth measuring because of what the recorded runs already show. On the hard
questions the correct answer is often present in the pool and simply out-voted,
so majority vote leaves accuracy on the table that no extra sampling would
recover. A selection step is the only thing that can convert it.

Two properties make this cheap and fair:

  * The 16 samples are already paid for. Judging costs ONE additional call per
    question, against the 16 the pool cost, so the arm is nearly free in tokens.
  * It is bounded by coverage, exactly like majority vote. A judge can only pick
    an answer that was sampled, so `covered` is the ceiling for this arm too.
    Reporting it against that ceiling rather than against 100% is the honest
    framing, and it is what separates this from self-revision, which is not
    bounded by the pool at all.

Nothing here touches the main experiment. It reads a completed run and writes its
own file.

    python3 tools/verifier_arm.py <cache_key>
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.env_fix import repair_ssl_env  # noqa: E402

repair_ssl_env()

import httpx  # noqa: E402
import ttc_core as core  # noqa: E402

CACHE_DIR = REPO_ROOT / "run_cache"

VERIFIER_PROMPT = (
    "You are checking candidate answers to a maths problem. Several independent "
    "attempts produced the answers listed below, and they disagree. Work the "
    "problem out yourself, then say which of the candidates is correct. You must "
    "choose one of the listed candidates. End your response with a final line in "
    "exactly this format:\n"
    "Final Answer: <number>"
)


def candidates(pool: list[dict]) -> list[tuple[float, int]]:
    """Distinct sampled answers with their frequency, most common first.

    Rounded the way `majority_vote` rounds, so the judge is choosing between
    exactly the options the vote was taken over.
    """
    values = [s["answer"] for s in pool if s and s["answer"] is not None]
    return Counter(round(v, 2) for v in values).most_common()


async def judge(client, sem, question: str, options: list[tuple[float, int]], api_key, model):
    listing = "\n".join(f"- {value:g} (proposed by {count} of the attempts)" for value, count in options)
    messages = [
        {"role": "system", "content": VERIFIER_PROMPT},
        {"role": "user", "content": f"{question}\n\nCandidate answers:\n{listing}"},
    ]
    text, tokens = await core.call_model(client, messages, 0.0, sem, api_key, model)
    return core.extract_answer(text), tokens, text


async def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return 2
    path = CACHE_DIR / f"{args[0]}.json"
    if not path.exists():
        print(f"No cached run at {path}", file=sys.stderr)
        return 2

    run = json.loads(path.read_text())
    model = run["config"]["model"]
    n_final = run["config"]["checkpoints"][-1]
    api_key = [l.split("=", 1)[1].strip() for l in open(REPO_ROOT / "backend" / ".env")
               if l.startswith("TOGETHER_API_KEY=")][0]

    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    if not hard:
        print("No hard questions in this run; the verifier has nothing to choose between.")
        return 1

    print(f"model          : {model}")
    print(f"hard questions : {len(hard)}")
    print(f"extra calls    : {len(hard)} (one per question; the 16 samples are already paid for)\n")

    sem = asyncio.Semaphore(core.MAX_CONCURRENCY)
    rows = []
    async with httpx.AsyncClient() as client:
        async def one(i: int):
            gold = run["questions"][i]["gold"]
            pool = run["parallel_samples"][i]
            options = candidates(pool)
            in_pool = any(core.is_correct(v, gold) for v, _ in options)
            vote_ok = bool(run["parallel"][i] and run["parallel"][i][f"parallel_n{n_final}_correct"])
            if len(options) < 2:
                # Nothing to choose between. Recorded rather than silently skipped:
                # a forced pick is not evidence about the judge either way.
                return {"index": i, "gold": gold, "options": options, "forced": True,
                        "in_pool": in_pool, "vote_correct": vote_ok,
                        "picked": options[0][0] if options else None,
                        "off_ballot": False,
                        "correct": in_pool, "tokens": 0}
            picked, tokens, _text = await judge(
                client, sem, run["questions"][i]["question"], options, api_key, model)
            # The prompt tells the judge to choose from the list. It does not
            # always comply, and when it does not it has stopped being a selector
            # and started solving the problem again. That is a different arm with
            # a different cost model and a different ceiling, so it is counted
            # separately rather than folded into "the verifier captured N".
            off_ballot = picked is not None and not any(
                abs(picked - value) < 1e-4 for value, _ in options
            )
            return {"index": i, "gold": gold, "options": options, "forced": False,
                    "in_pool": in_pool, "vote_correct": vote_ok, "picked": picked,
                    "off_ballot": off_ballot,
                    "correct": core.is_correct(picked, gold), "tokens": tokens}

        rows = await asyncio.gather(*[one(i) for i in hard])

    covered = sum(1 for r in rows if r["in_pool"])
    vote = sum(1 for r in rows if r["vote_correct"])
    judged = sum(1 for r in rows if r["correct"])
    choosable = [r for r in rows if not r["forced"]]
    converted = sum(1 for r in rows if r["in_pool"] and r["correct"])
    off_ballot = sum(1 for r in rows if r.get("off_ballot"))
    off_ballot_right = sum(1 for r in rows if r.get("off_ballot") and r["correct"])

    print(f"  coverage (right answer was in the pool) : {covered}/{len(rows)}   <- ceiling for both")
    print(f"  majority vote captured                  : {vote}/{len(rows)}")
    print(f"  verifier captured                       : {judged}/{len(rows)}")
    print(f"  of the {covered} covered, verifier converted : {converted}")
    print(f"  questions with a real choice to make    : {len(choosable)}/{len(rows)}")
    print(f"  judge ignored the ballot and solved it   : {off_ballot} ({off_ballot_right} of those correct)")

    out = REPO_ROOT / "fixtures" / f"verifier_{args[0]}.json"
    out.write_text(json.dumps({
        "cache_key": args[0], "run_id": run["run_id"], "model": model,
        "prompt": VERIFIER_PROMPT,
        "totals": {"hard": len(rows), "covered": covered, "vote": vote,
                   "verifier": judged, "converted": converted,
                   "choosable": len(choosable),
                   "off_ballot": off_ballot, "off_ballot_right": off_ballot_right,
                   "extra_calls": sum(1 for r in rows if not r["forced"])},
        "rows": rows,
    }, indent=2))
    print(f"\nwritten -> {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
