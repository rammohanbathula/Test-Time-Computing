#!/usr/bin/env python3
"""Why does self-revision do nothing, and can a different prompt fix it?

The main experiment reports that sequential scaling barely moves: across the
bundled runs the model left its answer unchanged in 17 of 20 questions, and most
revision rounds contain self-confirming language. That is a *no-op*, not a failed
correction, and a no-op has causes worth separating:

  H1  Greedy decoding. Revisions run at temperature 0, so if the model's most
      likely continuation is "this is correct", it emits that same continuation
      every round. There is no mechanism by which it could ever explore.
  H2  The prompt offers an exit. The notebook's REVISE_PROMPT says "If it's
      already correct, briefly confirm why and restate it", confirming is both
      permitted and cheaper than re-deriving.
  H3  Self-anchoring. The wrong reasoning is in context and framed as the
      model's own, which is the most persuasive possible framing.

This runs the control and three interventions over the SAME hard questions,
continuing the SAME baseline conversations, for the same number of rounds. The
only thing that varies is the named factor.

Nothing here changes the main experiment. `ttc_core.REVISE_PROMPT` remains the
notebook's, verbatim; these variants live only in this script.

    python3 tools/revision_diagnostic.py <cache_key> [--limit N]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.env_fix import repair_ssl_env  # noqa: E402

repair_ssl_env()

import httpx  # noqa: E402
import ttc_core as core  # noqa: E402

CACHE_DIR = REPO_ROOT / "run_cache"
FIXTURES = REPO_ROOT / "fixtures"

# H2: no exit clause, re-derivation is the only permitted action.
REVISE_NO_EXIT = (
    "Re-solve this problem from the beginning using a different method than you "
    "used above. Do not check or restate your previous work; derive the answer "
    "independently, then state it. End with a final line in exactly this format:\n"
    "Final Answer: <number>"
)

# H3: strip the self-framing. The solution is someone else's, and it is asserted
# to contain an error, so agreeing is no longer the path of least resistance.
REVISE_ADVERSARIAL = (
    "You are grading another student's solution to this problem. It contains at "
    "least one error. Identify the error, explain it, and give the corrected "
    "solution. End with a final line in exactly this format:\n"
    "Final Answer: <number>"
)

VARIANTS = [
    ("control",     core.REVISE_PROMPT,   0.0, "the notebook's prompt, greedy (what the main run does)"),
    ("sampled",     core.REVISE_PROMPT,   0.7, "H1: same prompt, temperature 0.7"),
    ("no_exit",     REVISE_NO_EXIT,       0.0, "H2: re-derive, no permission to confirm"),
    ("adversarial", REVISE_ADVERSARIAL,   0.0, "H3: it's someone else's work and it's wrong"),
]


async def run_variant(client, sem, baseline, gold, prompt, temperature, api_key, model, rounds):
    """One revision chain, identical to ttc_core.run_sequential_rounds except that
    the prompt and temperature are the variables under test."""
    messages = list(baseline["messages"])
    answers = []
    for _ in range(2, rounds + 1):
        messages.append({"role": "user", "content": prompt})
        text, _tok = await core.call_model(client, messages, temperature, sem, api_key, model)
        messages.append({"role": "assistant", "content": text})
        answers.append(core.extract_answer(text))
    return answers


async def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--limit=")), None)
    if not args:
        print(__doc__)
        return 2
    path = CACHE_DIR / f"{args[0]}.json"
    if not path.exists():
        print(f"No cached run at {path}", file=sys.stderr)
        return 2
    run = json.loads(path.read_text())
    model = run["config"]["model"]
    rounds = run["config"]["sequential_rounds"]
    api_key = [l.split("=", 1)[1].strip() for l in open(REPO_ROOT / "backend" / ".env")
               if l.startswith("TOGETHER_API_KEY=")][0]

    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    if limit:
        hard = hard[:limit]
    if not hard:
        print("This run has no hard questions, so there is nothing for revision to fix.")
        return 1

    print(f"model            : {model}")
    print(f"hard questions   : {len(hard)} of {len(run['baselines'])}")
    print(f"rounds per chain : {rounds - 1} revisions")
    print(f"calls            : {len(hard) * (rounds - 1) * len(VARIANTS)}\n")

    sem = asyncio.Semaphore(core.MAX_CONCURRENCY)
    results: dict[str, list] = {}
    async with httpx.AsyncClient() as client:
        for name, prompt, temperature, label in VARIANTS:
            # Rebuild each baseline conversation exactly as the main run had it,
            # so every variant starts from the identical wrong answer.
            tasks = []
            for i in hard:
                baseline = {
                    "messages": [
                        {"role": "system", "content": core.SYSTEM_PROMPT},
                        {"role": "user", "content": run["questions"][i]["question"]},
                        {"role": "assistant", "content": run["baselines"][i]["text"]},
                    ]
                }
                tasks.append(run_variant(client, sem, baseline, run["questions"][i]["gold"],
                                         prompt, temperature, api_key, model, rounds))
            chains = await asyncio.gather(*tasks)

            rescued = changed = 0
            rows = []
            for i, answers in zip(hard, chains):
                gold = run["questions"][i]["gold"]
                start = run["baselines"][i]["answer"]
                final_ok = core.is_correct(answers[-1], gold)
                ever_ok = any(core.is_correct(a, gold) for a in answers)
                moved = any(a != start for a in answers)
                rescued += final_ok
                changed += moved
                rows.append({"index": i, "gold": gold, "baseline": start,
                             "answers": answers, "final_correct": final_ok,
                             "ever_correct": ever_ok, "changed": moved})
            results[name] = {"label": label, "temperature": temperature,
                             "prompt": prompt, "rows": rows,
                             "rescued": rescued, "changed": changed, "n": len(hard)}
            print(f"  {name:12} {label}")
            print(f"  {'':12} changed its answer {changed}/{len(hard)} · "
                  f"ended correct {rescued}/{len(hard)}\n")

    out = FIXTURES / f"revision_diagnostic_{args[0]}.json"
    out.write_text(json.dumps({
        "source_run": run["run_id"], "cache_key": args[0], "model": model,
        "hard_indices": hard, "rounds": rounds, "variants": results,
        "questions": [{"index": i, "question": run["questions"][i]["question"],
                       "gold": run["questions"][i]["gold"],
                       "baseline_answer": run["baselines"][i]["answer"]} for i in hard],
    }, indent=2))
    print(f"written -> {out.relative_to(REPO_ROOT)}")

    best = max(results.items(), key=lambda kv: kv[1]["rescued"])
    ctrl = results["control"]["rescued"]
    print(f"\ncontrol rescued {ctrl}/{len(hard)}; best variant is {best[0]} at "
          f"{best[1]['rescued']}/{len(hard)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
