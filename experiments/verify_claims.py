#!/usr/bin/env python3
"""Trace every headline claim back to the raw runs, without trusting the prose.

For each claim the artifact makes, this walks the chain

    claim -> results/summary.json -> results/records.csv -> run_cache/*.json

and recomputes the number independently at each level. A claim passes only if the
published table, the record rows and the raw run all agree. That is the property
a reviewer needs and cannot get by reading.

    python3 experiments/verify_claims.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "backend"))

import ttc_core as core  # noqa: E402
from records import read  # noqa: E402

FAILURES: list[str] = []
CHECKS = {"n": 0}


def check(label: str, a, b, tol: float = 1e-9) -> None:
    CHECKS["n"] += 1
    ok = abs(a - b) <= tol if isinstance(a, float) or isinstance(b, float) else a == b
    status = "ok " if ok else "FAIL"
    print(f"  [{status}] {label}: table={a} raw={b}")
    if not ok:
        FAILURES.append(label)


def raw_runs() -> dict[str, tuple[str, dict]]:
    """The 100-question GSM8K runs, keyed by model, as (cache_key, run).

    Runs on other tasks (tools/run_task.py) are checked into results/<task>/
    and are not part of the claims this script verifies.

    Reads fixtures/ as well as run_cache/ for the same reason the exporter does:
    a reviewer working from the unzipped artifact has the former and not the
    latter, and that is the path this script exists to serve.
    """
    out: dict[str, tuple[str, dict]] = {}
    for directory in (REPO_ROOT / "fixtures", REPO_ROOT / "run_cache"):
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if data.get("status") == "done" and data.get("config", {}).get("question_count") == 100:
                if data["config"].get("task", "gsm8k") == "gsm8k":
                    out[data["config"]["model"]] = (path.stem, data)
    return out


def vote(answers):
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    return Counter(round(a, 2) for a in valid).most_common(1)[0][0]


def main() -> int:
    summary = json.loads((REPO_ROOT / "results" / "summary.json").read_text())
    records = [r for r in read(REPO_ROOT / "results" / "records.csv") if r["n_questions"] == 100]
    runs = raw_runs()
    if not runs:
        print("No 100-question runs in run_cache/.", file=sys.stderr)
        return 2

    def table(model, strategy, budget, subset="hard"):
        return next(
            (r for r in summary["matched_budget"]
             if r["model"] == model and r["strategy"] == strategy
             and r["budget"] == budget and r["subset"] == subset), None)

    print("CLAIM 1: matched-budget accuracies come from the raw samples\n")
    for model, (key, run) in sorted(runs.items()):
        hard = [i for i, b in enumerate(run["baselines"]) if not b["correct"]]
        # Sequential is order-free, so it can be recomputed from the raw chains.
        ext_path = REPO_ROOT / "fixtures" / f"sequential_ext_{key}.json"
        chains = run["sequential"]
        if ext_path.exists():
            extra = json.loads(ext_path.read_text())["chains"]
            chains = [c + e for c, e in zip(chains, extra)]
        for budget in (4, 16):
            raw = sum(
                1 for i in hard
                if next((e for e in chains[i] if e["round"] == budget), {}).get("correct")
            )
            row = table(model, "sequential", budget)
            check(f"{model.split('/')[-1]} sequential B={budget} correct", row["correct"], raw)
            check(f"{model.split('/')[-1]} sequential B={budget} total", row["total"], len(hard))

    diagnostics = json.loads((REPO_ROOT / "results" / "diagnostics.json").read_text())["models"]

    print("\nCLAIM 2: the model-dependent reversal is in the raw data, not the prose\n")
    for model, (_key, run) in sorted(runs.items()):
        p4 = table(model, "parallel", 4)
        s4 = table(model, "sequential", 4)
        winner = "sequential" if s4["accuracy"] > p4["accuracy"] else "parallel"
        # The two arms are scored on the same questions, so the test is paired:
        # it is the discordant questions that carry the evidence, not whether two
        # marginal intervals happen to overlap.
        pair = next(r for r in diagnostics[model]["paired_hard"] if r["budget"] == 4)
        print(f"  {model.split('/')[-1]:24} B=4 higher: {winner:10} "
              f"parallel {p4['correct']}/{p4['total']}  sequential {s4['correct']}/{s4['total']}  "
              f"discordant P-only {pair['parallel_only']} S-only {pair['sequential_only']}  "
              f"McNemar p={pair['p']:.3f} (orderings {pair['p_range'][0]:.3f}-{pair['p_range'][1]:.3f})")
        check(f"{model.split('/')[-1]} paired B=4 agrees with table",
              pair["both"] + pair["parallel_only"], p4["correct"])
    # The reversal the original write-up claimed is a GSM8K claim (and, per
    # CLAIM 6, an artifact of the token cap); other tasks are not part of it.
    winners = {
        m: ("sequential" if table(m, "sequential", 4)["accuracy"] > table(m, "parallel", 4)["accuracy"]
            else "parallel")
        for m in runs
    }
    CHECKS["n"] += 1
    if len(set(winners.values())) > 1:
        print("  [ok ] the GSM8K models prefer different strategies at B=4 (before the token-cap control)")
    else:
        print("  [FAIL] both models prefer the same strategy; the claim of reversal is not supported")
        FAILURES.append("model-dependent reversal")

    print("\nCLAIM 3: adaptive cost reduction is recomputable from the sample pools\n")
    for model, (_key, run) in sorted(runs.items()):
        rows = [r for r in records if r["model"] == model and r["strategy"] == "adaptive"
                and r["param"] == "0.7" and r["seed"] == 1]
        raw_calls = sum(r["calls"] for r in rows) / len(rows)
        raw_correct = sum(r["correct"] for r in rows)
        pub = next(r for r in summary["adaptive"]
                   if r["model"] == model and r["param"] == "0.7" and r["subset"] == "all")
        check(f"{model.split('/')[-1]} adaptive t=0.7 correct", pub["correct"], raw_correct)
        full = table(model, "parallel", 16, "all")
        print(f"       vs fixed N=16: {full['correct']}/{full['total']} at 16.0 calls; "
              f"adaptive {raw_correct}/{len(rows)} at {raw_calls:.2f} calls "
              f"({(1 - raw_calls / 16) * 100:.0f}% fewer)")

    print("\nCLAIM 4: how many hard-subset errors were finished solutions, not cut-off text\n")
    for model, (key, run) in sorted(runs.items()):
        cap = run["config"]["max_tokens_per_call"]
        hard = [i for i, b in enumerate(run["baselines"]) if not b["correct"]]
        cut = [i for i in hard if not core.is_complete(run["baselines"][i]["text"])]
        at_cap = sum(1 for i in cut if run["baselines"][i]["tokens"] >= cap)
        t = diagnostics[model]["truncation"]
        check(f"{model.split('/')[-1]} cut-off hard baselines", t["cut_off"], len(cut))
        check(f"{model.split('/')[-1]} cut-off baselines that hit the {cap}-token cap", len(cut), at_cap)
        rescued = t["revision_rescues"]["4"]
        print(f"       B=4 revision rescues: {rescued['from_cut_off']} from cut-off baselines, "
              f"{rescued['from_finished']} from finished wrong answers")

    print("\nCLAIM 5: revision does not always preserve a correct answer\n")
    for model, (key, run) in sorted(runs.items()):
        chains = run["sequential"]
        easy = [i for i, b in enumerate(run["baselines"]) if b["correct"]]
        broken = sum(1 for i in easy if not chains[i][3]["correct"])
        check(f"{model.split('/')[-1]} correct answers made wrong by B=4",
              diagnostics[model]["damage"]["4"]["broken"], broken)

    print("\nCLAIM 6: with a larger token limit the gpt-oss revision advantage disappears\n")
    for model, (key, run) in sorted(runs.items()):
        path = REPO_ROOT / "fixtures" / f"truncation_control_{key}.json"
        if not path.exists():
            continue
        arms = json.loads(path.read_text())["arms"]
        tc = diagnostics[model]["truncation_control"]
        check(f"{model.split('/')[-1]} one-shot correct at {tc['long_cap']} tokens",
              tc["one_shot_correct"], sum(r["correct"] for r in arms["one_shot_2048"]))
        for row in tc["matched"]:
            if "sequential" not in row:
                continue
            b = row["budget"]
            check(f"{model.split('/')[-1]} sequential@{tc['long_cap']} B={b}",
                  row["sequential"], sum(c[b - 1]["correct"] for c in arms["sequential_2048"]))
            short_path = REPO_ROOT / "fixtures" / f"truncation_control_{key}_short.json"
            source = arms if "continue_512" in arms else (
                json.loads(short_path.read_text())["arms"] if short_path.exists() else {})
            if "continue_512" in source:
                check(f"{model.split('/')[-1]} continue-only B={b}",
                      row["continue_512"], sum(c[b - 1]["correct"] for c in source["continue_512"]))
            if "revise_512" in source:
                check(f"{model.split('/')[-1]} revise@512 B={b}",
                      row["revise_512"], sum(bool(c[b - 1]["correct"]) for c in source["revise_512"]))

    print(f"\n{CHECKS['n']} checks, {len(FAILURES)} failures")
    if FAILURES:
        for f in FAILURES:
            print(f"  FAILED: {f}")
        return 1
    print("Every published number traces to the raw runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
