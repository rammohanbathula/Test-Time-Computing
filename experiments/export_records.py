#!/usr/bin/env python3
"""Turn every completed run into the flat record table the rest of the project reads.

Reads the cached runs and their companion files (sequential extensions, verifier
arm) and emits one row per (model, strategy, budget, problem, seed). Nothing here
generates model output; it is a pure transformation of results already on disk, so
it is safe to re-run at any time and costs nothing.

Seeds are permutations of the recorded sample pool. Majority vote over "the first
4 of 16" depends on which 4, and the recorded order is one arbitrary draw, so the
parallel arm is evaluated over several orderings and the spread between them is
reported rather than hidden. Sequential chains have no such freedom (round r
depends on r-1), so they carry seed 0.

    python3 experiments/export_records.py [--seeds=5] [--out=results/records.csv]
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "backend"))

import ttc_core as core  # noqa: E402
from records import Record, write  # noqa: E402

CACHE = REPO_ROOT / "run_cache"
FIXTURES = REPO_ROOT / "fixtures"
BUDGETS = [1, 2, 4, 8, 16]
ADAPTIVE_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ADAPTIVE_MIN_N = 2


def vote(answers: list) -> float | None:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    return Counter(round(a, 2) for a in valid).most_common(1)[0][0]


def load_runs() -> list[tuple[str, dict]]:
    """Completed runs from the local cache and from the bundled fixtures.

    Both, because the analysis pipeline must not depend on having started the web
    server: a reviewer who unzips the artifact and runs one command has fixtures/
    and no run_cache/, and that is the path that has to work. Where the same run
    exists in both, the local cache wins, since it is the one the user paid for.
    """
    runs: dict[str, dict] = {}
    for directory in (FIXTURES, CACHE):  # cache second so it overwrites fixtures
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            # fixtures/ also holds analysis outputs that are not runs.
            if data.get("status") == "done" and "config" in data:
                runs[path.stem] = data
    return sorted(runs.items())


def extension_for(key: str) -> list[list[dict]] | None:
    path = FIXTURES / f"sequential_ext_{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["chains"]
    except (json.JSONDecodeError, OSError, KeyError):
        return None


def verifier_for(key: str) -> dict | None:
    path = FIXTURES / f"verifier_{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def records_for_run(key: str, run: dict, seeds: int) -> list[Record]:
    model = run["config"]["model"]
    n_q = run["config"]["question_count"]
    pool_n = run["config"]["parallel_n"]
    questions = run["questions"]
    rows: list[Record] = []

    subset_of = {
        i: ("easy" if run["baselines"][i]["correct"] else "hard")
        for i in range(len(questions))
    }
    pid = {i: questions[i]["gsm8k_index"] for i in range(len(questions))}

    # -- one-shot ---------------------------------------------------------
    for i, baseline in enumerate(run["baselines"]):
        if not baseline:
            continue
        rows.append(Record(
            run_key=key, n_questions=n_q, model=model, strategy="one_shot", param="", budget=1,
            problem_id=pid[i], seed=0, subset=subset_of[i],
            correct=int(bool(baseline["correct"])), calls=1,
            tokens=baseline["tokens"], depth=1,
        ))

    # -- parallel, over several orderings of the pool ----------------------
    for seed in range(1, seeds + 1):
        rng = random.Random(1000 + seed)
        for i in range(len(questions)):
            pool = [s for s in run["parallel_samples"][i] if s]
            order = list(range(len(pool)))
            rng.shuffle(order)
            gold = questions[i]["gold"]
            for b in BUDGETS:
                if b > len(pool):
                    continue
                drawn = [pool[j] for j in order[:b]]
                picked = vote([s["answer"] for s in drawn])
                rows.append(Record(
                    run_key=key, n_questions=n_q, model=model, strategy="parallel", param="", budget=b,
                    problem_id=pid[i], seed=seed, subset=subset_of[i],
                    correct=int(core.is_correct(picked, gold)), calls=b,
                    tokens=sum(s["tokens"] for s in drawn), depth=1,
                ))

    # -- sequential, chains extended where available ----------------------
    extension = extension_for(key)
    for i in range(len(questions)):
        chain = run["sequential"][i] + (extension[i] if extension else [])
        by_round = {e["round"]: e for e in chain}
        for b in BUDGETS:
            entry = by_round.get(b)
            if entry is None:
                continue
            rows.append(Record(
                run_key=key, n_questions=n_q, model=model, strategy="sequential", param="", budget=b,
                problem_id=pid[i], seed=0, subset=subset_of[i],
                correct=int(bool(entry["correct"])), calls=b,
                tokens=entry["tokens"], depth=b,
                latency_ms=None,
            ))

    # -- verify and select, at the one budget it was measured at ----------
    verifier = verifier_for(key)
    if verifier:
        for row in verifier["rows"]:
            i = row["index"]
            rows.append(Record(
                run_key=key, n_questions=n_q, model=model, strategy="verify_select", param="", budget=pool_n + 1,
                problem_id=pid[i], seed=0, subset=subset_of[i],
                correct=int(bool(row["correct"])),
                calls=pool_n + (0 if row.get("forced") else 1),
                tokens=sum(s["tokens"] for s in run["parallel_samples"][i] if s) + row.get("tokens", 0),
                depth=2,
            ))

    # -- adaptive: realised cost per problem, per ordering -----------------
    for threshold in ADAPTIVE_THRESHOLDS:
        for seed in range(1, seeds + 1):
            rng = random.Random(2000 + seed)
            for i in range(len(questions)):
                pool = [s for s in run["parallel_samples"][i] if s]
                if not pool:
                    continue
                order = list(range(len(pool)))
                rng.shuffle(order)
                drawn, used, tokens = [], 0, 0
                for j in order:
                    drawn.append(pool[j]["answer"])
                    tokens += pool[j]["tokens"]
                    used += 1
                    if used < ADAPTIVE_MIN_N:
                        continue
                    picked = vote(drawn)
                    counts = Counter(round(a, 2) for a in drawn if a is not None)
                    lead = counts.most_common(1)[0][1] if counts else 0
                    if picked is not None and lead / used >= threshold:
                        break
                    if used >= len(pool):
                        break
                picked = vote(drawn)
                rows.append(Record(
                    run_key=key, n_questions=n_q, model=model, strategy="adaptive", param=f"{threshold}",
                    budget=pool_n, problem_id=pid[i], seed=seed, subset=subset_of[i],
                    correct=int(core.is_correct(picked, questions[i]["gold"])),
                    calls=used, tokens=tokens,
                    # Samples after the first block are drawn one at a time and
                    # checked in between, so the policy is serial past that point.
                    depth=max(1, used - ADAPTIVE_MIN_N + 1),
                ))
    return rows


def main() -> int:
    seeds = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--seeds=")), 5)
    out = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--out=")), "results/records.csv")

    runs = load_runs()
    if not runs:
        print("No completed runs in run_cache/.", file=sys.stderr)
        return 1

    # GSM8K runs go to results/records.csv exactly as before. Runs on any other
    # task (tools/run_task.py) go to results/<task>/records.csv, so adding a task
    # never changes the original results.
    by_task: dict[str, list[Record]] = {}
    for key, run in runs:
        task = run["config"].get("task", "gsm8k")
        produced = records_for_run(key, run, seeds)
        by_task.setdefault(task, []).extend(produced)
        print(f"  {run['config']['model']:26} {task:8} {run['config']['question_count']:>4} questions "
              f"-> {len(produced):>6} records")

    for task, rows in sorted(by_task.items()):
        target = REPO_ROOT / (out if task == "gsm8k" else f"results/{task}/records.csv")
        path = write(rows, target)
        print(f"\n{len(rows)} records -> {path.relative_to(REPO_ROOT)}")
        print("by strategy:", dict(Counter(r.strategy for r in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
