"""Adaptive test-time compute: spend the budget where it is actually needed.

Fixed-N sampling gives every question the same 16 samples, which is obviously
wasteful: most questions are settled after two or three. An adaptive policy draws
samples one at a time and stops once the answers agree strongly enough, so easy
questions cost two or three calls and only genuinely contested ones cost sixteen.

The decision rule may only use information available at inference time. It never
looks at the gold answer, because a policy that peeks is not a policy, it is an
oracle, and it would report an accuracy nobody can actually obtain. All it sees
is how much its own samples agree so far.

This costs nothing to evaluate. The 16 samples per question are already recorded,
so a stopping rule can be replayed over them. Order matters to the outcome, and
the recorded order is one arbitrary draw, so every policy is averaged over many
random permutations of each pool rather than reported from a single lucky
sequence.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

import ttc_core as core

# Thresholds to sweep. 1.0 means "keep sampling until every sample agrees",
# which degenerates to fixed-N on any contested question.
DEFAULT_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TRIALS = 200


def _vote(answers: list[float]) -> tuple[float | None, int]:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0
    tally = Counter(round(a, 2) for a in valid)
    value, count = tally.most_common(1)[0]
    return value, count


def simulate_question(
    pool: list[dict],
    gold: float,
    threshold: float,
    min_n: int,
    max_n: int,
    trials: int,
    rng: random.Random,
) -> tuple[float, float]:
    """Mean accuracy and mean samples used for one question under one policy."""
    answers = [s["answer"] for s in pool if s]
    per_call_tokens = [s["tokens"] for s in pool if s]
    if not answers:
        return 0.0, 0.0

    correct = 0
    used_total = 0
    order = list(range(len(answers)))
    for _ in range(trials):
        rng.shuffle(order)
        drawn: list[float] = []
        used = 0
        for slot in order:
            drawn.append(answers[slot])
            used += 1
            if used < min_n:
                continue
            value, count = _vote(drawn)
            # Stop as soon as the leading answer holds a large enough share.
            if value is not None and count / used >= threshold:
                break
            if used >= max_n:
                break
        value, _ = _vote(drawn)
        correct += core.is_correct(value, gold)
        used_total += used
    return correct / trials, used_total / trials


def evaluate(
    run: dict,
    thresholds: list[float] | None = None,
    min_n: int = 2,
    trials: int = TRIALS,
    seed: int = 7,
) -> dict[str, Any]:
    """Sweep stopping thresholds and compare against fixed-N sampling.

    Both arms are reported in the same unit, mean samples drawn per question, so
    the comparison is like for like: the question is not whether adaptive is more
    accurate than N=16 but whether it reaches the same accuracy for fewer calls.
    """
    thresholds = thresholds or DEFAULT_THRESHOLDS
    rng = random.Random(seed)
    max_n = run["config"]["parallel_n"]
    checkpoints = run["config"]["checkpoints"]

    easy_idx = [i for i, b in enumerate(run["baselines"]) if b and b["correct"]]
    hard_idx = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    n_questions = len(run["questions"])

    rows = []
    for threshold in thresholds:
        acc_all = cost_all = 0.0
        acc_hard = cost_hard = 0.0
        for i in range(n_questions):
            accuracy, used = simulate_question(
                run["parallel_samples"][i], run["questions"][i]["gold"],
                threshold, min_n, max_n, trials, rng)
            acc_all += accuracy
            cost_all += used
            if i in hard_idx:
                acc_hard += accuracy
                cost_hard += used
        rows.append({
            "threshold": threshold,
            "accuracy": acc_all / n_questions,
            "mean_samples": cost_all / n_questions,
            "hard_accuracy": (acc_hard / len(hard_idx)) if hard_idx else None,
            "hard_mean_samples": (cost_hard / len(hard_idx)) if hard_idx else None,
        })

    # Fixed-N reference, straight from the checkpoint table the run already has.
    fixed = []
    for n in checkpoints:
        acc = sum(1 for row in run["parallel"] if row and row[f"parallel_n{n}_correct"])
        hard_acc = sum(1 for i in hard_idx if run["parallel"][i][f"parallel_n{n}_correct"])
        fixed.append({
            "n": n,
            "accuracy": acc / n_questions,
            "mean_samples": float(n),
            "hard_accuracy": (hard_acc / len(hard_idx)) if hard_idx else None,
            "hard_mean_samples": float(n),
        })

    # Summarising this needs care. "Matches N=16 exactly" is the cleanest claim
    # but it will often be just out of reach, and reporting nothing in that case
    # would hide a policy that gets within a rounding error for a quarter of the
    # cost. So three framings, and the UI uses whichever is true.
    full = fixed[-1]
    by_cost = sorted(rows, key=lambda r: r["mean_samples"])

    match = next((r for r in by_cost if r["accuracy"] >= full["accuracy"] - 1e-9), None)
    near = next((r for r in by_cost if r["accuracy"] >= full["accuracy"] - 0.01), None)
    # The strongest honest claim when neither holds: the most expensive fixed-N
    # setting that some adaptive policy beats outright on both axes.
    dominated = None
    for f in reversed(fixed[:-1]):
        winner = next(
            (r for r in by_cost
             if r["accuracy"] >= f["accuracy"] and r["mean_samples"] < f["mean_samples"]),
            None,
        )
        if winner:
            dominated = {"fixed": f, "policy": winner}
            break

    return {
        "thresholds": rows,
        "fixed": fixed,
        "max_n": max_n,
        "trials": trials,
        "min_n": min_n,
        "questions": n_questions,
        "easy": len(easy_idx),
        "hard": len(hard_idx),
        "full": full,
        "match": match,
        "near": near,
        "dominated": dominated,
        "saving": None if not match else round(1 - match["mean_samples"] / full["mean_samples"], 4),
        "near_saving": None if not near else round(1 - near["mean_samples"] / full["mean_samples"], 4),
    }
