"""Selects teaching examples out of a completed run.

This is presentation logic, not experiment logic: it re-reads a finished run and
picks the questions that make the mechanism visible. It computes no accuracy and
no token total of its own, every number it returns was produced by `ttc_core`
and is passed through unchanged.

Why the examples are *derived* rather than hardcoded: the lesson has to keep
telling the truth on a run it has never seen. So it looks for two archetypes and
reports honestly when a run does not contain them.

  hero   , a question the baseline got wrong, where the 16-sample vote landed
             on the right answer. The case FOR parallel scaling.
  counter, a question where all 16 samples returned the same wrong answer.
             The case AGAINST it, and the sharpest illustration of why voting is
             not a general error-corrector: there is nothing to out-vote.
             Known label errors are never picked: a pool that unanimously gives
             the arithmetically right answer against a wrong gold label is a
             lesson about evaluation, and is returned separately as `label_error`.

Every example also says whether its responses were cut off at the token cap, so
the page never presents "ran out of tokens" as "reasoned to a wrong answer".
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import ttc_core as core

from .config import FIXTURES_DIR


def _histogram(samples: list[dict], gold: float) -> list[dict]:
    """The 16 answers as a distribution, the shape of what the model believes.

    Rounded exactly the way `majority_vote` rounds before counting, so the bars a
    reader sees are the bars the vote was actually taken over.
    """
    values = [s["answer"] for s in samples if s and s["answer"] is not None]
    tally = Counter(round(v, 2) for v in values)
    bars = [
        {"value": value, "count": count, "correct": core.is_correct(value, gold)}
        for value, count in tally.most_common()
    ]
    unparsed = sum(1 for s in samples if s and s["answer"] is None)
    if unparsed:
        bars.append({"value": None, "count": unparsed, "correct": False})
    return bars


def _detail(run: dict, index: int) -> dict:
    question = run["questions"][index]
    baseline = run["baselines"][index]
    pool = run["parallel_samples"][index]
    row = run["parallel"][index]
    chain = run["sequential"][index]
    gold = question["gold"]
    checkpoints = run["config"]["checkpoints"]
    final_n = checkpoints[-1]
    cap = run["config"]["max_tokens_per_call"]
    label_error = core.KNOWN_LABEL_ERRORS.get(question.get("gsm8k_index"))

    return {
        "index": index,
        "gsm8k_index": question.get("gsm8k_index"),
        "question": question["question"],
        "gold": gold,
        "gold_solution": question["answer"],
        "label_error": {"dataset_label": label_error[0], "correct": label_error[1]} if label_error else None,
        "baseline": baseline,
        "baseline_cut_off": not core.is_complete(baseline.get("text")),
        # Samples store no text, so hitting the cap is the only signal available.
        "samples_at_cap": sum(1 for s in pool if s and s["tokens"] >= cap),
        "token_cap": cap,
        "histogram": _histogram(pool, gold),
        # Ordered, so the reader can re-take the vote over any prefix themselves.
        # This is exactly the prefix-reuse the experiment relies on: the four
        # checkpoints were never four separate runs, just prefixes of this list.
        "samples": [
            {"answer": s["answer"], "tokens": s["tokens"], "correct": core.is_correct(s["answer"], gold)}
            for s in pool if s
        ],
        "sample_count": sum(1 for s in pool if s),
        "distinct_answers": len({round(s["answer"], 2) for s in pool if s and s["answer"] is not None}),
        "vote": {
            "n": final_n,
            "answer": row[f"parallel_n{final_n}_vote"] if row else None,
            "correct": row[f"parallel_n{final_n}_correct"] if row else None,
            "tokens": row[f"parallel_n{final_n}_tokens"] if row else None,
        },
        "sequential": chain,
        "sequential_correct": chain[-1]["correct"] if chain else None,
        "sequential_tokens": chain[-1]["tokens"] if chain else None,
    }


def revision_behaviour(run: dict) -> dict[str, Any]:
    """How much did self-revision actually revise, split by whether it was right?

    Aggregating over all questions hides the finding. Split, the two halves say
    different things: on questions it already had right the model mostly confirms
    (but not always: `damaged` counts correct answers it revised into wrong
    ones), and on questions it had wrong it sometimes moves but not toward the
    answer. Together that is not "revision is weak at correcting" but "revision
    cannot tell whether it needs to correct", which is exactly the job the
    verifier does in the setups this technique comes from.
    """

    def summarise(indices: list[int]) -> dict[str, int]:
        unchanged = wandered = rescued = damaged = 0
        for i in indices:
            chain = run["sequential"][i]
            if not chain:
                continue
            answers = [c["answer"] for c in chain]
            if len(set(answers)) == 1:
                unchanged += 1
            else:
                wandered += 1
            if not chain[0]["correct"] and chain[-1]["correct"]:
                rescued += 1
            if chain[0]["correct"] and not chain[-1]["correct"]:
                damaged += 1
        return {
            "n": len(indices),
            "unchanged": unchanged,
            "changed": wandered,
            "rescued": rescued,
            "damaged": damaged,
        }

    easy = [i for i, b in enumerate(run["baselines"]) if b and b["correct"]]
    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    overall = summarise(easy + hard)
    return {
        "questions": overall["n"],
        "unchanged": overall["unchanged"],
        "changed": overall["changed"],
        "rescued": overall["rescued"],
        "damaged": overall["damaged"],
        "when_right": summarise(easy),
        "when_wrong": summarise(hard),
    }


def coverage_stats(run: dict) -> dict[str, Any]:
    """Was the right answer anywhere in the sample pool?

    This is the number that makes the two strategies commensurable, and it costs
    nothing to compute because the samples are already recorded.

    Coverage of a fixed pool is a hard ceiling on any rule that selects from it.
    Majority vote, best-of-N, a trained verifier: every one of them can only
    *select* from what was sampled, so if the correct answer is not in these 16,
    none of them can produce it. That is a statement about this pool, not about
    N: drawing more samples can add the answer, and coverage generally rises with
    N even when vote accuracy does not. Sequential revision is not bounded by the
    pool. It writes a new answer each round, so it can reach one the sampler
    never proposed, and `escaped_pool` counts exactly the questions where it did.
    `escaped_cut_off` counts how many of those started from a baseline cut off at
    the token cap, where the later rounds may have finished a solution rather
    than corrected one.

    That asymmetry is the mechanism behind the paper's claim that the two
    strategies suit different questions, and it is visible directly in the data
    rather than having to be taken on trust.
    """
    n_final = run["config"]["checkpoints"][-1]
    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]

    covered, vote_got, escaped = [], [], []
    for i in hard:
        gold = run["questions"][i]["gold"]
        answers = [s["answer"] for s in run["parallel_samples"][i] if s]
        in_pool = any(core.is_correct(a, gold) for a in answers)
        row = run["parallel"][i]
        chain = run["sequential"][i]
        if in_pool:
            covered.append(i)
        if row and row[f"parallel_n{n_final}_correct"]:
            vote_got.append(i)
        if chain and chain[-1]["correct"] and not in_pool:
            escaped.append(i)

    return {
        "hard": len(hard),
        "covered": len(covered),
        "vote_captured": len(vote_got),
        # Coverage the vote failed to convert: present in the pool, out-voted.
        "left_on_table": len(covered) - len(vote_got),
        "escaped_pool": len(escaped),
        "escaped_cut_off": sum(
            1 for i in escaped if not core.is_complete(run["baselines"][i].get("text"))
        ),
        "escaped_indices": escaped,
        "covered_indices": covered,
    }


def truncation_stats(run: dict) -> dict[str, Any]:
    """How many hard-subset errors were finished solutions, and how many were not.

    A response cut off at the token cap has no final line, and the grader then
    takes its last number, usually an intermediate value. Those questions land
    in the hard subset without the model ever committing to a wrong answer, and
    a revision round, which gets a fresh token budget, can finish them. The main
    runs alone cannot separate that completion effect from self-correction;
    tools/truncation_control.py does (see `truncation_control`).
    """
    cap = run["config"]["max_tokens_per_call"]
    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    cut = {i for i in hard if not core.is_complete(run["baselines"][i].get("text"))}
    rescued = [i for i in hard if run["sequential"][i] and run["sequential"][i][-1]["correct"]]
    samples = [s for i in hard for s in run["parallel_samples"][i] if s]
    return {
        "token_cap": cap,
        "hard": len(hard),
        "cut_off": len(cut),
        "finished_wrong": len(hard) - len(cut),
        "revision_rescued": len(rescued),
        "rescued_from_cut_off": sum(1 for i in rescued if i in cut),
        "hard_samples": len(samples),
        "hard_samples_at_cap": sum(1 for s in samples if s["tokens"] >= cap),
    }


def rescue_stats(run: dict) -> dict[str, Any]:
    """Per-strategy outcomes on the hard questions, what each one actually saved."""
    checkpoints = run["config"]["checkpoints"]
    final_n = checkpoints[-1]
    hard = [i for i, b in enumerate(run["baselines"]) if b and not b["correct"]]
    easy = [i for i, b in enumerate(run["baselines"]) if b and b["correct"]]

    def vote_ok(i):
        row = run["parallel"][i]
        return bool(row and row[f"parallel_n{final_n}_correct"])

    def seq_ok(i):
        chain = run["sequential"][i]
        return bool(chain and chain[-1]["correct"])

    return {
        "hard": len(hard),
        "easy": len(easy),
        "vote_rescued": sum(1 for i in hard if vote_ok(i)),
        "revision_rescued": sum(1 for i in hard if seq_ok(i)),
        # Damage matters as much as rescue: a strategy that fixes one question and
        # breaks another has bought nothing.
        "vote_broke": sum(1 for i in easy if not vote_ok(i)),
        "revision_broke": sum(1 for i in easy if not seq_ok(i)),
    }


def truncation_control(cache_key: str) -> dict[str, Any] | None:
    """Results of tools/truncation_control.py for this run, if it was ever run.

    The same hard questions rerun with a larger token cap, plus a chain that only
    asks the model to continue its cut-off answer. Counts at the budgets every
    arm reached, so the page can say what the control found instead of only
    that one would be needed.
    """
    path = FIXTURES_DIR / f"truncation_control_{cache_key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    arms = dict(data["arms"])
    # 512-token arms from a separate run on another host (--short-only), used as
    # one set and labelled with that host, when the first host did not finish them.
    short_host = None
    short_path = FIXTURES_DIR / f"truncation_control_{cache_key}_short.json"
    if "continue_512" not in arms and short_path.exists():
        try:
            short = json.loads(short_path.read_text(encoding="utf-8"))
            arms["continue_512"] = short["arms"]["continue_512"]
            short_host = f"{short['host']}, {short['date']}"
        except (json.JSONDecodeError, OSError, KeyError):
            pass
    if not all(name in arms for name in ("one_shot_2048", "parallel_2048", "sequential_2048")):
        return None  # an interrupted run; show nothing rather than half a table
    # The continue-only arm can be missing when the host failed before it ran.
    has_continue = "continue_512" in arms
    rounds = len(arms["sequential_2048"][0])

    # The first seeded sample ordering, exactly as experiments/diagnostics.py and
    # export_records.py draw it, so this table matches results/diagnostics.md.
    rng = random.Random(1001)
    orders = []
    for pool in arms["parallel_2048"]:
        order = list(range(len(pool)))
        rng.shuffle(order)
        orders.append(order)

    def votes(k: int, n: int) -> bool:
        pool = arms["parallel_2048"][k]
        return core.is_correct(core.majority_vote([pool[j] for j in orders[k][:n]]), data["golds"][k])

    by_budget = []
    for b in (1, 2, 4, 8, 16):
        if b > rounds:
            break
        by_budget.append({
            "budget": b,
            "parallel": sum(votes(k, b) for k in range(len(data["golds"]))),
            "sequential": sum(c[b - 1]["correct"] for c in arms["sequential_2048"]),
            "continue_short": (sum(c[b - 1]["correct"] for c in arms["continue_512"])
                               if has_continue else None),
        })
    return {
        "n": len(data["hard_indices"]),
        "host": data.get("host", "Together AI"),
        "date": data.get("date", "2026-10-26"),
        "short_host": short_host,
        "long_cap": data["long_cap"],
        "short_cap": data["short_cap"],
        "calls": data["calls"],
        "one_shot_correct": sum(r["correct"] for r in arms["one_shot_2048"]),
        "one_shot_complete": sum(r["complete"] for r in arms["one_shot_2048"]),
        "revision_changed": sum(
            1 for c in arms["sequential_2048"] if len({r["answer"] for r in c}) > 1
        ),
        "by_budget": by_budget,
    }


def verifier_arm(cache_key: str) -> dict[str, Any] | None:
    """Results of tools/verifier_arm.py for this run, if it was ever run.

    Optional by design. The arm costs extra calls, so a run that has not had it
    computed simply omits the section rather than showing an empty one.
    """
    path = FIXTURES_DIR / f"verifier_{cache_key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def revision_variants(cache_key: str) -> dict[str, Any] | None:
    """Results of tools/revision_diagnostic.py, if it was run against THIS run.

    Keyed by run, because variant results are only meaningful against the
    questions and baseline conversations they were produced from. Showing another
    run's numbers here would be worse than showing none.
    """
    path = FIXTURES_DIR / f"revision_diagnostic_{cache_key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    variants = data["variants"]
    control = variants.get("control", {})
    control_rescued = control.get("rescued", 0)
    n = control.get("n", 0)

    ranked = sorted(variants.items(), key=lambda kv: kv[1]["rescued"], reverse=True)
    best_name, best = ranked[0]
    worst_name, worst = ranked[-1]
    margin = best["rescued"] - control_rescued

    # A one-question margin on a subset this size is noise, and calling it a
    # result would be the single easiest way for this page to mislead someone.
    # Anything that loses more than one question to the control is called out as
    # harmful, because "we tried it and it made things worse" is the more useful
    # lesson and the one people skip reporting.
    if margin >= 2:
        verdict = "helped"
    elif margin <= -2:
        verdict = "hurt"
    else:
        verdict = "noise"

    harmful = [
        {"name": name, "rescued": v["rescued"], "label": v["label"]}
        for name, v in variants.items()
        if name != "control" and control_rescued - v["rescued"] >= 2
    ]

    return {
        "n": n,
        "control_rescued": control_rescued,
        "control_changed": control.get("changed"),
        "best_name": best_name,
        "best_rescued": best["rescued"],
        "best_label": best["label"],
        "worst_name": worst_name,
        "worst_rescued": worst["rescued"],
        "margin": margin,
        "verdict": verdict,
        "helped": verdict == "helped",
        "harmful": harmful,
        "variants": [
            {"name": name, "label": v["label"], "temperature": v["temperature"],
             "changed": v["changed"], "rescued": v["rescued"], "n": v["n"]}
            for name, v in variants.items()
        ],
    }


def build(run: dict, cache_key: str | None = None) -> dict[str, Any]:
    """Assemble the lesson payload for one completed run."""
    baselines = run["baselines"]
    parallel = run["parallel"]
    sequential = run["sequential"]
    checkpoints = run["config"]["checkpoints"]
    final_n = checkpoints[-1]

    hard = [i for i, b in enumerate(baselines) if b and not b["correct"]]

    def vote_ok(i: int) -> bool:
        return bool(parallel[i] and parallel[i][f"parallel_n{final_n}_correct"])

    def seq_ok(i: int) -> bool:
        return bool(sequential[i] and sequential[i][-1]["correct"])

    def unanimous(i: int) -> bool:
        # Every sample must have produced an answer: two agreeing samples out of
        # sixteen, with the rest unparseable, is not "all sixteen agreed".
        pool = [s for s in run["parallel_samples"][i] if s]
        if not pool or any(s["answer"] is None for s in pool):
            return False
        return len({round(s["answer"], 2) for s in pool}) == 1

    def mislabelled(i: int) -> bool:
        return run["questions"][i].get("gsm8k_index") in core.KNOWN_LABEL_ERRORS

    def finished(i: int) -> bool:
        return core.is_complete(baselines[i].get("text"))

    def decisive(i: int) -> bool:
        # The vote won outright, not on a tie broken by sample order.
        counts = Counter(round(s["answer"], 2) for s in run["parallel_samples"][i]
                         if s and s["answer"] is not None).most_common(2)
        return vote_ok(i) and (len(counts) < 2 or counts[0][1] > counts[1][1])

    teachable = [i for i in hard if not mislabelled(i)]

    def first_match(*rules) -> int | None:
        # Not `next(...) or next(...)`: question 0 is a valid index and falsy, so
        # an `or` chain silently skips it and falls through to a worse rule.
        for rule in rules:
            for i in teachable:
                if rule(i):
                    return i
        return None

    # hero: the clearest case for voting. Best is one where revision also failed,
    # because then the same question separates the two strategies by itself, and
    # one whose baseline finished, so the opening error is a real wrong answer.
    hero_index = first_match(
        lambda i: decisive(i) and not seq_ok(i) and finished(i),
        lambda i: decisive(i) and finished(i),
        decisive,
        lambda i: vote_ok(i) and not seq_ok(i),
        vote_ok,
        lambda i: True,
    )
    # counter: voting cannot fix what the model is unanimously wrong about. A
    # finished wrong answer is preferred over a cut-off one, because only the
    # former shows the model committing to the error.
    counter_index = first_match(
        lambda i: unanimous(i) and not vote_ok(i) and finished(i),
        lambda i: unanimous(i) and not vote_ok(i),
        lambda i: not vote_ok(i) and finished(i) and i != hero_index,
        lambda i: not vote_ok(i) and i != hero_index,
    )

    hero = _detail(run, hero_index) if hero_index is not None else None
    counter = _detail(run, counter_index) if counter_index is not None else None
    label_error_index = next((i for i in hard if mislabelled(i)), None)
    label_error = _detail(run, label_error_index) if label_error_index is not None else None

    # A question revision got right that no sample proposed. Where one exists it
    # is the single strongest piece of evidence in the run, so it is pulled out
    # by name rather than left for a reader to find, preferring one whose
    # baseline finished, so the rescue is not just a solution being completed.
    escaped = coverage_stats(run)["escaped_indices"]
    escaped_index = next((i for i in escaped if finished(i)), escaped[0] if escaped else None)
    escapee = _detail(run, escaped_index) if escaped_index is not None else None

    # What the same token budget buys, three ways, the comparison the x-axis of
    # the chart is making, stated in units a reader already has intuition for.
    easy, hard_panel = run["chart_data"]["easy"], run["chart_data"]["hard"]
    panel = hard_panel if hard_panel["n"] else easy
    budget = None
    if panel["n"] and panel["parallel"]["x"][-1] and panel["sequential"]["x"][0]:
        one_answer = panel["sequential"]["x"][0]
        budget = {
            "parallel_tokens": panel["parallel"]["x"][-1],
            "sequential_tokens": panel["sequential"]["x"][-1],
            "one_answer_tokens": one_answer,
            "parallel_equivalent_answers": panel["parallel"]["x"][-1] / one_answer,
            "sequential_equivalent_answers": panel["sequential"]["x"][-1] / one_answer,
            "subset": panel["label"],
        }

    return {
        "run_id": run["run_id"],
        "config": run["config"],
        "counts": {
            "questions": len(baselines),
            "easy": easy["n"],
            "hard": hard_panel["n"],
        },
        "hero": hero,
        "counter": counter,
        "escapee": escapee,
        "label_error": label_error,
        "truncation": truncation_stats(run),
        "truncation_control": truncation_control(cache_key) if cache_key else None,
        "budget": budget,
        "chart_data": run["chart_data"],
        "summary": core.interpret(run["chart_data"]),
        "rescue": rescue_stats(run),
        "coverage": coverage_stats(run),
        "verifier": verifier_arm(cache_key) if cache_key else None,
        "revision_variants": revision_variants(cache_key) if cache_key else None,
        "revision_behaviour": revision_behaviour(run),
        # Stated rather than assumed, so the lesson can admit when the run it was
        # handed does not contain the example it wanted to show.
        "availability": {
            "has_hard": bool(hard),
            "hero_is_hard": hero_index in hard if hero_index is not None else False,
            "hero_vote_rescued": vote_ok(hero_index) if hero_index is not None else False,
            "hero_revision_failed": (not seq_ok(hero_index)) if hero_index is not None else False,
            "counter_is_unanimous": unanimous(counter_index) if counter_index is not None else False,
        },
    }
