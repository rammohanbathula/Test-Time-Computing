#!/usr/bin/env python3
"""Checks on what the matched-budget numbers can and cannot be read as.

`analyse.py` reports accuracy. This script asks whether that accuracy means what
the lesson says it means, using only the recorded runs (no API calls):

    truncation    Was a "wrong" answer a finished wrong solution, or a response cut
                  off at the token cap whose last intermediate number got parsed?
                  Revision that rescues a cut-off answer may be completing it rather
                  than correcting it, and these runs cannot tell the two apart.
    paired        Parallel and sequential are scored on the same questions, so the
                  comparison is paired. Exact McNemar on the discordant questions,
                  instead of reading overlap between two marginal intervals.
    damage        Correct answers that revision turned wrong, per budget.
    ties          Questions where the full 16-sample vote is tied, so the winner
                  depends on sample order even at B=16.
    coverage      Fixed-pool coverage (was the answer anywhere in the 16?) against
                  coverage as N grows (expected over orderings) and vote accuracy.
    input tokens  Completion tokens are not the whole cost: every revision resends
                  the conversation. Estimated where the full text was recorded.
    label errors  Rows from ttc_core.KNOWN_LABEL_ERRORS, and the hard-subset
                  results with those rows removed.

Writes results/diagnostics.json and results/diagnostics.md.

    python3 experiments/diagnostics.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "backend"))

import ttc_core as core  # noqa: E402
from export_records import BUDGETS, extension_for, load_runs, vote  # noqa: E402

# Same orderings export_records.py uses for the parallel arm, so "seed 1" here is
# the seed 1 reported in the tables.
ORDER_SEED_BASE = 1000

# Characters per token for the input-token estimate. A rough constant for English
# and arithmetic under BPE tokenizers; the estimate is labelled as one everywhere.
CHARS_PER_TOKEN = 4.0


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


_ORDERS: dict[tuple[int, int], list[list[int]]] = {}


def seed_order(run: dict, i: int, seed: int) -> list[int]:
    """Question i's sample order under `seed`, exactly as export_records.py drew it.

    The exporter shuffles every question from one generator per seed, in question
    order, so an order can only be reproduced by replaying the whole sequence.
    """
    cache_key = (id(run), seed)
    if cache_key not in _ORDERS:
        rng = random.Random(ORDER_SEED_BASE + seed)
        orders = []
        for samples in run["parallel_samples"]:
            order = list(range(sum(1 for s in samples if s)))
            rng.shuffle(order)
            orders.append(order)
        _ORDERS[cache_key] = orders
    return _ORDERS[cache_key][i]


def chains_for(key: str, run: dict) -> list[list[dict]]:
    extension = extension_for(key)
    return [c + (extension[i] if extension else []) for i, c in enumerate(run["sequential"])]


def parallel_correct(run: dict, i: int, budget: int, seed: int) -> bool:
    pool = [s for s in run["parallel_samples"][i] if s]
    drawn = [pool[j]["answer"] for j in seed_order(run, i, seed)[:budget]]
    return core.is_correct(vote(drawn), run["questions"][i]["gold"])


def sequential_correct(chain: list[dict], budget: int) -> bool | None:
    entry = next((e for e in chain if e["round"] == budget), None)
    return None if entry is None else bool(entry["correct"])


def truncation(run: dict, chains: list[list[dict]], cap: int) -> dict:
    baselines = run["baselines"]
    hard = [i for i, b in enumerate(baselines) if not b["correct"]]
    easy = [i for i, b in enumerate(baselines) if b["correct"]]
    cut = [i for i in hard if not core.is_complete(baselines[i]["text"])]
    finished = [i for i in hard if i not in cut]

    def at_cap(indices):
        samples = [s for i in indices for s in run["parallel_samples"][i] if s]
        return {"at_cap": sum(1 for s in samples if s["tokens"] >= cap), "samples": len(samples)}

    def gold_in_text(i: int) -> bool:
        # The right number was already written somewhere in the cut-off text, so a
        # "rescue" may only have needed the model to reach its final line.
        gold = run["questions"][i]["gold"]
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", baselines[i]["text"] or "")
        return any(core.is_correct(float(n.replace(",", "")), gold) for n in numbers
                   if n.replace(",", "").replace("-", "").replace(".", ""))

    rescues = {}
    for b in BUDGETS[1:]:
        got = [i for i in hard if sequential_correct(chains[i], b)]
        rescues[b] = {
            "rescued": len(got),
            "from_cut_off": sum(1 for i in got if i in cut),
            "from_cut_off_gold_in_text": sum(1 for i in got if i in cut and gold_in_text(i)),
            "from_finished": sum(1 for i in got if i in finished),
        }
    return {
        "hard": len(hard),
        "cut_off": len(cut),
        "finished_wrong": len(finished),
        "finished_wrong_ids": [run["questions"][i]["gsm8k_index"] for i in finished],
        "easy_cut_off": sum(1 for i in easy if not core.is_complete(baselines[i]["text"])),
        "hard_samples": at_cap(hard),
        "easy_samples": at_cap(easy),
        "revision_rescues": rescues,
    }


def paired(run: dict, chains: list[list[dict]], subset: list[int], seeds: int) -> list[dict]:
    out = []
    for b in BUDGETS:
        per_seed = []
        for seed in range(1, seeds + 1):
            par_only = seq_only = both = neither = 0
            for i in subset:
                p = parallel_correct(run, i, b, seed)
                s = sequential_correct(chains[i], b)
                if s is None:
                    continue
                if p and s:
                    both += 1
                elif p:
                    par_only += 1
                elif s:
                    seq_only += 1
                else:
                    neither += 1
            per_seed.append({"seed": seed, "parallel_only": par_only, "sequential_only": seq_only,
                             "both": both, "neither": neither,
                             "p": mcnemar_exact(par_only, seq_only)})
        out.append({"budget": b, **per_seed[0],
                    "p_range": [min(r["p"] for r in per_seed), max(r["p"] for r in per_seed)]})
    return out


def damage(run: dict, chains: list[list[dict]]) -> dict:
    easy = [i for i, b in enumerate(run["baselines"]) if b["correct"]]
    out = {"easy": len(easy)}
    for b in BUDGETS[1:]:
        broken = [run["questions"][i]["gsm8k_index"] for i in easy
                  if sequential_correct(chains[i], b) is False]
        out[b] = {"broken": len(broken), "ids": broken}
    return out


def ties(run: dict, subset: list[int]) -> dict:
    tied = []
    for i in subset:
        answers = [round(s["answer"], 2) for s in run["parallel_samples"][i]
                   if s and s["answer"] is not None]
        top = Counter(answers).most_common(2)
        if len(top) == 2 and top[0][1] == top[1][1]:
            tied.append(run["questions"][i]["gsm8k_index"])
    return {"n": len(subset), "tied_at_16": len(tied), "ids": tied}


def coverage(run: dict, subset: list[int], seeds: int) -> list[dict]:
    """Coverage@N is exact over orderings: with c correct of 16, the chance that a
    random N-prefix holds at least one is 1 - C(16-c, N) / C(16, N)."""
    out = []
    for b in BUDGETS:
        expected = 0.0
        for i in subset:
            pool = [s for s in run["parallel_samples"][i] if s]
            c = sum(1 for s in pool if core.is_correct(s["answer"], run["questions"][i]["gold"]))
            expected += 1 - math.comb(len(pool) - c, b) / math.comb(len(pool), b)
        votes = [sum(parallel_correct(run, i, b, seed) for i in subset) for seed in range(1, seeds + 1)]
        out.append({"budget": b, "coverage_expected": expected, "vote_correct_seed1": votes[0],
                    "vote_correct_range": [min(votes), max(votes)], "n": len(subset)})
    return out


def input_tokens(run: dict, subset: list[int]) -> dict:
    """Estimated input tokens per question, B <= SEQUENTIAL_ROUNDS only.

    Parallel resends the same prompt B times. Revision call k resends the prompt
    plus every earlier response and revise instruction. Past the recorded rounds
    the response text was not stored, so no estimate is made there.
    """
    rounds = run["config"]["sequential_rounds"]
    per_budget = {}
    for b in [x for x in BUDGETS if x <= rounds]:
        par = seq = 0.0
        for i in subset:
            prompt = len(core.SYSTEM_PROMPT) + len(run["questions"][i]["question"])
            par += b * prompt
            chain = run["sequential"][i]
            context = prompt
            seq += prompt
            for k in range(1, b):
                context += len(chain[k - 1]["text"] or "") + len(core.REVISE_PROMPT)
                seq += context
        per_budget[b] = {"parallel": par / len(subset) / CHARS_PER_TOKEN,
                         "sequential": seq / len(subset) / CHARS_PER_TOKEN}
    return per_budget


def accuracy_without(run, chains, hard, drop_ids, seeds):
    kept = [i for i in hard if run["questions"][i]["gsm8k_index"] not in drop_ids]
    rows = []
    for b in BUDGETS:
        rows.append({"budget": b, "n": len(kept),
                     "parallel_seed1": sum(parallel_correct(run, i, b, 1) for i in kept),
                     "sequential": sum(bool(sequential_correct(chains[i], b)) for i in kept)})
    return rows


def truncation_control(key: str, run: dict, seeds: int) -> dict | None:
    """Results of tools/truncation_control.py for this run, if it was run.

    Same hard questions, rerun with a 2048-token cap (one shot, 16 samples,
    revision) plus a continue-only chain at the original cap. Parallel orderings
    use the same seeded scheme as the main analysis, over this question list.
    """
    path = REPO_ROOT / "fixtures" / f"truncation_control_{key}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    arms = dict(data["arms"])
    # The 512-token arms can come from a separate run on another host
    # (truncation_control.py --short-only) when the first host could not finish
    # them. They are used as one self-contained set, baseline, continue and
    # revise together, and reported with their own host.
    short_host = None
    short_path = REPO_ROOT / "fixtures" / f"truncation_control_{key}_short.json"
    if "continue_512" not in arms and short_path.exists():
        short = json.loads(short_path.read_text(encoding="utf-8"))
        for name in ("baseline_512", "continue_512", "revise_512"):
            arms[name] = short["arms"][name]
        short_host = f"{short['host']}, {short['date']}"
    n = len(data["hard_indices"])
    golds = data["golds"]
    budgets = [b for b in BUDGETS if b <= len(arms.get("parallel_2048", [[]])[0])]

    def votes(budget: int, seed: int) -> list[bool]:
        rng = random.Random(ORDER_SEED_BASE + seed)
        out = []
        for k, pool in enumerate(arms["parallel_2048"]):
            order = list(range(len(pool)))
            rng.shuffle(order)
            out.append(core.is_correct(vote([pool[j]["answer"] for j in order[:budget]]), golds[k]))
        return out

    # The 512-token revision to compare "continue" against: replayed on the same
    # host when the control ran elsewhere, otherwise the original run's chains.
    original = arms.get("revise_512") or [run["sequential"][i] for i in data["hard_indices"]]
    seq_rounds = len(arms["sequential_2048"][0])
    rows = []
    for b in budgets:
        p = votes(b, 1)
        per_seed = [sum(votes(b, s)) for s in range(1, seeds + 1)]
        row = {"budget": b, "n": n, "parallel": sum(p),
               "parallel_range": [min(per_seed), max(per_seed)]}
        if b <= seq_rounds:
            s = [c[b - 1]["correct"] for c in arms["sequential_2048"]]
            row["sequential"] = sum(s)
            row["parallel_only"] = sum(1 for x, y in zip(p, s) if x and not y)
            row["sequential_only"] = sum(1 for x, y in zip(p, s) if y and not x)
            row["p"] = mcnemar_exact(row["parallel_only"], row["sequential_only"])
            # A control can be saved without its 512-token arms (e.g. the host
            # was overloaded); those cells are then reported as missing.
            row["continue_512"] = (sum(c[b - 1]["correct"] for c in arms["continue_512"])
                                   if "continue_512" in arms else None)
            # On another host the comparison revision must come from that host;
            # the original chains only stand in when the control replayed them.
            same_host_revision = "revise_512" in arms or "baseline_512" not in arms
            row["revise_512"] = (sum(bool(c[b - 1]["correct"]) for c in original)
                                 if same_host_revision else None)
        rows.append(row)

    one = arms["one_shot_2048"]
    samples = [s for pool in arms["parallel_2048"] for s in pool]
    baseline = arms.get("baseline_512")  # from the short run when short_host is set
    return {
        "n": n,
        "host": data.get("host", "Together AI"),
        "date": data.get("date", "2026-10-26"),
        "short_host": short_host,
        "baseline_512_cut_off": sum(not r["complete"] for r in baseline) if baseline else None,
        "long_cap": data["long_cap"],
        "calls": data["calls"],
        "one_shot_correct": sum(r["correct"] for r in one),
        "one_shot_complete": sum(r["complete"] for r in one),
        "one_shot_mean_tokens": sum(r["tokens"] for r in one) / n,
        "samples_complete": sum(s["complete"] for s in samples),
        "samples": len(samples),
        "matched": rows,
    }


def main() -> int:
    seeds = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--seeds=")), 5)
    # GSM8K results live in results/ as they always have; any other task gets its
    # own results/<task>/ folder, so new tasks never change the original files.
    task = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--task=")), "gsm8k")
    out_dir = REPO_ROOT / "results" / ("" if task == "gsm8k" else task)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"label_errors": {str(k): {"dataset_label": v[0], "correct": v[1]}
                                     for k, v in core.KNOWN_LABEL_ERRORS.items()},
                    "models": {}}
    for key, run in load_runs():
        if run["config"]["question_count"] != 100:
            continue
        model = run["config"]["model"]
        if run["config"].get("task", "gsm8k") != task:
            continue
        cap = run["config"]["max_tokens_per_call"]
        chains = chains_for(key, run)
        hard = [i for i, b in enumerate(run["baselines"]) if not b["correct"]]
        everything = list(range(len(run["questions"])))
        trunc = truncation(run, chains, cap)
        # KNOWN_LABEL_ERRORS are GSM8K row ids; they mean nothing on another task.
        label_errors = set(core.KNOWN_LABEL_ERRORS) if task == "gsm8k" else set()
        cut_ids = {run["questions"][i]["gsm8k_index"] for i in hard
                   if not core.is_complete(run["baselines"][i]["text"])}
        report["models"][model] = {
            "run_key": key,
            "token_cap": cap,
            "truncation": trunc,
            "paired_hard": paired(run, chains, hard, seeds),
            "paired_all": paired(run, chains, everything, seeds),
            "damage": damage(run, chains),
            "ties_hard": ties(run, hard),
            "ties_all": ties(run, everything),
            "coverage_hard": coverage(run, hard, seeds),
            "input_tokens_hard": input_tokens(run, hard),
            "hard_without_label_errors": accuracy_without(
                run, chains, hard, label_errors, seeds),
            "hard_finished_only": accuracy_without(
                run, chains, hard, cut_ids | label_errors, seeds),
            "truncation_control": truncation_control(key, run, seeds),
        }

    out = out_dir / "diagnostics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, out_dir / "diagnostics.md")
    print(f"wrote {out.relative_to(REPO_ROOT)} and {(out_dir / 'diagnostics.md').relative_to(REPO_ROOT)}")
    return 0


def _cell(value) -> str:
    return "not run" if value is None else str(value)


def write_markdown(report: dict, path: Path) -> None:
    short = {m: m.split("/")[-1] for m in report["models"]}
    lines = ["<!-- generated by experiments/diagnostics.py; do not edit by hand -->", ""]

    lines += ["### Truncation: why the hard questions were wrong", "",
              "A baseline is *cut off* when it has no `Final Answer:` line (every one also hit the "
              "token cap). Its graded answer is the last number in the partial text.", "",
              "| model | hard | cut off | finished, wrong | hard-question samples at cap | "
              "B=4 rescues from cut-off / finished | of the cut-off rescues, gold already in text |",
              "|---|---|---|---|---|---|---|"]
    for m, d in report["models"].items():
        t = d["truncation"]
        r4 = t["revision_rescues"]["4"] if "4" in t["revision_rescues"] else t["revision_rescues"][4]
        lines.append(f"| {short[m]} | {t['hard']} | {t['cut_off']} | {t['finished_wrong']} | "
                     f"{t['hard_samples']['at_cap']}/{t['hard_samples']['samples']} | "
                     f"{r4['from_cut_off']} / {r4['from_finished']} | "
                     f"{r4['from_cut_off_gold_in_text']} |")

    for m, d in report["models"].items():
        tc = d.get("truncation_control")
        if not tc:
            continue
        lines += ["", f"### Truncation control: {short[m]} hard questions rerun at {tc['long_cap']} tokens",
                  "", f"tools/truncation_control.py, {tc['calls']} calls on {tc['host']}, {tc['date']}, "
                  "separate from the original runs. "
                  + (f"The 512-token columns ran separately on {tc['short_host']}: a fresh "
                     f"512-token baseline there cut off {tc['baseline_512_cut_off']}/{tc['n']}, and "
                     "both 512-token chains continue from it. "
                     if tc.get("short_host") else
                     f"On this host a fresh 512-token baseline cut off {tc['baseline_512_cut_off']}/"
                     f"{tc['n']}; the 512-token columns continue from it. "
                     if tc["baseline_512_cut_off"] is not None else "")
                  + f"Same {tc['n']} questions the "
                  f"512-token run called hard. One-shot at {tc['long_cap']}: "
                  f"{tc['one_shot_correct']}/{tc['n']} correct, {tc['one_shot_complete']}/{tc['n']} "
                  f"finished, {tc['one_shot_mean_tokens']:.0f} tokens on average. Samples finished: "
                  f"{tc['samples_complete']}/{tc['samples']}.", "",
                  "*continue@512* resumes the cut-off 512-token answer with a prompt that only says "
                  "continue; *revise@512* revises the same answer with the original prompt.", "",
                  f"| B | parallel@{tc['long_cap']} (orderings) | sequential@{tc['long_cap']} | P only | S only | "
                  "McNemar p | continue@512 | revise@512 |", "|---|---|---|---|---|---|---|---|"]
        for r in tc["matched"]:
            seq = (f"{r['sequential']} | {r['parallel_only']} | {r['sequential_only']} | {r['p']:.3f} | "
                   f"{_cell(r['continue_512'])} | {_cell(r['revise_512'])}") if "sequential" in r else "- | - | - | - | - | -"
            lines.append(f"| {r['budget']} | {r['parallel']} ({r['parallel_range'][0]}-"
                         f"{r['parallel_range'][1]}) | {seq} |")

    lines += ["", "### Paired comparison, hard subset (sample order seed 1)", "",
              "Discordant questions only: *P only* = parallel right and sequential wrong. "
              "Exact two-sided McNemar p; the range is across the sample orderings.", "",
              "| model | B | P only | S only | p | p across orderings |", "|---|---|---|---|---|---|"]
    for m, d in report["models"].items():
        for row in d["paired_hard"]:
            lines.append(f"| {short[m]} | {row['budget']} | {row['parallel_only']} | "
                         f"{row['sequential_only']} | {row['p']:.3f} | "
                         f"{row['p_range'][0]:.3f}-{row['p_range'][1]:.3f} |")

    lines += ["", "### Hard subset restricted to finished wrong answers", "",
              "Cut-off baselines and known label errors removed. This is the only part of the hard "
              "subset where revision is tested on a completed, incorrect solution.", "",
              "| model | n | " + " | ".join(f"B={b} P / S" for b in BUDGETS) + " |",
              "|---|---|" + "---|" * len(BUDGETS)]
    for m, d in report["models"].items():
        rows = d["hard_finished_only"]
        lines.append(f"| {short[m]} | {rows[0]['n']} | " + " | ".join(
            f"{r['parallel_seed1']} / {r['sequential']}" for r in rows) + " |")

    lines += ["", "### Revision turning correct answers wrong", "",
              "| model | easy | " + " | ".join(f"B={b}" for b in BUDGETS[1:]) + " |",
              "|---|---|" + "---|" * len(BUDGETS[1:])]
    for m, d in report["models"].items():
        dmg = d["damage"]
        lines.append(f"| {short[m]} | {dmg['easy']} | " + " | ".join(
            str(dmg[b]["broken"] if b in dmg else dmg[str(b)]["broken"]) for b in BUDGETS[1:]) + " |")

    lines += ["", "### Tied votes at N=16", "",
              "Majority vote breaks ties by sample order, so these questions still vary across "
              "orderings at B=16.", "", "| model | hard tied | all tied |", "|---|---|---|"]
    for m, d in report["models"].items():
        lines.append(f"| {short[m]} | {d['ties_hard']['tied_at_16']}/{d['ties_hard']['n']} | "
                     f"{d['ties_all']['tied_at_16']}/{d['ties_all']['n']} |")

    lines += ["", "### Coverage as N grows, hard subset", "",
              "Coverage@N is the expected number of hard questions with at least one correct sample "
              "in N draws from the 16 recorded (exact over orderings). It rises with N even though "
              "the 16-sample pool fixes its ceiling; vote accuracy need not follow it.", "",
              "| model | " + " | ".join(f"B={b} cov / vote" for b in BUDGETS) + " |",
              "|---|" + "---|" * len(BUDGETS)]
    for m, d in report["models"].items():
        lines.append(f"| {short[m]} | " + " | ".join(
            f"{r['coverage_expected']:.1f} / {r['vote_correct_seed1']}" for r in d["coverage_hard"]) + " |")

    lines += ["", "### Estimated input tokens per question, hard subset", "",
              f"Characters / {CHARS_PER_TOKEN:.0f}, from recorded prompts and responses. Only budgets "
              "whose full conversation text was stored.", "",
              "| model | " + " | ".join(f"B={b} P / S" for b in d["input_tokens_hard"]) + " |",
              "|---|" + "---|" * len(d["input_tokens_hard"])]
    for m, d in report["models"].items():
        lines.append(f"| {short[m]} | " + " | ".join(
            f"{v['parallel']:.0f} / {v['sequential']:.0f}" for v in d["input_tokens_hard"].values()) + " |")

    lines += ["", "### Known label errors", ""]
    for gid, v in report["label_errors"].items():
        lines.append(f"- GSM8K test {gid}: dataset label {v['dataset_label']:g}, correct "
                     f"{v['correct']:g}. Graded against the dataset label in every table.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
