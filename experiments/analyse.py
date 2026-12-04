#!/usr/bin/env python3
"""Aggregate results/records.csv into the tables every other artefact reads.

Produces:
    results/matched_budget.csv   accuracy per (model, strategy, budget, subset)
    results/adaptive.csv         accuracy and realised cost per threshold
    results/summary.json         the same, shaped for the web lesson

Every figure and every quoted number comes from these files. The rule the project
runs on is that no accuracy is ever typed by hand: if it appears in prose, it
appears here first, with its numerator, denominator and interval.

    python3 experiments/analyse.py [--questions=100]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from metrics import mean, rate_from_rows, seed_spread, wilson  # noqa: E402
from records import read  # noqa: E402


def aggregate(rows: list[dict]) -> list[dict]:
    """Accuracy per (model, strategy, param, budget, subset), with intervals."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        for subset in ("all", row["subset"]):
            groups[(row["model"], row["strategy"], row["param"], row["budget"], subset)].append(row)

    out = []
    for (model, strategy, param, budget, subset), items in sorted(groups.items()):
        rate = rate_from_rows(items)
        spread = seed_spread(items)
        seeds = sorted({r["seed"] for r in items})
        out.append({
            "model": model,
            "strategy": strategy,
            "param": param,
            "budget": budget,
            "subset": subset,
            "correct": rate.correct,
            "total": rate.total,
            "accuracy": round(rate.point, 6),
            "ci_low": round(rate.low, 6),
            "ci_high": round(rate.high, 6),
            "seed_min": round(spread[0], 6) if spread else "",
            "seed_max": round(spread[1], 6) if spread else "",
            "n_seeds": len(seeds),
            # Averaged across every row, so adaptive reports its realised cost
            # rather than the cap it was allowed.
            "mean_calls": round(mean([r["calls"] for r in items]) or 0, 4),
            "mean_tokens": round(mean([float(r["tokens"]) for r in items]) or 0, 2),
            "mean_depth": round(mean([float(r["depth"]) for r in items]) or 0, 4),
        })
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    n_questions = next(
        (int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--questions=")), 100
    )
    # --dir=results/<task> analyses another task's records in place; the default
    # is the original GSM8K results folder.
    results = REPO_ROOT / next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--dir=")), "results")
    records = read(results / "records.csv")
    records = [r for r in records if r["n_questions"] == n_questions]
    if not records:
        print(f"No records with n_questions={n_questions}.", file=sys.stderr)
        return 1

    models = sorted({r["model"] for r in records})
    print(f"evaluation set: {n_questions} questions · models: {', '.join(models)}")

    matched = [r for r in aggregate([r for r in records if r["strategy"] != "adaptive"])]
    adaptive = [r for r in aggregate([r for r in records if r["strategy"] == "adaptive"])]
    write_csv(matched, results / "matched_budget.csv")
    if adaptive:
        write_csv(adaptive, results / "adaptive.csv")

    print("\nmatched budget, hard subset:")
    print(f"  {'model':26} {'strategy':14} {'B':>3}  {'accuracy':>22}  {'tokens':>7}  depth")
    for row in matched:
        if row["subset"] != "hard" or row["strategy"] not in ("parallel", "sequential"):
            continue
        acc = f"{row['correct']}/{row['total']} = {row['accuracy']*100:.1f}% [{row['ci_low']*100:.0f}-{row['ci_high']*100:.0f}]"
        print(f"  {row['model']:26} {row['strategy']:14} {row['budget']:>3}  {acc:>22}  "
              f"{row['mean_tokens']:>7.0f}  {row['mean_depth']:.0f}")

    print("\nadaptive, all questions:")
    print(f"  {'model':26} {'thr':>5}  {'accuracy':>22}  {'mean calls':>10}")
    for row in adaptive:
        if row["subset"] != "all":
            continue
        acc = f"{row['correct']}/{row['total']} = {row['accuracy']*100:.1f}% [{row['ci_low']*100:.0f}-{row['ci_high']*100:.0f}]"
        print(f"  {row['model']:26} {row['param']:>5}  {acc:>22}  {row['mean_calls']:>10.2f}")

    summary = {
        "n_questions": n_questions,
        "models": models,
        "matched_budget": matched,
        "adaptive": adaptive,
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    markdown_tables(matched, adaptive, results / "tables.md")
    print(f"\nwrote results/matched_budget.csv, results/adaptive.csv, results/summary.json")
    return 0




def markdown_tables(matched: list[dict], adaptive: list[dict], path: Path) -> None:
    """Emit the tables the README quotes, so prose cannot drift from the data."""
    models = sorted({r["model"] for r in matched})
    budgets = sorted({r["budget"] for r in matched if r["strategy"] in ("parallel", "sequential")})
    lines: list[str] = ["<!-- generated by experiments/analyse.py; do not edit by hand -->", ""]

    lines.append("### Matched budget, hard subset")
    lines.append("")
    lines.append("| strategy | " + " | ".join(f"B={b}" for b in budgets) + " |")
    lines.append("|---" * (len(budgets) + 1) + "|")
    for model in models:
        for strategy in ("parallel", "sequential"):
            cells = []
            for b in budgets:
                row = next((r for r in matched if r["model"] == model and r["strategy"] == strategy
                            and r["subset"] == "hard" and r["budget"] == b), None)
                cells.append(
                    f"{row['correct']}/{row['total']} = {row['accuracy']*100:.1f}%"
                    if row else "n/a"
                )
            lines.append(f"| {model.split('/')[-1]} {strategy} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("95% Wilson intervals, hard subset:")
    lines.append("")
    lines.append("| strategy | " + " | ".join(f"B={b}" for b in budgets) + " |")
    lines.append("|---" * (len(budgets) + 1) + "|")
    for model in models:
        for strategy in ("parallel", "sequential"):
            cells = []
            for b in budgets:
                row = next((r for r in matched if r["model"] == model and r["strategy"] == strategy
                            and r["subset"] == "hard" and r["budget"] == b), None)
                cells.append(f"{row['ci_low']*100:.0f}-{row['ci_high']*100:.0f}%" if row else "n/a")
            lines.append(f"| {model.split('/')[-1]} {strategy} | " + " | ".join(cells) + " |")

    lines += ["", "### Adaptive stopping, all questions", "",
              "| model | threshold | accuracy | 95% CI | mean calls |", "|---|---|---|---|---|"]
    for row in adaptive:
        if row["subset"] != "all":
            continue
        lines.append(
            f"| {row['model'].split('/')[-1]} | {row['param']} | "
            f"{row['correct']}/{row['total']} = {row['accuracy']*100:.1f}% | "
            f"{row['ci_low']*100:.0f}-{row['ci_high']*100:.0f}% | {row['mean_calls']:.2f} |"
        )

    lines += ["", "### Sample ordering sensitivity, parallel, hard subset", "",
              "| model | budget | seed 1 | across seeds |", "|---|---|---|---|"]
    for row in matched:
        if row["strategy"] != "parallel" or row["subset"] != "hard" or row["seed_min"] == "":
            continue
        lines.append(
            f"| {row['model'].split('/')[-1]} | {row['budget']} | {row['accuracy']*100:.1f}% | "
            f"{float(row['seed_min'])*100:.1f}% to {float(row['seed_max'])*100:.1f}% |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.name}")


if __name__ == "__main__":
    raise SystemExit(main())
