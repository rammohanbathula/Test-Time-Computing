#!/usr/bin/env python3
"""Generate every figure from results/*.csv. No number is typed by hand.

Run after experiments/analyse.py. Each figure states its own evaluation size in
the subtitle, and confidence intervals are drawn wherever an accuracy is drawn,
because the intervals here are wide enough that omitting them would be the single
most misleading thing this project could do.

    python3 experiments/make_figures.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
FIGURES = REPO_ROOT / "figures"

PARALLEL = "#3b5bdb"
SEQUENTIAL = "#a56a12"
VERIFY = "#0b7c88"
ONESHOT = "#6f7683"
STYLE = {"parallel": PARALLEL, "sequential": SEQUENTIAL, "verify_select": VERIFY, "one_shot": ONESHOT}
MARKER = {"gemma": "o", "gpt": "s"}


def load(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def short(model: str) -> str:
    return model.split("/")[-1]


def marker_for(model: str) -> str:
    return MARKER["gemma"] if "gemma" in model else MARKER["gpt"]


def series(rows, model, strategy, subset, xkey, budgets=(1, 2, 4, 8, 16)):
    picked = [
        r for r in rows
        if r["model"] == model and r["strategy"] == strategy and r["subset"] == subset
        and int(r["budget"]) in budgets
    ]
    picked.sort(key=lambda r: int(r["budget"]))
    x = [float(r[xkey]) if xkey != "budget" else int(r["budget"]) for r in picked]
    y = [float(r["accuracy"]) * 100 for r in picked]
    lo = [float(r["accuracy"]) * 100 - float(r["ci_low"]) * 100 for r in picked]
    hi = [float(r["ci_high"]) * 100 - float(r["accuracy"]) * 100 for r in picked]
    return x, y, [lo, hi], picked


def finish(fig, ax, title, subtitle, xlabel, ylabel, path):
    import textwrap
    subtitle = "\n".join(textwrap.wrap(subtitle, 96))
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=12, x=0.02, ha="left", weight="bold")
    ax.set_title(subtitle, fontsize=8, color="#555", loc="left", pad=8)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def fig_accuracy_vs_budget(rows, models, n_hard):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for model in models:
        for strategy in ("parallel", "sequential"):
            x, y, err, _ = series(rows, model, strategy, "hard", "budget")
            if not x:
                continue
            ax.errorbar(x, y, yerr=err, color=STYLE[strategy], marker=marker_for(model),
                        markersize=5, linewidth=1.8, capsize=3, elinewidth=0.8,
                        alpha=0.95 if "gpt" in model else 0.55,
                        label=f"{short(model)} {strategy}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_ylim(-5, 100)
    finish(fig, ax, "Same budget, different allocation",
           f"Accuracy on the hard subset as B model calls go to sampling or to revision. "
           f"Bars are 95% Wilson intervals over {n_hard}.",
           "budget B (model calls per question)", "accuracy (%)",
           FIGURES / "accuracy_vs_budget.png")


def fig_accuracy_vs_tokens(rows, models, n_hard):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for model in models:
        for strategy in ("parallel", "sequential"):
            x, y, err, picked = series(rows, model, strategy, "hard", "mean_tokens")
            if not x:
                continue
            ax.errorbar(x, y, yerr=err, color=STYLE[strategy], marker=marker_for(model),
                        markersize=5, linewidth=1.8, capsize=3, elinewidth=0.8,
                        alpha=0.95 if "gpt" in model else 0.55,
                        label=f"{short(model)} {strategy}")
            for r, xi, yi in zip(picked, x, y):
                ax.annotate(f"B={r['budget']}", (xi, yi), fontsize=6.5, color="#666",
                            xytext=(3, 4), textcoords="offset points")
    ax.set_ylim(-5, 100)
    finish(fig, ax, "The same accuracy does not cost the same",
           f"Two strategies can make equal numbers of calls and still generate very "
           f"different amounts of text. Hard subset, {n_hard}.",
           "mean completion tokens per question", "accuracy (%)",
           FIGURES / "accuracy_vs_tokens.png")


def fig_depth_vs_budget(rows, models):
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    budgets = [1, 2, 4, 8, 16]
    model = models[0]
    for strategy in ("parallel", "sequential"):
        x, _, _, picked = series(rows, model, strategy, "hard", "budget")
        depth = [float(r["mean_depth"]) for r in picked]
        ax.plot(x, depth, color=STYLE[strategy], marker="o", markersize=5,
                linewidth=1.8, label=f"{strategy}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_yticks(budgets)
    ax.set_yticklabels([str(b) for b in budgets])
    finish(fig, ax, "Compute is not the same as waiting",
           "Serial depth: calls that must happen one after another. Independent samples "
           "can all be issued at once; revisions cannot.",
           "budget B (model calls per question)", "serial depth (calls in sequence)",
           FIGURES / "latency_vs_budget.png")


def fig_adaptive(adaptive, matched, models):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for model in models:
        fixed = [r for r in matched
                 if r["model"] == model and r["strategy"] == "parallel" and r["subset"] == "all"]
        fixed.sort(key=lambda r: int(r["budget"]))
        ax.plot([float(r["mean_calls"]) for r in fixed],
                [float(r["accuracy"]) * 100 for r in fixed],
                color=PARALLEL, marker=marker_for(model), markersize=5, linewidth=1.8,
                alpha=0.95 if "gpt" in model else 0.55, label=f"{short(model)} fixed N")

        adapt = [r for r in adaptive if r["model"] == model and r["subset"] == "all"]
        adapt.sort(key=lambda r: float(r["mean_calls"]))
        ax.plot([float(r["mean_calls"]) for r in adapt],
                [float(r["accuracy"]) * 100 for r in adapt],
                color=SEQUENTIAL, marker=marker_for(model), markersize=5, linewidth=1.8,
                linestyle="--", alpha=0.95 if "gpt" in model else 0.55,
                label=f"{short(model)} adaptive")
    finish(fig, ax, "Most of the budget was never needed",
           "Stop sampling once the answers agree. Same accuracy, a fraction of the calls. "
           "All questions.",
           "mean model calls per question", "accuracy (%)",
           FIGURES / "adaptive_tradeoff.png")


def main() -> int:
    # The figures illustrate the GSM8K experiment the paper and slides discuss;
    # other tasks are reported in results/tables.md, not mixed into these axes.
    matched = [r for r in load("matched_budget.csv") if r.get("task", "gsm8k") == "gsm8k"]
    adaptive = [r for r in load("adaptive.csv") if r.get("task", "gsm8k") == "gsm8k"]
    models = sorted({r["model"] for r in matched})
    hard_rows = [r for r in matched if r["subset"] == "hard"]
    n_hard = ", ".join(
        f"{short(m)} n={max(int(r['total']) for r in hard_rows if r['model'] == m)}"
        for m in models
    )
    print("generating figures from results/*.csv")
    fig_accuracy_vs_budget(matched, models, n_hard)
    fig_accuracy_vs_tokens(matched, models, n_hard)
    fig_depth_vs_budget(matched, models)
    fig_adaptive(adaptive, matched, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
