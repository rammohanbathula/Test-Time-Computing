#!/usr/bin/env python3
"""Prove that backend/ttc_core.py computes what test_time_compute.ipynb computes.

The build spec's first definition-of-done item: the backend's grading, sampling
and checkpoint logic must be a direct port of the notebook's, verified by running
the same question set through both and confirming identical accuracy numbers at
every checkpoint.

You cannot verify that by calling the API twice. The parallel arm samples at
temperature 0.7, so two runs of the same configuration produce different samples
and therefore legitimately different accuracies, a mismatch would prove nothing
and a match would prove nothing either. What is actually being tested is whether
the two implementations turn the SAME model outputs into the SAME numbers.

So this replays one real, recorded run through both implementations:

  * the notebook's cells, extracted from the .ipynb and executed unmodified, and
  * the ported functions in backend/ttc_core.py,

then compares every checkpoint. Cell 20 (the chart) is executed against a
recording stub in place of matplotlib, so what gets compared is literally the
x/y arrays the notebook hands to `ax.plot`, not a reimplementation of them.

Usage:
    python3 tools/verify_port.py                 # newest cached run
    python3 tools/verify_port.py <cache_key>     # a specific cached run
    python3 tools/verify_port.py --functions     # pure-function battery only

Exit code 0 means every compared number was identical.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

import ttc_core as core  # noqa: E402

NOTEBOOK = REPO_ROOT / "test_time_compute.ipynb"
# Same default and same override as backend/app/config.py, so this verifies the
# runs the server actually cached.
CACHE_DIR = Path(os.environ.get("TTC_CACHE_DIR", REPO_ROOT / "run_cache"))

# Notebook cells carrying the logic under test, identified by a substring that
# must appear in them. If the notebook is edited such that a marker no longer
# matches, this script fails loudly rather than silently verifying nothing.
CELL_MARKERS = {
    "grading": "def extract_answer(text: str):",
    "parallel": "def majority_vote(samples):",
    "sequential": "sequential_results = []",
    "chart": "fig, axes = plt.subplots",
}


def notebook_cells() -> dict[str, str]:
    if not NOTEBOOK.exists():
        raise SystemExit(f"Notebook not found at {NOTEBOOK}. It is the source of truth; this "
                         f"verification cannot run without it.")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]
    found: dict[str, str] = {}
    for name, marker in CELL_MARKERS.items():
        matches = [src for src in sources if marker in src]
        if len(matches) != 1:
            raise SystemExit(
                f"Expected exactly one notebook cell containing {marker!r}, found {len(matches)}. "
                "The notebook changed shape; update CELL_MARKERS and re-check the port."
            )
        found[name] = matches[0]
    return found


class _RecordingAxis:
    """Stands in for a matplotlib Axes and remembers what was plotted on it."""

    def __init__(self) -> None:
        self.series: list[dict] = []
        self.title: str | None = None

    def plot(self, x, y, **kwargs):
        self.series.append({"x": list(x), "y": list(y), "label": kwargs.get("label")})

    def set_title(self, title, *a, **k):
        self.title = title

    def __getattr__(self, _name):  # set_xlabel, grid, set_ylim, legend, ...
        return lambda *a, **k: None


class _RecordingPlt:
    """Minimal matplotlib.pyplot stand-in: enough for the notebook's chart cell."""

    def __init__(self, n_axes: int = 2) -> None:
        self.axes = [_RecordingAxis() for _ in range(n_axes)]

    def subplots(self, *a, **k):
        return object(), self.axes

    def __getattr__(self, _name):  # suptitle, tight_layout, savefig, show
        return lambda *a, **k: None


def run_notebook_side(record: dict) -> dict:
    """Execute the notebook's own cells over a recorded run's raw outputs."""
    try:
        import pandas as pd
    except ImportError:
        raise SystemExit(
            "pandas is required to execute the notebook's cells verbatim "
            "(the notebook uses it). pip install pandas"
        )

    questions = [{"question": q["question"], "answer": q["answer"]} for q in record["questions"]]
    parallel_pools = [
        [{"answer": s["answer"], "tokens": s["tokens"]} for s in pool]
        for pool in record["parallel_samples"]
    ]
    baselines = [
        {"answer": b["answer"], "tokens": b["tokens"], "gold": b["gold"], "correct": b["correct"]}
        for b in record["baselines"]
    ]
    sequential_chains = [
        [{"round": cp["round"], "answer": cp["answer"], "tokens": cp["tokens"]} for cp in chain]
        for chain in record["sequential"]
    ]

    cells = notebook_cells()
    plt_stub = _RecordingPlt()
    namespace: dict = {
        # Notebook Cell 2's imports, which the logic cells rely on.
        "re": re,
        "Counter": Counter,
        "pd": pd,
        "plt": plt_stub,
        "questions": questions,
        "parallel_pools": parallel_pools,
        "baselines": baselines,
        "sequential_chains": sequential_chains,
        "SEQUENTIAL_ROUNDS": record["config"]["sequential_rounds"],
        "MODEL": record["config"]["model"],
    }
    # Executed unmodified, in notebook order.
    for name in ("grading", "parallel", "sequential", "chart"):
        exec(compile(cells[name], f"<notebook:{name}>", "exec"), namespace)  # noqa: S102

    easy_axis, hard_axis = plt_stub.axes
    return {
        "parallel_results": namespace["parallel_results"],
        "sequential_results": namespace["sequential_results"],
        "checkpoints": namespace["PARALLEL_CHECKPOINTS"],
        "panels": {
            "easy": {"title": easy_axis.title, "series": easy_axis.series},
            "hard": {"title": hard_axis.title, "series": hard_axis.series},
        },
        "functions": {
            "extract_answer": namespace["extract_answer"],
            "gold_answer": namespace["gold_answer"],
            "is_correct": namespace["is_correct"],
            "majority_vote": namespace["majority_vote"],
        },
        "prompts": {"SYSTEM_PROMPT": namespace["SYSTEM_PROMPT"], "REVISE_PROMPT": namespace["REVISE_PROMPT"]},
    }


def run_port_side(record: dict, checkpoints: list[int]) -> dict:
    questions = [{"question": q["question"], "answer": q["answer"]} for q in record["questions"]]
    parallel_pools = [
        [{"answer": s["answer"], "tokens": s["tokens"]} for s in pool]
        for pool in record["parallel_samples"]
    ]
    baselines = [{"gold": b["gold"], "correct": b["correct"]} for b in record["baselines"]]
    chains = [
        [{"round": cp["round"], "answer": cp["answer"], "tokens": cp["tokens"]} for cp in chain]
        for chain in record["sequential"]
    ]
    parallel_results = core.parallel_checkpoint_rows(questions, parallel_pools, checkpoints)
    sequential_results = core.sequential_checkpoint_rows(questions, baselines, chains)
    chart = core.build_chart_data(
        parallel_results, sequential_results, checkpoints, record["config"]["sequential_rounds"]
    )
    return {"parallel_results": parallel_results, "sequential_results": sequential_results, "chart": chart}


class Report:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []

    def same(self, label: str, a, b) -> None:
        self.checks += 1
        if a != b:
            self.failures.append(f"{label}: notebook={a!r} port={b!r}")

    def close(self, a, b, label: str, tol: float = 1e-12) -> None:
        self.checks += 1
        if a is None or b is None:
            if a is not b:
                self.failures.append(f"{label}: notebook={a!r} port={b!r}")
            return
        if abs(float(a) - float(b)) > tol:
            self.failures.append(f"{label}: notebook={a!r} port={b!r}")


def compare_functions(nb_fns: dict, report: Report) -> None:
    """The four pure functions, over real GSM8K answer formats and real model text."""
    gold_fields = [
        "Janet sells 16 - 3 - 4 = 9 duck eggs a day.\n#### 18",
        "The total is 1,250 dollars.\n#### 1,250",
        "Half of 7 is 3.5.\n#### 3.5",
    ]
    texts = [
        "Step one.\nFinal Answer: 42",
        "Final Answer: 1,234,567",                      # thousands separators stripped
        "Final Answer: 3.5",                            # GSM8K does have fractional answers
        "Final Answer:42",                              # no space after the colon
        "Final Answer: 42\nThen I kept talking about 99", # first match wins, not the last number
        "The cost was $12 and change",                  # fallback picks the last number, 12
        "Working...\nFinal Answer: $1,250.50",
        "I get 18 apples and then 7 oranges",          # no Final Answer line -> last-number fallback
        "Final Answer: -3",
        "no numbers at all here",                       # -> None
        "The answer is 42.0\nFinal Answer:  42.00 ",
    ]
    pools = [
        [{"answer": 42.0}, {"answer": 42.0}, {"answer": 7.0}],
        [{"answer": None}, {"answer": None}],                     # -> None
        [{"answer": 42.0}, {"answer": None}, {"answer": 42.0}],   # Nones dropped, not voted
        [],                                                        # -> None
        # These pools exist to make the 2-decimal rounding rule falsifiable.
        # GSM8K answers are overwhelmingly integers, so a recorded run cannot
        # distinguish round(a, 2) from round(a), every value survives both
        # unchanged. Only fractional votes can, and the rule is load-bearing:
        # it is what keeps "42" and "42.0" from splitting a vote.
        [{"answer": 42.4}, {"answer": 42.4}, {"answer": 42.6}],   # 2dp -> 42.4; 0dp -> 42
        [{"answer": 3.5}, {"answer": 3.5}, {"answer": 4.0}],      # 2dp -> 3.5;  0dp -> 4 (3.5 rounds to 4, twice)
        [{"answer": 1.25}, {"answer": 1.75}, {"answer": 1.25}],   # 2dp -> 1.25; 0dp -> 2
        [{"answer": 5.0}, {"answer": 7.0}],                        # tie: pins most_common ordering
    ]
    for field in gold_fields:
        report.close(nb_fns["gold_answer"](field), core.gold_answer(field), f"gold_answer({field[-12:]!r})")
    for text in texts:
        report.same(f"extract_answer({text[:24]!r})", nb_fns["extract_answer"](text), core.extract_answer(text))
    for pool in pools:
        report.same(f"majority_vote({pool!r})", nb_fns["majority_vote"](pool), core.majority_vote(pool))
    # Includes both sides of the 1e-4 tolerance boundary, so a changed tolerance
    # is caught rather than passing on comfortably-separated values.
    for pred, gold in [
        (42.0, 42.0), (42.00001, 42.0), (42.1, 42.0), (None, 42.0), (-3.0, -3.0),
        (42.00005, 42.0), (42.0002, 42.0), (41.9999, 42.0), (0.0, 0.0), (0.0, 1.0),
    ]:
        report.same(f"is_correct({pred}, {gold})", nb_fns["is_correct"](pred, gold), core.is_correct(pred, gold))


def compare_prompts(nb_prompts: dict, report: Report) -> None:
    report.same("SYSTEM_PROMPT", nb_prompts["SYSTEM_PROMPT"], core.SYSTEM_PROMPT)
    report.same("REVISE_PROMPT", nb_prompts["REVISE_PROMPT"], core.REVISE_PROMPT)


def newest_cached_run() -> dict | None:
    if not CACHE_DIR.exists():
        return None
    files = sorted(CACHE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("status") == "done":
            data["_path"] = str(path)
            return data
    return None


def main() -> int:
    args = [a for a in sys.argv[1:]]
    functions_only = "--functions" in args
    args = [a for a in args if not a.startswith("--")]

    report = Report()

    if functions_only:
        # No recorded run needed: check the prompts and the four pure functions.
        cells = notebook_cells()
        namespace: dict = {"re": re, "Counter": Counter}
        exec(compile(cells["grading"], "<notebook:grading>", "exec"), namespace)  # noqa: S102
        exec(compile(cells["parallel"].split("# Majority vote")[0], "<notebook:vote>", "exec"), namespace)  # noqa: S102
        compare_prompts(namespace, report)
        compare_functions(namespace, report)
        return finish(report, "pure functions + prompts")

    if args:
        path = CACHE_DIR / f"{args[0]}.json"
        if not path.exists():
            print(f"No cached run at {path}", file=sys.stderr)
            return 2
        record = json.loads(path.read_text(encoding="utf-8"))
        record["_path"] = str(path)
    else:
        record = newest_cached_run()

    if record is None:
        print(
            "No completed run found in ./run_cache.\n"
            "The checkpoint-level comparison replays a real run through both implementations,\n"
            "so run the experiment once first (the web UI, or POST /api/ttc/run), then re-run this.\n"
            "Meanwhile, `python3 tools/verify_port.py --functions` checks the prompts and the four\n"
            "pure grading functions without needing a run.",
            file=sys.stderr,
        )
        return 2

    print(f"Replaying recorded run {record['run_id']} ({record['config']['question_count']} questions, "
          f"model {record['config']['model']})")
    print(f"  source: {record['_path']}")

    nb = run_notebook_side(record)
    port = run_port_side(record, nb["checkpoints"])

    compare_prompts(nb["prompts"], report)
    compare_functions(nb["functions"], report)

    #, per-question checkpoint rows ---------------------------------------
    checkpoints = nb["checkpoints"]
    rounds = record["config"]["sequential_rounds"]
    for i, (nb_row, port_row) in enumerate(zip(nb["parallel_results"], port["parallel_results"])):
        for n in checkpoints:
            report.same(f"q{i} parallel_n{n}_correct", nb_row[f"parallel_n{n}_correct"], port_row[f"parallel_n{n}_correct"])
            report.same(f"q{i} parallel_n{n}_tokens", nb_row[f"parallel_n{n}_tokens"], port_row[f"parallel_n{n}_tokens"])
    for i, (nb_row, port_row) in enumerate(zip(nb["sequential_results"], port["sequential_results"])):
        report.same(f"q{i} easy", nb_row["easy"], port_row["easy"])
        for k in range(1, rounds + 1):
            report.same(f"q{i} sequential_k{k}_correct", nb_row[f"sequential_k{k}_correct"], port_row[f"sequential_k{k}_correct"])
            report.same(f"q{i} sequential_k{k}_tokens", nb_row[f"sequential_k{k}_tokens"], port_row[f"sequential_k{k}_tokens"])

    #, the plotted curves -------------------------------------------------
    # nb["panels"][subset]["series"] is what the notebook handed to ax.plot, in
    # order: parallel first, then sequential (the order of the two plot calls).
    for subset in ("easy", "hard"):
        panel = nb["panels"][subset]
        port_panel = port["chart"][subset]
        if not panel["series"]:
            report.failures.append(f"{subset}: notebook plotted no series")
            continue
        for series, arm in zip(panel["series"], ("parallel", "sequential")):
            for j, (x_nb, y_nb) in enumerate(zip(series["x"], series["y"])):
                report.close(x_nb, port_panel[arm]["x"][j], f"{subset}.{arm}.x[{j}] (mean tokens)")
                report.close(y_nb, port_panel[arm]["y"][j], f"{subset}.{arm}.y[{j}] (mean accuracy)")
        # The notebook writes the subset size into the panel title, e.g. "(n=6)".
        report.same(f"{subset} subset size", f"(n={port_panel['n']})" in (panel["title"] or ""), True)

    return finish(report, f"run {record['run_id']}")


def finish(report: Report, what: str) -> int:
    print()
    if report.failures:
        print(f"MISMATCH: {len(report.failures)} of {report.checks} checks differ ({what}):")
        for failure in report.failures[:40]:
            print(f"  ✗ {failure}")
        if len(report.failures) > 40:
            print(f"  … and {len(report.failures) - 40} more")
        print("\nThe port disagrees with the notebook. Per the build spec that is a bug in the port.")
        return 1
    print(f"OK: {report.checks} checks, every value identical ({what}).")
    print("backend/ttc_core.py reproduces the notebook exactly on this data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
