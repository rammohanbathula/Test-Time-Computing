"""The experimental contract: one row per (model, strategy, budget, problem, seed).

Everything downstream reads this and nothing else. Figures, tables, the numbers
shown in the web lesson and the numbers quoted in the write-up all derive from
these rows, so a number can never appear in prose without a record behind it.

Columns
-------
run_key       cache key of the run these rows came from, so every number is
              traceable to the exact experiment that produced it
n_questions   size of that run's evaluation set, so analysis can select the
              canonical runs instead of silently pooling a 3-question smoke test
              with a 100-question experiment
model         provider model id
strategy      one_shot | parallel | sequential | verify_select | adaptive
param         strategy parameter (adaptive agreement threshold), else blank
budget        intended budget B in model calls. For adaptive this is the cap.
problem_id    gsm8k row index, so rows join across models and runs
seed          which ordering of the sample pool was used. 0 where order is fixed
subset        easy | hard, decided by the one-shot baseline
correct       1 or 0
calls         model calls actually made (differs from budget only for adaptive)
tokens        completion tokens actually generated
depth         serial depth: calls that must happen one after another
latency_ms    measured wall clock where recorded, blank otherwise

Deliberate blanks
-----------------
`latency_ms` is empty for the original runs because they did not record per-call
timings, and inventing them from token counts would be fabrication. Serial depth
is exact and is what the latency argument actually rests on, so the analysis uses
depth and treats measured latency as corroboration where it exists.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Record:
    run_key: str
    n_questions: int
    model: str
    strategy: str
    param: str
    budget: int
    problem_id: int
    seed: int
    subset: str
    correct: int
    calls: int
    tokens: int
    depth: int
    latency_ms: float | None = None


COLUMNS = [f.name for f in fields(Record)]


def write(rows: list[Record], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return path


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        out = []
        for row in csv.DictReader(handle):
            for key in ("n_questions", "budget", "problem_id", "seed", "correct",
                        "calls", "tokens", "depth"):
                row[key] = int(row[key]) if row[key] != "" else None
            row["latency_ms"] = float(row["latency_ms"]) if row["latency_ms"] else None
            out.append(row)
        return out
