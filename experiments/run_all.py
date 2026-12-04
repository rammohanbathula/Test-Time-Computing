#!/usr/bin/env python3
"""One command from raw runs to figures.

    python3 experiments/run_all.py --config experiments/config.yaml

Runs the analysis pipeline over whatever completed runs exist in run_cache/ plus
the bundled fixtures, and regenerates every derived artefact:

    run_cache/*.json  ->  results/records.csv        (one row per observation)
                      ->  results/matched_budget.csv (accuracy with intervals)
                      ->  results/adaptive.csv
                      ->  results/summary.json
                      ->  results/diagnostics.json, .md (truncation, paired tests)
                      ->  figures/*.png

This step makes no API calls. Generating new model output is a separate,
explicitly billed step: see the README for the two commands that do it, and note
that the bundled runs mean a reviewer never has to run them to reproduce the
figures.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def load_config(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def step(label: str, args: list[str]) -> bool:
    print(f"\n=== {label} ===", flush=True)
    result = subprocess.run([PYTHON, *args], cwd=REPO_ROOT)
    if result.returncode != 0:
        print(f"FAILED: {label}", file=sys.stderr)
        return False
    return True


def main() -> int:
    config_path = next(
        (Path(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--config=")),
        REPO_ROOT / "experiments" / "config.yaml",
    )
    if "--config" in sys.argv:
        config_path = Path(sys.argv[sys.argv.index("--config") + 1])
    # Accept a relative path from anywhere, so the documented command works
    # whether or not the reader is standing in the repo root.
    if not config_path.is_absolute():
        config_path = (REPO_ROOT / config_path).resolve()
    if not config_path.exists():
        print(f"No config at {config_path}", file=sys.stderr)
        return 2
    config = load_config(config_path)

    n_questions = config["evaluation"]["n_questions"]
    seeds = config["analysis"]["order_seeds"]
    print(f"config      : {config_path.name}")
    print(f"evaluation  : {n_questions} questions from {config['evaluation']['dataset']}, "
          f"seed {config['evaluation']['seed']}")
    print(f"models      : {', '.join(config['models'])}")
    print(f"budgets     : {config['budgets']}")
    print(f"order seeds : {seeds}")

    ok = step("export records", ["experiments/export_records.py", f"--seeds={seeds}"])
    ok = ok and step("aggregate", ["experiments/analyse.py", f"--questions={n_questions}"])
    ok = ok and step("diagnostics", ["experiments/diagnostics.py", f"--seeds={seeds}"])
    # Further tasks (tools/run_task.py), each in its own results/<task>/ folder.
    for task_dir in sorted(p for p in (REPO_ROOT / "results").iterdir()
                           if p.is_dir() and (p / "records.csv").exists()):
        rel = task_dir.relative_to(REPO_ROOT)
        ok = ok and step(f"aggregate ({task_dir.name})",
                         ["experiments/analyse.py", f"--questions={n_questions}", f"--dir={rel}"])
        ok = ok and step(f"diagnostics ({task_dir.name})",
                         ["experiments/diagnostics.py", f"--seeds={seeds}", f"--task={task_dir.name}"])
    ok = ok and step("figures", ["experiments/make_figures.py"])
    if not ok:
        return 1

    print("\n=== done ===")
    for name in ("results/records.csv", "results/matched_budget.csv",
                 "results/adaptive.csv", "results/summary.json", "results/diagnostics.json"):
        path = REPO_ROOT / name
        if path.exists():
            print(f"  {name:32} {path.stat().st_size // 1024:>6} KB")
    for path in sorted((REPO_ROOT / "figures").glob("*.png")):
        print(f"  figures/{path.name:24} {path.stat().st_size // 1024:>6} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
