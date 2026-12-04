"""Accuracy with an interval, because an observed rate is an estimate.

A teaching artifact that prints "64.7%" invites a reader to treat it as a
property of the strategy. It is 11 correct out of 17 problems, and a different
17 problems would give a different number. So every accuracy reported here
carries its numerator, denominator and a confidence interval, and the interval is
usually wide enough to be the most instructive part of the result.

Wilson score intervals rather than normal approximation: the samples here are
small and the rates run near 0 and 1, which is exactly where the normal
approximation produces intervals extending below 0% or above 100%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Rate:
    correct: int
    total: int
    point: float
    low: float
    high: float

    def pct(self) -> str:
        return "n/a" if self.total == 0 else f"{self.point * 100:.1f}%"

    def fraction(self) -> str:
        return f"{self.correct}/{self.total}"

    def interval(self) -> str:
        if self.total == 0:
            return "n/a"
        return f"{self.low * 100:.0f}-{self.high * 100:.0f}%"

    def full(self) -> str:
        if self.total == 0:
            return "n/a"
        return f"{self.fraction()} = {self.pct()} (95% CI {self.interval()})"


def wilson(correct: int, total: int, z: float = Z95) -> Rate:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return Rate(0, 0, 0.0, 0.0, 0.0)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return Rate(correct, total, p, max(0.0, centre - margin), min(1.0, centre + margin))


def rate_from_rows(rows: list[dict]) -> Rate:
    """Accuracy over records, counting each (problem, seed) row once.

    Averaging over seeds first would understate the interval by treating repeated
    measurements of the same problem as independent evidence. Here the interval is
    computed over problems at a single seed, and the seed spread is reported
    separately by `seed_spread`.
    """
    if not rows:
        return wilson(0, 0)
    seeds = sorted({r["seed"] for r in rows})
    at_seed = [r for r in rows if r["seed"] == seeds[0]]
    return wilson(sum(r["correct"] for r in at_seed), len(at_seed))


def seed_spread(rows: list[dict]) -> tuple[float, float] | None:
    """Min and max accuracy across seeds, or None when there is only one."""
    seeds = sorted({r["seed"] for r in rows})
    if len(seeds) < 2:
        return None
    per_seed = []
    for seed in seeds:
        subset = [r for r in rows if r["seed"] == seed]
        if subset:
            per_seed.append(sum(r["correct"] for r in subset) / len(subset))
    return (min(per_seed), max(per_seed)) if per_seed else None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
