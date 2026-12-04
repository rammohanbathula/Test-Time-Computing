"use client";

import { useState } from "react";
import type { SummaryRow } from "@/lib/types";

/**
 * "You have B calls. Which strategy do you pick?"
 *
 * The point is not to be quizzed. It is that the correct answer depends on which
 * model you are holding, so a reader who picks one strategy and sees it win for
 * gpt-oss and lose for gemma has learned the actual lesson, which no amount of
 * being told would deliver as well.
 *
 * Numbers come from results/summary.json, the same file the figures are built
 * from, so nothing here is a second implementation of the aggregation.
 */

const OPTIONS = [
  { id: "parallel", label: "Parallel sampling", sub: "draw B answers, take the most common" },
  { id: "sequential", label: "Sequential refinement", sub: "one answer, revised B times" },
  { id: "verify_select", label: "Verify and select", sub: "draw the pool, then judge it" },
  { id: "adaptive", label: "Adaptive sampling", sub: "keep drawing until they agree, then stop" },
] as const;

function fmt(row?: SummaryRow) {
  if (!row) return null;
  return {
    pct: `${(row.accuracy * 100).toFixed(1)}%`,
    frac: `${row.correct}/${row.total}`,
    ci: `${(row.ci_low * 100).toFixed(0)}-${(row.ci_high * 100).toFixed(0)}%`,
    calls: row.mean_calls,
    tokens: row.mean_tokens,
  };
}

export function BudgetChoice({
  rows,
  budget = 8,
}: {
  rows: SummaryRow[];
  budget?: number;
}) {
  const [choice, setChoice] = useState<string | null>(null);
  const models = Array.from(new Set(rows.map((r) => r.model))).sort();

  // For each model, what each strategy actually scored on the hard subset at
  // this budget. Adaptive is matched on realised calls rather than budget,
  // because its whole point is that it does not spend a fixed amount.
  const lookup = (model: string, strategy: string): SummaryRow | undefined => {
    if (strategy === "adaptive") {
      const candidates = rows
        .filter((r) => r.model === model && r.strategy === "adaptive" && r.subset === "hard")
        .filter((r) => r.mean_calls <= budget);
      return candidates.sort((a, b) => b.accuracy - a.accuracy)[0];
    }
    if (strategy === "verify_select") {
      return rows.find((r) => r.model === model && r.strategy === "verify_select" && r.subset === "hard");
    }
    return rows.find(
      (r) => r.model === model && r.strategy === strategy && r.subset === "hard" && r.budget === budget
    );
  };

  const best = (model: string) => {
    const scored = OPTIONS.map((o) => ({ id: o.id, row: lookup(model, o.id) })).filter((s) => s.row);
    return scored.sort((a, b) => (b.row!.accuracy ?? 0) - (a.row!.accuracy ?? 0))[0];
  };

  const winners = models.map((m) => ({ model: m, winner: best(m) }));
  const split = new Set(winners.map((w) => w.winner?.id)).size > 1;

  return (
    <div>
      <div className="predict">
        {OPTIONS.map((option) => (
          <button
            key={option.id}
            className="predict-option"
            data-chosen={choice === option.id}
            onClick={() => setChoice(option.id)}
          >
            <span className="predict-label">{option.label}</span>
            <span className="predict-sub">{option.sub}</span>
          </button>
        ))}
      </div>

      {choice && (
        <>
          <div className="compare" style={{ marginTop: 14 }}>
            <table className="compare-table">
              <thead>
                <tr>
                  <th>at B = {budget}, hard subset</th>
                  {models.map((m) => (
                    <th key={m} className="mono">
                      {m.split("/").pop()}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {OPTIONS.map((option) => (
                  <tr key={option.id} className={option.id === choice ? "compare-key-row" : undefined}>
                    <td>
                      {option.label}
                      {option.id === choice && (
                        <span className="dim" style={{ display: "block", fontSize: 12 }}>
                          your pick
                        </span>
                      )}
                    </td>
                    {models.map((m) => {
                      const f = fmt(lookup(m, option.id));
                      return (
                        <td key={m} className="num">
                          {f ? (
                            <>
                              {f.pct}
                              <span className="dim" style={{ display: "block", fontSize: 11 }}>
                                {f.frac} · CI {f.ci} · {f.calls.toFixed(1)} calls
                              </span>
                            </>
                          ) : (
                            "not measured"
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="compare-verdict">
              {split ? (
                <>
                  <strong>
                    There is no single right answer here, and that is the finding.
                  </strong>{" "}
                  {winners.map((w, i) => (
                    <span key={w.model}>
                      {i > 0 && "; "}
                      for {w.model.split("/").pop()} the best of these was{" "}
                      <strong>{OPTIONS.find((o) => o.id === w.winner?.id)?.label.toLowerCase()}</strong>
                    </span>
                  ))}
                  . Same budget, same questions, same prompts, different answer to
                  &ldquo;what should I do with it&rdquo;. Any advice of the form &ldquo;use strategy
                  X&rdquo; that does not mention the model is incomplete.
                </>
              ) : (
                <>
                  On this evaluation set the same strategy came out ahead for every model tested.
                  Note the subset sizes before reading that as a rule: with this few hard
                  questions, a difference of one or two questions is within noise, and only a
                  paired comparison on the same questions can say otherwise.
                </>
              )}
            </div>
          </div>
          <p className="dim" style={{ fontSize: 13, marginTop: 10 }}>
            Every figure in this row comes from{" "}
            <span className="mono">results/summary.json</span>, produced by{" "}
            <span className="mono">experiments/run_all.py</span>. Nothing on this page is a number
            somebody typed in.
          </p>
        </>
      )}
    </div>
  );
}
