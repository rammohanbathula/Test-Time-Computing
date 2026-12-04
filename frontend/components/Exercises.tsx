"use client";

import { useState } from "react";
import type { ResultsSummary, SummaryRow } from "@/lib/types";

/**
 * Six exercises, answered from the same records everything else reads.
 *
 * Each one names where to look rather than restating the answer, because the
 * skill being taught is reading a compute/accuracy tradeoff, not remembering
 * that gpt-oss scored 64.7%. The last exercise has no answer key on purpose.
 */

const EXERCISES = [
  {
    q: "Does increasing the budget always improve accuracy?",
    where: "figures/accuracy_vs_budget.png, or the table in act 9",
    answer: (s: ResultsSummary) => {
      const drops: string[] = [];
      for (const model of s.models) {
        for (const strategy of ["parallel", "sequential"]) {
          const rows = s.matched_budget
            .filter((r) => r.model === model && r.strategy === strategy && r.subset === "hard")
            .sort((a, b) => a.budget - b.budget);
          for (let i = 1; i < rows.length; i++) {
            if (rows[i].accuracy < rows[i - 1].accuracy - 1e-9) {
              drops.push(
                `${model.split("/").pop()} ${strategy} falls from ${(rows[i - 1].accuracy * 100).toFixed(1)}% at B=${rows[i - 1].budget} to ${(rows[i].accuracy * 100).toFixed(1)}% at B=${rows[i].budget}`
              );
            }
          }
        }
      }
      return drops.length
        ? `No. ${drops.join("; ")}. More compute is not monotonically better, and with intervals this wide some of these dips are noise rather than real regressions, which is itself the point.`
        : "On this data every curve is non-decreasing, but the intervals are wide enough that flat stretches should not be read as real gains.";
    },
  },
  {
    q: "At B=4, which strategy performs better for each model?",
    where: "act 9, or results/matched_budget.csv",
    answer: (s: ResultsSummary) => {
      const parts = s.models.map((model) => {
        const at = (st: string) =>
          s.matched_budget.find(
            (r) => r.model === model && r.strategy === st && r.subset === "hard" && r.budget === 4
          );
        const p = at("parallel");
        const q = at("sequential");
        if (!p || !q) return `${model}: not measured`;
        const winner = q.accuracy > p.accuracy ? "sequential" : "parallel";
        return `${model.split("/").pop()}: ${winner} (parallel ${p.correct}/${p.total}, sequential ${q.correct}/${q.total})`;
      });
      return `${parts.join("; ")}. The answer appears to differ by model, but check why before believing it: on both gpt-oss models almost every hard answer was cut off at the token limit, and with a 2048-token limit the difference disappeared (act 9). A comparison is only as good as the conditions it holds fixed.`;
    },
  },
  {
    q: "Which strategy generates fewer tokens for the same number of calls?",
    where: "figures/accuracy_vs_tokens.png",
    answer: (s: ResultsSummary) => {
      const parts = s.models.map((model) => {
        const at = (st: string) =>
          s.matched_budget.find(
            (r) => r.model === model && r.strategy === st && r.subset === "hard" && r.budget === 4
          );
        const p = at("parallel");
        const q = at("sequential");
        if (!p || !q) return `${model}: not measured`;
        return `${model.split("/").pop()} at B=4: parallel ${Math.round(p.mean_tokens)} tokens, sequential ${Math.round(q.mean_tokens)}`;
      });
      return `${parts.join("; ")}. Equal calls does not mean equal cost, so a chart with calls on the x-axis and a chart with tokens on the x-axis can rank the same two strategies differently.`;
    },
  },
  {
    q: "At what budget does sequential refinement stop improving?",
    where: "act 9, the sequential rows",
    answer: (s: ResultsSummary) => {
      const parts = s.models.map((model) => {
        const rows = s.matched_budget
          .filter((r) => r.model === model && r.strategy === "sequential" && r.subset === "hard")
          .sort((a, b) => a.budget - b.budget);
        let plateau = rows[rows.length - 1]?.budget;
        for (let i = 1; i < rows.length; i++) {
          if (rows[i].accuracy <= rows[i - 1].accuracy + 1e-9) {
            plateau = rows[i - 1].budget;
            break;
          }
        }
        return `${model.split("/").pop()}: around B=${plateau}`;
      });
      return `${parts.join("; ")}. On these runs revision saturated early, so the rounds beyond K=4 bought little. That is an observation about these models, this prompt and this task, not a law of revision; compare the parallel rows at the same budgets before concluding either one keeps improving.`;
    },
  },
  {
    q: "How does the agreement threshold change the average number of calls?",
    where: "act 10, or results/adaptive.csv",
    answer: (s: ResultsSummary) => {
      const parts = s.models.map((model) => {
        const rows = s.adaptive
          .filter((r) => r.model === model && r.subset === "all")
          .sort((a, b) => Number(a.param) - Number(b.param));
        if (!rows.length) return `${model}: not measured`;
        const lo = rows[0];
        const hi = rows[rows.length - 1];
        return `${model.split("/").pop()}: threshold ${lo.param} costs ${lo.mean_calls.toFixed(2)} calls at ${(lo.accuracy * 100).toFixed(1)}%, threshold ${hi.param} costs ${hi.mean_calls.toFixed(2)} at ${(hi.accuracy * 100).toFixed(1)}%`;
      });
      return `${parts.join("; ")}. Raising the bar buys accuracy with calls, and the curve flattens: past a point you pay more and get nothing, because the questions still in dispute are ones extra samples will not settle.`;
    },
  },
  {
    q: "Why might the best strategy differ between two models?",
    where: "acts 6 and 7",
    answer: () =>
      "There is no answer key for this one. A defensible account has to connect two things this data shows: parallel is capped by whether the right answer ever appears in the pool, and sequential is capped by whether the model can tell it was wrong. A model that samples the right answer often but cannot self-check should go wide; one that self-checks well but rarely samples correctly should go deep. Then rule out the boring explanation first: on these runs the apparent gpt-oss preference for revision came from answers being cut off at the token limit, not from either capability. Whether the two capabilities are separable, or just both track capability, is not something these runs can settle.",
  },
];

export function Exercises({ summary }: { summary: ResultsSummary }) {
  const [open, setOpen] = useState<number | null>(null);
  return (
    <div className="exercises">
      {EXERCISES.map((ex, i) => (
        <div className="exercise" key={i}>
          <div className="exercise-q">
            <span className="exercise-num">{i + 1}</span>
            <span>
              {ex.q}
              <span className="exercise-where mono">look at: {ex.where}</span>
            </span>
          </div>
          <button className="tiny" onClick={() => setOpen(open === i ? null : i)}>
            {open === i ? "hide" : "check your answer"}
          </button>
          {open === i && <div className="exercise-a">{ex.answer(summary)}</div>}
        </div>
      ))}
    </div>
  );
}
