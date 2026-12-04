"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid, ErrorBar, Label, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { num } from "./Primitives";
import type { SummaryRow } from "@/lib/types";

/**
 * The allocation question, drawn at matched budgets.
 *
 * Reads results/summary.json, which experiments/analyse.py produces from
 * results/records.csv. That matters: an earlier version of this component
 * computed its own accuracies from the run payload, which meant the page and the
 * figures were two implementations of the same aggregation and could disagree.
 * There is now one aggregation, and everything renders it.
 *
 * Intervals are drawn, not optional. On these subset sizes they are wide enough
 * that a bare percentage invites exactly the conclusion the data does not
 * support.
 */

const COLORS: Record<string, string> = { parallel: "--parallel", sequential: "--sequential" };

export function BudgetMatrix({
  rows,
  model,
  theme,
}: {
  rows: SummaryRow[];
  model: string;
  theme: string;
}) {
  const [colors, setColors] = useState({
    parallel: "#3b5bdb", sequential: "#a56a12", ink3: "#6f7683", rule: "#dcd8d1",
  });
  useEffect(() => {
    const style = getComputedStyle(document.documentElement);
    const read = (n: string, f: string) => style.getPropertyValue(n).trim() || f;
    setColors({
      parallel: read("--parallel", "#3b5bdb"),
      sequential: read("--sequential", "#a56a12"),
      ink3: read("--ink-3", "#6f7683"),
      rule: read("--rule", "#dcd8d1"),
    });
  }, [theme]);

  const at = (strategy: string, budget: number) =>
    rows.find(
      (r) => r.model === model && r.strategy === strategy && r.subset === "hard" && r.budget === budget
    );

  const budgets = Array.from(
    new Set(rows.filter((r) => r.strategy === "parallel").map((r) => r.budget))
  ).sort((a, b) => a - b);

  const data = budgets.map((b) => {
    const p = at("parallel", b);
    const q = at("sequential", b);
    return {
      budget: b,
      parallel: p ? p.accuracy * 100 : null,
      parallelErr: p ? [(p.accuracy - p.ci_low) * 100, (p.ci_high - p.accuracy) * 100] : undefined,
      sequential: q ? q.accuracy * 100 : null,
      sequentialErr: q ? [(q.accuracy - q.ci_low) * 100, (q.ci_high - q.accuracy) * 100] : undefined,
    };
  });

  const spread = (r?: SummaryRow) => {
    if (!r || r.seed_min === "" || r.seed_min === null) return null;
    const lo = Number(r.seed_min) * 100;
    const hi = Number(r.seed_max) * 100;
    return Math.abs(hi - lo) < 0.05 ? null : `${lo.toFixed(1)}-${hi.toFixed(1)}%`;
  };

  return (
    <div>
      <div className="compare" style={{ marginBottom: 14 }}>
        <table className="compare-table">
          <thead>
            <tr>
              <th>budget (model calls)</th>
              {budgets.map((b) => (
                <th key={b} className="num">
                  B = {b}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(["parallel", "sequential"] as const).map((s) => (
              <tr key={s}>
                <td>
                  <span style={{ color: `var(${COLORS[s]})`, fontWeight: 600 }}>{s}</span>
                  <span className="dim" style={{ display: "block", fontSize: 12 }}>
                    hard subset, 95% interval
                  </span>
                </td>
                {budgets.map((b) => {
                  const r = at(s, b);
                  return (
                    <td key={b} className="num">
                      {r ? (
                        <>
                          {r.correct}/{r.total}
                          <span className="dim" style={{ display: "block", fontSize: 11 }}>
                            {(r.accuracy * 100).toFixed(1)}% · CI {(r.ci_low * 100).toFixed(0)}-
                            {(r.ci_high * 100).toFixed(0)}%
                          </span>
                        </>
                      ) : (
                        "not run"
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
            <tr>
              <td>
                across sample orderings
                <span className="dim" style={{ display: "block", fontSize: 12 }}>
                  parallel, five permutations of the same pool
                </span>
              </td>
              {budgets.map((b) => (
                <td key={b} className="num" style={{ fontSize: 12 }}>
                  {spread(at("parallel", b)) ?? "no spread"}
                </td>
              ))}
            </tr>
            <tr>
              <td>
                serial depth
                <span className="dim" style={{ display: "block", fontSize: 12 }}>
                  calls that must run one after another
                </span>
              </td>
              {budgets.map((b) => (
                <td key={b} className="num">
                  <span style={{ color: "var(--parallel)" }}>1</span>
                  {" / "}
                  <span style={{ color: "var(--sequential)" }}>{b}</span>
                </td>
              ))}
            </tr>
            <tr>
              <td>
                tokens generated
                <span className="dim" style={{ display: "block", fontSize: 12 }}>
                  mean per question
                </span>
              </td>
              {budgets.map((b) => {
                const p = at("parallel", b);
                const q = at("sequential", b);
                return (
                  <td key={b} className="num" style={{ fontSize: 12 }}>
                    {p ? num(p.mean_tokens) : "n/a"} / {q ? num(q.mean_tokens) : "n/a"}
                  </td>
                );
              })}
            </tr>
          </tbody>
        </table>
      </div>

      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 26, left: 2 }}>
          <CartesianGrid stroke={colors.rule} strokeDasharray="2 3" />
          <XAxis
            dataKey="budget"
            type="number"
            scale="log"
            domain={[1, 16]}
            ticks={budgets}
            stroke={colors.ink3}
            tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
          >
            <Label
              value="budget: model calls per question"
              position="insideBottom"
              offset={-16}
              style={{ fontSize: 10, fill: colors.ink3, fontFamily: "var(--mono)" }}
            />
          </XAxis>
          <YAxis
            domain={[0, 100]}
            stroke={colors.ink3}
            tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
            tickFormatter={(v: number) => `${v}%`}
          />
          <Tooltip
            contentStyle={{ background: "var(--surface)", border: "1px solid var(--rule-strong)", fontSize: 12 }}
            formatter={(v: any) => (v === null ? "not run" : `${Number(v).toFixed(1)}%`)}
            labelFormatter={(l) => `budget B = ${l}`}
          />
          <Legend wrapperStyle={{ fontSize: 11, fontFamily: "var(--mono)" }} />
          <Line type="linear" dataKey="parallel" stroke={colors.parallel} strokeWidth={2} dot={{ r: 3 }} connectNulls>
            <ErrorBar dataKey="parallelErr" width={4} strokeWidth={1} stroke={colors.parallel} />
          </Line>
          <Line type="linear" dataKey="sequential" stroke={colors.sequential} strokeWidth={2} dot={{ r: 3 }} connectNulls>
            <ErrorBar dataKey="sequentialErr" width={4} strokeWidth={1} stroke={colors.sequential} />
          </Line>
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
