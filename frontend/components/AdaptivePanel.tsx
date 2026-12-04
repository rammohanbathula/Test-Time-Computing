"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid, Label, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import type { AdaptiveReport } from "@/lib/types";

/**
 * Spending the budget where it is needed.
 *
 * Both series are plotted in the same units, mean samples drawn against
 * accuracy, because the claim being made is not "adaptive is more accurate". It
 * is "adaptive reaches the same accuracy for far fewer calls", and that is only
 * legible when cost is on a shared axis.
 *
 * Every point is a replay of samples that were already generated, so this whole
 * panel costs nothing to produce. The stopping rule never sees the gold answer;
 * it only sees how much its own samples agree so far.
 */
export function AdaptivePanel({ report, theme }: { report: AdaptiveReport; theme: string }) {
  const [colors, setColors] = useState({ parallel: "#3b5bdb", sequential: "#a56a12", ink3: "#6f7683", rule: "#dcd8d1" });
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

  const fixed = report.fixed.map((f) => ({ x: f.mean_samples, y: f.accuracy, label: `fixed N=${f.n}` }));
  const adaptive = report.thresholds.map((t) => ({
    x: t.mean_samples, y: t.accuracy, label: `stop at ${Math.round(t.threshold * 100)}% agreement`,
  }));

  const headline = report.match
    ? {
        tone: "ok" as const,
        text: `matches the full N=${report.max_n} accuracy of ${Math.round(report.full.accuracy * 100)}% using ${report.match.mean_samples.toFixed(2)} samples on average, a ${Math.round((report.saving ?? 0) * 100)}% reduction in calls`,
      }
    : report.near
      ? {
          tone: "warn" as const,
          text: `gets within one point of the full N=${report.max_n} accuracy (${Math.round(report.near.accuracy * 100)}% against ${Math.round(report.full.accuracy * 100)}%) using ${report.near.mean_samples.toFixed(2)} samples on average, a ${Math.round((report.near_saving ?? 0) * 100)}% reduction`,
        }
      : {
          tone: "warn" as const,
          text: `did not reach the full N=${report.max_n} accuracy at any threshold on this run`,
        };

  return (
    <div>
      <ResponsiveContainer width="100%" height={250}>
        <ScatterChart margin={{ top: 8, right: 16, bottom: 26, left: 2 }}>
          <CartesianGrid stroke={colors.rule} strokeDasharray="2 3" />
          <XAxis
            type="number"
            dataKey="x"
            domain={[0, report.max_n]}
            stroke={colors.ink3}
            tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
          >
            <Label
              value="mean samples drawn per question"
              position="insideBottom"
              offset={-16}
              style={{ fontSize: 10, fill: colors.ink3, fontFamily: "var(--mono)" }}
            />
          </XAxis>
          <YAxis
            type="number"
            dataKey="y"
            domain={["dataMin - 0.03", "dataMax + 0.02"]}
            stroke={colors.ink3}
            tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
          />
          <Tooltip
            cursor={{ stroke: colors.ink3, strokeDasharray: "3 3" }}
            content={({ active, payload }: any) => {
              if (!active || !payload?.length) return null;
              const p = payload[0].payload;
              return (
                <div className="tooltip">
                  <div style={{ fontWeight: 600 }}>{p.label}</div>
                  <div>{Math.round(p.y * 100)}% accuracy</div>
                  <div>{p.x.toFixed(2)} samples</div>
                </div>
              );
            }}
          />
          <Legend wrapperStyle={{ fontSize: 11, fontFamily: "var(--mono)" }} />
          <Scatter name="fixed N" data={fixed} fill={colors.parallel} line={{ stroke: colors.parallel, strokeWidth: 2 }} shape="circle" isAnimationActive={false} />
          <Scatter name="adaptive stopping" data={adaptive} fill={colors.sequential} line={{ stroke: colors.sequential, strokeWidth: 2 }} shape="square" isAnimationActive={false} />
        </ScatterChart>
      </ResponsiveContainer>

      <div className="callout" data-tone={headline.tone === "ok" ? "info" : "warn"} style={{ marginTop: 10 }}>
        <div className="callout-title">result</div>
        Stopping early {headline.text}. Averaged over {report.trials} random orderings of each
        question&apos;s pool, so it is not an artefact of the order the samples happened to be
        recorded in.
      </div>
    </div>
  );
}
