"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Label,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Chip, CopyButton, Metric, num, pct } from "./Primitives";
import type { Panel, RunSnapshot } from "@/lib/types";

/**
 * The notebook's Step 5/6 chart, drawn client-side from `chart_data`.
 *
 * The backend hands over exactly the arrays the notebook's plotting cell builds
 *, mean cumulative completion tokens on x, mean accuracy on y, per checkpoint,
 * split into the same two subsets. This component zips them into points and
 * draws them. It computes no accuracy and no token total of its own, so the two
 * artifacts cannot drift into being two different analyses that merely look
 * alike. tools/verify_port.py checks that equality against the notebook itself.
 */

type Point = { x: number; y: number; checkpoint: number; arm: "parallel" | "sequential" };

function toPoints(curve: Panel["parallel"], arm: Point["arm"]): Point[] {
  return curve.checkpoints
    .map((checkpoint, i) => ({ x: curve.x[i], y: curve.y[i], checkpoint, arm }))
    .filter((point): point is Point => point.x !== null && point.y !== null);
}

/** recharts needs real colour strings, so resolve the theme tokens at runtime. */
function useAccents(theme: string) {
  const [accents, setAccents] = useState({
    parallel: "#3b5bdb",
    sequential: "#a56a12",
    ink3: "#6f7683",
    rule: "#dcd8d1",
  });
  useEffect(() => {
    const style = getComputedStyle(document.documentElement);
    const read = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback;
    setAccents({
      parallel: read("--parallel", "#3b5bdb"),
      sequential: read("--sequential", "#a56a12"),
      ink3: read("--ink-3", "#6f7683"),
      rule: read("--rule", "#dcd8d1"),
    });
  }, [theme]);
  return accents;
}

function PointTooltip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload as Point;
  const label = point.arm === "parallel" ? `N=${point.checkpoint} samples, voted` : `K=${point.checkpoint} rounds`;
  return (
    <div className="tooltip">
      <div style={{ fontWeight: 600 }}>{label}</div>
      <div>accuracy {pct(point.y)}</div>
      <div>{num(point.x)} avg. tokens</div>
    </div>
  );
}

function ChartPanel({ panel, theme }: { panel: Panel; theme: string }) {
  const accents = useAccents(theme);
  const parallel = toPoints(panel.parallel, "parallel");
  const sequential = toPoints(panel.sequential, "sequential");

  return (
    <div className="panel">
      <div className="panel-head">
        <h3 className="panel-title">{panel.label}</h3>
        <span className="panel-n">n = {panel.n}</span>
      </div>

      {panel.n === 0 ? (
        <div className="panel-empty">
          No questions fell into this subset in this run, so there is nothing to plot. The split is
          whatever the baseline pass produced.
        </div>
      ) : (
        <>
          <div className="legend">
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: accents.parallel }} />
              parallel · majority vote
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: accents.sequential }} />
              sequential · self-revision
            </span>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <ScatterChart margin={{ top: 6, right: 14, bottom: 26, left: 2 }}>
              <CartesianGrid stroke={accents.rule} strokeDasharray="2 3" />
              <XAxis
                type="number"
                dataKey="x"
                stroke={accents.ink3}
                tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
                tickFormatter={(value: number) => (value >= 1000 ? `${(value / 1000).toFixed(1)}k` : String(value))}
                domain={["dataMin", "dataMax"]}
              >
                <Label
                  value="avg. cumulative completion tokens per question"
                  position="insideBottom"
                  offset={-16}
                  style={{ fontSize: 10, fill: accents.ink3, fontFamily: "var(--mono)" }}
                />
              </XAxis>
              <YAxis
                type="number"
                dataKey="y"
                // Same limits as the notebook, so the two panels and the two
                // artifacts are read on one scale.
                domain={[-0.05, 1.05]}
                ticks={[0, 0.25, 0.5, 0.75, 1]}
                stroke={accents.ink3}
                tick={{ fontSize: 10, fontFamily: "var(--mono)" }}
                tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
              />
              <Tooltip content={<PointTooltip />} cursor={{ stroke: accents.ink3, strokeDasharray: "3 3" }} />
              <Scatter
                name="Parallel (majority vote)"
                data={parallel}
                fill={accents.parallel}
                line={{ stroke: accents.parallel, strokeWidth: 2 }}
                shape="circle"
                isAnimationActive={false}
              />
              <Scatter
                name="Sequential (self-revision)"
                data={sequential}
                fill={accents.sequential}
                line={{ stroke: accents.sequential, strokeWidth: 2 }}
                shape="square"
                isAnimationActive={false}
              />
            </ScatterChart>
          </ResponsiveContainer>
        </>
      )}
    </div>
  );
}

export function Results({ snapshot, theme }: { snapshot: RunSnapshot; theme: string }) {
  if (!snapshot.chart_data || !snapshot.summary) return null;
  const { chart_data: chart, summary, meta, config } = snapshot;

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <p className="card-title">token-normalized comparison · notebook steps 5 &amp; 6</p>
          <span className="mono dim" style={{ fontSize: 10.5 }}>
            {config.model}
          </span>
        </div>
        <div className="panels">
          <ChartPanel panel={chart.easy} theme={theme} />
          <ChartPanel panel={chart.hard} theme={theme} />
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <p className="card-title">what this run actually showed</p>
          <CopyButton value={snapshot} label="copy full trace as json" />
        </div>
        <div className="card-body">
          {/* Written from this run's numbers by ttc_core.interpret(); it states a
              missing crossover as plainly as a present one. */}
          <p className="headline">{summary.headline}</p>
          <ul className="notes">
            {summary.notes.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </div>
      </div>

      <div className="metrics">
        <Metric value={config.question_count} label="questions" />
        <Metric value={`${chart.easy.n} / ${chart.hard.n}`} label="easy / hard" />
        <Metric value={meta.api_calls.toLocaleString()} label="api calls" />
        <Metric value={meta.duration_s ? `${meta.duration_s}s` : "n/a"} label="wall clock" />
        <Metric value={`seed ${config.seed}`} label="question sample" />
        <Metric
          value={meta.served_from_cache ? "cached" : "live"}
          label={meta.served_from_cache ? "0 new calls" : "billed now"}
        />
      </div>

      {meta.served_from_cache && (
        <div className="row">
          <Chip tone="ok" dot>
            replayed from cache
          </Chip>
          <span className="dim" style={{ fontSize: 13 }}>
            These are the real results of run {meta.origin_run_id}, which made{" "}
            {meta.api_calls.toLocaleString()} billed calls. Re-serving them costs nothing; nothing
            was re-generated or simulated.
          </span>
        </div>
      )}
    </div>
  );
}
