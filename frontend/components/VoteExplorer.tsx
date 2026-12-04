"use client";

import { useState } from "react";
import { num } from "./Primitives";
import type { LessonDetail, RunConfig } from "@/lib/types";

/**
 * Turn the dial yourself.
 *
 * Every position of this slider is a real result, not an interpolation: the
 * experiment already took N=1/4/8/16 as *prefixes of one pool of 16 samples*, so
 * re-taking the vote over the first N is exactly what the backend did, and every
 * intermediate N is available for free. Nothing here calls the API.
 *
 * The point of making it draggable is that the failure mode becomes something
 * you do rather than something you are told: on a question where the model is
 * unanimously wrong, you can push N to 16 and watch the answer not move.
 */

function majorityVote(answers: (number | null)[]): number | null {
  const valid = answers.filter((a): a is number => a !== null);
  if (!valid.length) return null;
  // Same rule as ttc_core.majority_vote: round to 2dp before counting, so "42"
  // and "42.0" cannot split a vote.
  const tally = new Map<number, number>();
  for (const a of valid) {
    const key = Math.round(a * 100) / 100;
    tally.set(key, (tally.get(key) ?? 0) + 1);
  }
  let best: number | null = null;
  let bestCount = -1;
  for (const [value, count] of tally) {
    if (count > bestCount) {
      best = value;
      bestCount = count;
    }
  }
  return best;
}

export function VoteExplorer({ detail, config }: { detail: LessonDetail; config: RunConfig }) {
  const maxN = detail.samples.length;
  const [n, setN] = useState(Math.min(4, maxN));
  const [k, setK] = useState(1);

  const prefix = detail.samples.slice(0, n);
  const vote = majorityVote(prefix.map((s) => s.answer));
  const voteCorrect = vote !== null && Math.abs(vote - detail.gold) < 1e-4;
  const tokens = prefix.reduce((sum, s) => sum + s.tokens, 0);
  const agreeing = prefix.filter((s) => s.answer !== null && Math.round(s.answer * 100) / 100 === vote).length;

  const round = detail.sequential[Math.min(k, detail.sequential.length) - 1];

  return (
    <div className="explorer">
      <div className="explorer-half">
        <div className="explorer-head">
          <span className="explorer-arm" data-arm="par">
            parallel
          </span>
          <span className="mono dim" style={{ fontSize: 11 }}>
            vote over the first {n} of {maxN}
          </span>
        </div>

        <input
          type="range"
          min={1}
          max={maxN}
          value={n}
          onChange={(event) => setN(Number(event.target.value))}
          aria-label="number of samples to vote over"
        />

        <div className="pool" style={{ marginTop: 8, flexWrap: "wrap", gap: 3 }}>
          {detail.samples.map((sample, i) => (
            <span
              key={i}
              className="slot"
              data-state={i >= n ? "pending" : sample.correct ? "ok" : "bad"}
              style={{ opacity: i >= n ? 0.28 : 1, width: 11, height: 18 }}
              title={`sample ${i + 1}: ${sample.answer ?? "unparsed"}`}
            />
          ))}
        </div>

        <div className="explorer-readout">
          <span className="explorer-value" data-correct={voteCorrect}>
            {vote ?? "n/a"}
          </span>
          <span className="explorer-meta">
            {agreeing} of {n} agreed · {num(tokens)} tokens ·{" "}
            {voteCorrect ? "correct" : `wrong (gold ${detail.gold})`}
          </span>
        </div>
      </div>

      <div className="explorer-half">
        <div className="explorer-head">
          <span className="explorer-arm" data-arm="seq">
            sequential
          </span>
          <span className="mono dim" style={{ fontSize: 11 }}>
            after {k - 1} revision{k - 1 === 1 ? "" : "s"}
          </span>
        </div>

        <input
          type="range"
          min={1}
          max={config.sequential_rounds}
          value={k}
          onChange={(event) => setK(Number(event.target.value))}
          aria-label="number of revision rounds"
        />

        <div className="chain" style={{ marginTop: 8 }}>
          {detail.sequential.map((entry, i) => (
            <span key={entry.round} style={{ display: "contents" }}>
              {i > 0 && <span className="chain-arrow">→</span>}
              <span
                className="chain-step"
                data-correct={i < k ? entry.correct : undefined}
                style={{ opacity: i < k ? 1 : 0.3 }}
              >
                K{entry.round}: {entry.answer ?? "n/a"}
              </span>
            </span>
          ))}
        </div>

        <div className="explorer-readout">
          <span className="explorer-value" data-correct={round?.correct}>
            {round?.answer ?? "n/a"}
          </span>
          <span className="explorer-meta">
            {num(round?.tokens)} tokens ·{" "}
            {round?.correct ? "correct" : `wrong (gold ${detail.gold})`}
          </span>
        </div>
      </div>
    </div>
  );
}
