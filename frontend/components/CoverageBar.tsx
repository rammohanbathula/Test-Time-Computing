"use client";

import type { Lesson } from "@/lib/types";

/**
 * The ceiling on parallel scaling, drawn.
 *
 * Every hard question falls into one of three buckets, and the order matters
 * because it is an argument: the vote captured it, the right answer was in the
 * pool but lost the vote, or the right answer was never sampled at all. Only the
 * middle bucket is recoverable by a better selection rule over this pool. The
 * last one is recoverable only by drawing more samples, or by a method that
 * writes a new answer rather than selecting one.
 */
export function CoverageBar({ coverage }: { coverage: Lesson["coverage"] }) {
  const { hard, covered, vote_captured, left_on_table } = coverage;
  if (!hard) return null;
  const missing = hard - covered;
  const pct = (n: number) => `${(n / hard) * 100}%`;

  const segments = [
    { n: vote_captured, key: "got", label: "vote got it right" },
    { n: left_on_table, key: "lost", label: "answer was there, out-voted" },
    { n: missing, key: "absent", label: "answer never sampled" },
  ].filter((s) => s.n > 0);

  return (
    <div className="coverage">
      <div className="coverage-track">
        {segments.map((s) => (
          <span
            key={s.key}
            className="coverage-seg"
            data-kind={s.key}
            style={{ width: pct(s.n) }}
            title={`${s.n} of ${hard}: ${s.label}`}
          />
        ))}
      </div>
      <div className="coverage-legend">
        {segments.map((s) => (
          <span className="coverage-item" key={s.key}>
            <span className="coverage-swatch" data-kind={s.key} />
            <span>
              <strong>{s.n}</strong> {s.label}
            </span>
          </span>
        ))}
      </div>
      <div className="coverage-note">
        Of {hard} questions the model got wrong, the correct answer appeared somewhere in the{" "}
        16 samples on <strong>{covered} of them</strong>. That is the ceiling for majority vote, for
        best-of-N, for any method that picks from <em>this</em> pool. A larger pool can raise it.
      </div>
    </div>
  );
}
