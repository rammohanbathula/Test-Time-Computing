"use client";

import { useState } from "react";
import { Chip, Fold } from "./Primitives";
import type { RunSnapshot } from "@/lib/types";

/**
 * Progressive reveal of a real run, in the notebook's order: baseline pass, then
 * the parallel arm, then the sequential arm.
 *
 * Nothing here is a placeholder animation. Every filled sample slot is one
 * completed Together AI call, and the easy/hard counter is recomputed from
 * baselines that have actually landed, so the split visibly emerges from the
 * model's own performance instead of being announced at the end.
 */

function Phase({
  name,
  arm,
  done,
  total,
  detail,
  state,
}: {
  name: string;
  arm?: "par" | "seq";
  done: number;
  total: number;
  detail: string;
  state: "pending" | "active" | "done";
}) {
  const fraction = total > 0 ? Math.min(1, done / total) : 0;
  return (
    <div className="phase" data-arm={arm} data-state={state}>
      <div className="phase-fill" style={{ width: `${fraction * 100}%` }} />
      <div className="phase-inner">
        <div className="phase-name">
          {state === "active" && <span className="dot pulse" />}
          {state === "done" && <span>✓</span>}
          {name}
        </div>
        <div className="phase-count">
          {done.toLocaleString()} <span className="dim">/ {total.toLocaleString()}</span>
        </div>
        <div className="mono dim" style={{ fontSize: 10.5, marginTop: 2 }}>
          {detail}
        </div>
      </div>
    </div>
  );
}

function phaseState(snapshot: RunSnapshot, phase: string, done: number, total: number) {
  if (done >= total && total > 0) return "done" as const;
  if (snapshot.phase === phase && snapshot.status === "running") return "active" as const;
  return "pending" as const;
}

export function LiveTrace({ snapshot }: { snapshot: RunSnapshot }) {
  const [open, setOpen] = useState<number | null>(null);
  const progress = snapshot.progress;
  const config = snapshot.config;

  return (
    <div className="stack">
      <div className="card">
        <div className="card-head">
          <p className="card-title">run · {snapshot.run_id}</p>
          <div className="row" style={{ gap: 7 }}>
            {snapshot.meta.served_from_cache ? (
              <Chip tone="ok" dot>
                cached · 0 new calls
              </Chip>
            ) : (
              <Chip dot={snapshot.status === "running"}>
                {progress.api_calls_so_far.toLocaleString()} real API calls so far
              </Chip>
            )}
            <Chip tone={progress.easy_so_far > 0 ? "ok" : undefined}>easy {progress.easy_so_far}</Chip>
            <Chip tone={progress.hard_so_far > 0 ? "bad" : undefined}>hard {progress.hard_so_far}</Chip>
          </div>
        </div>

        <div className="phases">
          <Phase
            name="1 · baseline"
            done={progress.baselines_done}
            total={progress.questions}
            detail="temp 0 · sorts easy/hard · becomes sequential K=1"
            state={phaseState(snapshot, "baseline", progress.baselines_done, progress.questions)}
          />
          <Phase
            name="2 · parallel"
            arm="par"
            done={progress.parallel_samples_done}
            total={progress.parallel_samples_total}
            detail={`temp 0.7 · ${config.parallel_n} samples/question · voted at N=${config.checkpoints.join("/")}`}
            state={phaseState(snapshot, "parallel", progress.parallel_samples_done, progress.parallel_samples_total)}
          />
          <Phase
            name="3 · sequential"
            arm="seq"
            done={progress.sequential_rounds_done}
            total={progress.sequential_rounds_total}
            detail={`temp 0 · one chain · K=1…${config.sequential_rounds}`}
            state={phaseState(snapshot, "sequential", progress.sequential_rounds_done, progress.sequential_rounds_total)}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-head">
          <p className="card-title">per-question trace</p>
          <span className="mono dim" style={{ fontSize: 10.5 }}>
            click a row for the model&apos;s actual text
          </span>
        </div>
        <div>
          {snapshot.questions.map((question) => {
            const baseline = snapshot.baselines[question.index];
            const pool = snapshot.parallel_samples[question.index] ?? [];
            const rounds = snapshot.sequential[question.index] ?? [];
            const parallelRow = snapshot.parallel[question.index];
            const isOpen = open === question.index;

            return (
              <div className="qrow" key={question.index}>
                <div
                  className="qhead"
                  onClick={() => setOpen(isOpen ? null : question.index)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") setOpen(isOpen ? null : question.index);
                  }}
                >
                  <span className="qindex">{String(question.index + 1).padStart(2, "0")}</span>
                  <span className="qtext">{question.question}</span>
                  <span className="qmarks">
                    {baseline ? (
                      <Chip tone={baseline.correct ? "ok" : "bad"}>
                        {baseline.correct ? "easy" : "hard"}
                      </Chip>
                    ) : (
                      <Chip>
                        <span className="dim">baseline…</span>
                      </Chip>
                    )}

                    {/* One slot per billed parallel sample. */}
                    <span className="pool" title={`${pool.filter(Boolean).length}/${config.parallel_n} samples returned`}>
                      {Array.from({ length: config.parallel_n }).map((_, slot) => {
                        const sample = pool[slot];
                        const state = !sample
                          ? "pending"
                          : sample.answer !== null && Math.abs(sample.answer - question.gold) < 1e-4
                            ? "ok"
                            : "bad";
                        return <span className="slot" key={slot} data-state={state} />;
                      })}
                    </span>

                    <span className="rounds">
                      {Array.from({ length: config.sequential_rounds }).map((_, i) => {
                        const round = rounds.find((entry) => entry.round === i + 1);
                        return (
                          <span
                            className="round-mark"
                            key={i}
                            data-state={round ? (round.correct ? "ok" : "bad") : undefined}
                            title={round ? `K=${round.round}: ${round.answer ?? "no answer"} (${round.tokens} cumulative tokens)` : `K=${i + 1} pending`}
                          >
                            K{i + 1}
                          </span>
                        );
                      })}
                    </span>
                  </span>
                </div>

                {isOpen && (
                  <div className="qdetail">
                    <div className="qblock">
                      <div className="qblock-title">gsm8k question · row {question.gsm8k_index} · gold {question.gold}</div>
                      <pre className="text">{question.question}</pre>
                    </div>

                    <div className="qblock">
                      <Fold summary="gold worked solution (from the dataset)">
                        <pre className="text">{question.answer}</pre>
                      </Fold>
                    </div>

                    {parallelRow && (
                      <div className="qblock">
                        <div className="qblock-title">parallel · majority vote over prefixes of one 16-sample pool</div>
                        <div className="row" style={{ gap: 7 }}>
                          {config.checkpoints.map((n) => {
                            const correct = parallelRow[`parallel_n${n}_correct`] as boolean;
                            const vote = parallelRow[`parallel_n${n}_vote`] as number | null;
                            const tokens = parallelRow[`parallel_n${n}_tokens`] as number;
                            return (
                              <Chip key={n} tone={correct ? "ok" : "bad"}>
                                N={n} → {vote ?? "n/a"} · {tokens.toLocaleString()} tok
                              </Chip>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {rounds.map((round) => (
                      <div className="qblock" key={round.round}>
                        <div className="qblock-title">
                          sequential K={round.round}
                          {round.round === 1 ? " (the baseline call, reused)" : " (self-revision)"} · answer{" "}
                          {round.answer ?? "n/a"} · {round.tokens.toLocaleString()} cumulative tokens ·{" "}
                          {round.correct ? "correct" : "wrong"}
                        </div>
                        <Fold summary={round.round === 1 ? "baseline response" : `revision ${round.round - 1} response`}>
                          <pre className="text">{round.text ?? baseline?.text ?? ""}</pre>
                        </Fold>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
