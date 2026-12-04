"use client";

import type { Estimate, Health } from "@/lib/types";

/**
 * The setup panel exists as much for cost control as for configuration.
 *
 * A full run is ~20 billed Together AI calls per question, so the call estimate
 * updates as the slider moves and sits above the Run button rather than below
 * it. When the exact configuration is already cached the panel says so and the
 * estimate drops to zero, which is true, not reassurance: the run will replay
 * the stored trace without touching the API.
 */
export function SetupPanel({
  health,
  count,
  setCount,
  seed,
  setSeed,
  estimate,
  running,
  onRun,
}: {
  health: Health | null;
  count: number;
  setCount: (n: number) => void;
  seed: number;
  setSeed: (n: number) => void;
  estimate: Estimate | null;
  running: boolean;
  onRun: (force: boolean) => void;
}) {
  const experiment = health?.experiment;
  const max = experiment?.max_questions ?? 30;
  const perQuestion = experiment?.calls_per_question ?? 20;
  const cached = estimate?.cached ?? false;
  const calls = cached ? 0 : count * perQuestion;
  const keyMissing = health ? !health.llm.configured : false;

  const presets = [
    { label: `preview · ${experiment?.preview_questions ?? 3}`, value: experiment?.preview_questions ?? 3 },
    { label: `default · ${experiment?.default_questions ?? 10}`, value: experiment?.default_questions ?? 10 },
    { label: "notebook · 24", value: 24 },
    { label: `max · ${max}`, value: max },
  ].filter((preset) => preset.value <= max);

  return (
    <div className="card setup">
      <div className="card-head">
        <p className="card-title">setup</p>
        <span className="mono dim" style={{ fontSize: 10.5 }}>
          {experiment
            ? `N≤${experiment.parallel_n} · K=${experiment.sequential_rounds} · ${experiment.max_tokens_per_call} max tokens/call`
            : ""}
        </span>
      </div>

      <div className="setup-grid">
        <div className="setup-cell">
          <label className="field-label" htmlFor="question-count">
            questions from the gsm8k test split
          </label>
          <div className="row" style={{ alignItems: "baseline", gap: 12, marginBottom: 6 }}>
            <span className="count-readout">{count}</span>
            <span className="mono dim" style={{ fontSize: 11 }}>
              sampled with seed {seed}
            </span>
          </div>
          <input
            id="question-count"
            type="range"
            min={1}
            max={max}
            value={count}
            disabled={running}
            onChange={(event) => setCount(Number(event.target.value))}
          />
          <div className="slider-scale">
            <span>1</span>
            <span>{max} (server cap)</span>
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            {presets.map((preset) => (
              <button
                key={preset.value}
                className="tiny preset"
                data-active={count === preset.value}
                disabled={running}
                onClick={() => setCount(preset.value)}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            <span className="field-label" style={{ margin: 0 }}>
              seed
            </span>
            {[7, 13, 42].map((option) => (
              <button
                key={option}
                className="tiny preset"
                data-active={seed === option}
                disabled={running}
                onClick={() => setSeed(option)}
              >
                {option}
              </button>
            ))}
            <span className="mono dim" style={{ fontSize: 10.5 }}>
              picks which questions, reproducibly
            </span>
          </div>
        </div>

        <div className="setup-cell">
          <span className="field-label">before you run</span>

          <div className="cost" data-free={cached}>
            <div className="cost-value">
              {cached ? "0 new API calls" : `~${calls.toLocaleString()} API calls`}
            </div>
            <div className="cost-note">
              {cached ? (
                <>
                  This exact configuration is already cached. Running it replays the stored trace
                  from the earlier real run and bills nothing.
                </>
              ) : (
                <>
                  {count} question{count === 1 ? "" : "s"} × ({experiment?.parallel_n ?? 16} parallel
                  samples + {(experiment?.sequential_rounds ?? 4)} sequential rounds, of which 1 is
                  the shared baseline) = {count} × {perQuestion}. Billed to your Together AI account
                  at {estimate?.model ?? health?.llm.model ?? "the configured model"}.
                </>
              )}
            </div>
          </div>

          <div className="row" style={{ marginTop: 12 }}>
            <button className="primary" disabled={running || keyMissing} onClick={() => onRun(false)}>
              {running ? "running…" : cached ? "Show cached run" : "Run experiment"}
            </button>
            {cached && (
              <button
                className="tiny"
                disabled={running}
                onClick={() => onRun(true)}
                title={`Re-samples the model and bills ~${count * perQuestion} calls`}
              >
                re-run &amp; re-bill
              </button>
            )}
          </div>

          {keyMissing && (
            <div className="cost-note" style={{ marginTop: 10 }}>
              The server has no <span className="mono">TOGETHER_API_KEY</span>. This demo has no
              offline mode by design, because nothing here is simulated, so runs are disabled until a key
              is set in <span className="mono">backend/.env</span>.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
