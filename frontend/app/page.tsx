"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { LiveTrace } from "@/components/LiveTrace";
import { Callout, Chip } from "@/components/Primitives";
import { Results } from "@/components/Results";
import { SetupPanel } from "@/components/SetupPanel";
import { LearnMode } from "@/components/LearnMode";
import { MapMode } from "@/components/MapMode";
import type {
  AdaptiveReport,
  CompareRun,
  Estimate,
  Health,
  Lesson,
  LessonEntry,
  ResultsSummary,
  RunSnapshot,
} from "@/lib/types";

const POLL_MS = 900;

export default function Page() {
  const [theme, setTheme] = useState<"light" | "dark">("dark");
  const [health, setHealth] = useState<Health | null>(null);
  const [count, setCount] = useState(10);
  const [seed, setSeed] = useState(7);
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [snapshot, setSnapshot] = useState<RunSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [mode, setMode] = useState<"map" | "learn" | "lab">("learn");
  const [lessons, setLessons] = useState<LessonEntry[]>([]);
  const [lessonKey, setLessonKey] = useState<string | null>(null);
  const [lesson, setLesson] = useState<Lesson | null>(null);
  const [lessonRun, setLessonRun] = useState<RunSnapshot | null>(null);
  const [compare, setCompare] = useState<CompareRun[]>([]);
  const [adaptiveReport, setAdaptiveReport] = useState<AdaptiveReport | null>(null);
  const [summary, setSummary] = useState<ResultsSummary | null>(null);
  const poll = useRef<ReturnType<typeof setTimeout> | null>(null);

  //, theme ---------------------------------------------------------------
  useEffect(() => {
    const stored = (typeof localStorage !== "undefined" && localStorage.getItem("ttc-theme")) as
      | "light"
      | "dark"
      | null;
    setTheme(stored ?? (window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark"));
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("ttc-theme", theme);
    } catch {
      /* private browsing can block storage; the theme still applies to this page */
    }
  }, [theme]);

  //, health --------------------------------------------------------------
  useEffect(() => {
    fetch("/api/health")
      .then((response) => response.json())
      .then((data: Health) => {
        setHealth(data);
        setCount(data.experiment.default_questions);
      })
      .catch(() => setHealth(null));
  }, []);

  //, live cost estimate --------------------------------------------------
  // Debounced so dragging the slider does not fire a request per pixel.
  useEffect(() => {
    const timer = setTimeout(() => {
      fetch(`/api/ttc/estimate?question_count=${count}&seed=${seed}`)
        .then((response) => response.json())
        .then(setEstimate)
        .catch(() => setEstimate(null));
    }, 220);
    return () => clearTimeout(timer);
  }, [count, seed]);

  // Bundled runs: real results, already paid for, so Learn mode works with no
  // key and no spend.
  // The aggregated results table, produced by experiments/run_all.py. The lesson
  // renders numbers from this rather than recomputing them, so page, figures and
  // write-up cannot drift apart.
  useEffect(() => {
    fetch("/api/ttc/summary")
      .then((r) => (r.ok ? r.json() : null))
      .then(setSummary)
      .catch(() => setSummary(null));
  }, []);

  useEffect(() => {
    fetch("/api/ttc/lessons")
      .then((response) => response.json())
      .then((data) => {
        const entries: LessonEntry[] = data.entries ?? [];
        setLessons(entries);
        // Default to the run with the most hard questions: the comparison the
        // lesson is about only exists where the model got things wrong.
        const best = [...entries].sort((a, b) => (b.hard ?? 0) - (a.hard ?? 0))[0];
        if (best) setLessonKey(best.cache_key);
      })
      .catch(() => setLessons([]));
  }, []);

  useEffect(() => {
    if (!lessonKey) return;
    fetch(`/api/ttc/lesson/${lessonKey}`)
      .then((response) => response.json())
      .then(setLesson)
      .catch(() => setLesson(null));
    // The same run in snapshot shape, so Learn mode reuses the lab's chart
    // rather than drawing a second, separately-derived one.
    // Adaptive replays every pool a few hundred times, so it is fetched
    // separately rather than blocking the first paint.
    fetch(`/api/ttc/adaptive/${lessonKey}`)
      .then((r) => r.json())
      .then(setAdaptiveReport)
      .catch(() => setAdaptiveReport(null));
    fetch(`/api/ttc/cached/${lessonKey}`)
      .then((response) => response.json())
      .then((run: RunSnapshot) => {
        setLessonRun(run);
        // Any other cached run over the identical question set is a controlled
        // comparison; fetch it so act 7 can separate model from method.
        return fetch(
          `/api/ttc/compare?seed=${run.config.seed}&question_count=${run.config.question_count}`
        )
          .then((r) => r.json())
          .then((d) => setCompare(d.runs ?? []));
      })
      .catch(() => {
        setLessonRun(null);
        setCompare([]);
      });
  }, [lessonKey]);

  const stopPolling = useCallback(() => {
    if (poll.current) clearTimeout(poll.current);
    poll.current = null;
  }, []);

  useEffect(() => stopPolling, [stopPolling]);

  const pollOnce = useCallback(
    async (runId: string) => {
      try {
        const response = await fetch(`/api/ttc/run/${runId}`);
        if (!response.ok) throw new Error(`poll failed: HTTP ${response.status}`);
        const data: RunSnapshot = await response.json();
        setSnapshot(data);
        if (data.status === "running") {
          poll.current = setTimeout(() => pollOnce(runId), POLL_MS);
        } else {
          stopPolling();
          // A run that failed mid-flight reports the provider's error verbatim
          // rather than showing a partial chart as if it were complete.
          if (data.status === "error") setError(data.error);
          // The cache may now hold this configuration.
          fetch(`/api/ttc/estimate?question_count=${count}&seed=${seed}`)
            .then((r) => r.json())
            .then(setEstimate)
            .catch(() => undefined);
        }
      } catch (exception: any) {
        stopPolling();
        setError(String(exception?.message ?? exception));
      }
    },
    [count, seed, stopPolling]
  );

  async function run(force: boolean) {
    stopPolling();
    setError(null);
    setSnapshot(null);
    setStarting(true);
    try {
      const response = await fetch("/api/ttc/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question_count: count, seed, force_refresh: force }),
      });
      const data = await response.json();
      if (!response.ok) {
        setError(data.detail ?? `HTTP ${response.status}`);
        return;
      }
      await pollOnce(data.run_id);
    } catch (exception: any) {
      setError(String(exception?.message ?? exception));
    } finally {
      setStarting(false);
    }
  }

  const running = starting || snapshot?.status === "running";

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <h1 className="brand-title">Test-Time Compute</h1>
          <span className="brand-sub">parallel vs. sequential scaling</span>
        </div>
        <div className="row">
          {health && (
            <Chip tone={health.llm.configured ? "ok" : "bad"} dot>
              {health.llm.configured ? `${health.llm.provider}/${health.llm.model}` : "no TOGETHER_API_KEY"}
            </Chip>
          )}
          {health && <Chip>{health.experiment.dataset}</Chip>}
          {health && health.cached_runs > 0 && <Chip>{health.cached_runs} cached runs</Chip>}
          <span className="mode-switch">
            <button data-active={mode === "learn"} onClick={() => setMode("learn")}>
              lesson
            </button>
            <button data-active={mode === "map"} onClick={() => setMode("map")}>
              map
            </button>
            <button data-active={mode === "lab"} onClick={() => setMode("lab")}>
              lab
            </button>
          </span>
          <button className="tiny" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? "light" : "dark"}
          </button>
        </div>
      </header>

      <div className="page">
        {mode === "map" ? (
          <>
            <div className="page-head lesson">
              <p className="eyebrow">neurips 2026 education track · after snell et al., iclr 2025</p>
              <h2 className="page-title">Test-time compute, and where these two arms sit in it</h2>
              <p className="page-lede">
                Parallel sampling and sequential revision are two families out of about ten. They
                are the two this artifact implements end to end, on real questions with real model
                output, because two implemented properly teaches more than ten described. Here is
                the rest of the map, and an honest account of what is and is not built.
              </p>
            </div>
            <MapMode onGoToLesson={() => { setMode("learn"); window.scrollTo({ top: 0 }); }} />
          </>
        ) : mode === "learn" ? (
          <>
            <div className="page-head lesson">
              <p className="eyebrow">neurips 2026 education track · after snell et al., iclr 2025</p>
              <h2 className="page-title">Same compute. Different allocation. What happens?</h2>
              <p className="page-lede">
                A model that gets a question wrong can be given more compute at the moment it
                answers, without retraining it and without making it bigger. The question this
                artifact is built around is not whether to spend more, but{" "}
                <strong>where to put it</strong>: the same budget of model calls, allocated to
                sampling widely or to revising deeply, can look very different, and checking why it
                looks different is half the lesson. Thirteen steps, on real questions and real output.
              </p>
              <div className="row" style={{ marginTop: 12 }}>
                <Chip tone="ok" dot>
                  free to explore, this run was already paid for
                </Chip>
                {lessons.length > 1 && (
                  <span className="row" style={{ gap: 6 }}>
                    <span className="mono dim" style={{ fontSize: 10.5 }}>
                      run:
                    </span>
                    {lessons.map((entry) => (
                      <button
                        key={entry.cache_key}
                        className="tiny preset"
                        data-active={lessonKey === entry.cache_key}
                        onClick={() => setLessonKey(entry.cache_key)}
                        title={`${entry.model} · seed ${entry.seed} · ${entry.hard ?? "?"} hard of ${entry.question_count}`}
                      >
                        {entry.model.split("/").pop()?.split("-")[0]} · {entry.question_count}q ·{" "}
                        {entry.hard ?? "?"} hard
                      </button>
                    ))}
                  </span>
                )}
              </div>
            </div>

            {lesson ? (
              <LearnMode
                lesson={lesson}
                snapshot={lessonRun}
                compare={compare}
                adaptiveReport={adaptiveReport}
                summary={summary}
                theme={theme}
                onGoToLab={() => {
                  setMode("lab");
                  window.scrollTo({ top: 0 });
                }}
              />
            ) : (
              <Callout tone="info" title="loading the bundled run">
                Reading a completed experiment from disk. No API calls involved.
              </Callout>
            )}
          </>
        ) : (
          <>
            <div className="page-head">
              <p className="eyebrow">neurips 2026 education track · after snell et al., iclr 2025</p>
              <h2 className="page-title">
                Which kind of extra thinking helps, and does it depend on the question?
              </h2>
              <p className="page-lede">
                Two ways to spend more compute at test time, racing on the same real GSM8K questions.{" "}
                <strong>Parallel</strong> takes {health?.experiment.parallel_n ?? 16} independent
                samples and majority-votes them, checkpointed at N=
                {(health?.experiment.parallel_checkpoints ?? [1, 4, 8, 16]).join("/")}.{" "}
                <strong>Sequential</strong> keeps one conversation and asks the model to check its
                own work {(health?.experiment.sequential_rounds ?? 4) - 1} times, checkpointed every
                round. Both are plotted against tokens spent, so an N=16 point and a K=4 point are
                genuinely comparable.
              </p>
              <p className="page-lede">
                New here?{" "}
                <button className="tiny" onClick={() => setMode("learn")}>
                  start with the walkthrough
                </button>{" "}
                . It uses a run that is already paid for, so it costs nothing.
              </p>
            </div>

            <div className="stack">
              <SetupPanel
                health={health}
                count={count}
                setCount={setCount}
                seed={seed}
                setSeed={setSeed}
                estimate={estimate}
                running={!!running}
                onRun={run}
              />

              {error && (
                <Callout tone="bad" title="run failed">
                  {error}
                </Callout>
              )}

              {snapshot && <LiveTrace snapshot={snapshot} />}
              {snapshot?.status === "done" && <Results snapshot={snapshot} theme={theme} />}

              {!snapshot && (
                <Callout tone="info" title="how the questions get sorted">
                  The easy/hard split is not chosen. Every question gets one greedy baseline attempt
                  first; whatever the model gets right on that attempt is &ldquo;easy&rdquo; and
                  whatever it gets wrong is &ldquo;hard.&rdquo; That same baseline call is also the
                  sequential arm&apos;s K=1 checkpoint, so it is paid for once and used twice.
                </Callout>
              )}
            </div>
          </>
        )}

        <footer style={{ marginTop: 34, paddingTop: 16, borderTop: "1px solid var(--rule)" }}>
          <p className="mono dim" style={{ fontSize: 11, margin: 0, lineHeight: 1.7 }}>
            Grading, majority vote, checkpointing and prompts are a direct port of{" "}
            <span style={{ color: "var(--ink-2)" }}>test_time_compute.ipynb</span>; equality with the
            notebook is checked by <span style={{ color: "var(--ink-2)" }}>tools/verify_port.py</span>.
            <br />
            Eval sets: GSM8K (OpenAI, MIT license); MATH-500 integer subset as a second-task check.
            Built on Snell et al. (ICLR 2025), Wang et al. (ICLR 2023) and Huang et al. (ICLR 2024);
            full references in the paper. Nothing on this page is simulated.
          </p>
        </footer>
      </div>
    </>
  );
}
