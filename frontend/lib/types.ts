// Mirrors the snapshot returned by GET /api/ttc/run/{run_id}, which is built by
// backend/app/runner.py from values computed in backend/ttc_core.py.

export interface Health {
  status: string;
  llm: { provider: string; model: string; configured: boolean };
  experiment: {
    parallel_n: number;
    parallel_checkpoints: number[];
    sequential_rounds: number;
    max_tokens_per_call: number;
    max_concurrency: number;
    calls_per_question: number;
    max_questions: number;
    default_questions: number;
    preview_questions: number;
    dataset: string;
  };
  cached_runs: number;
  env_notes: string[];
}

export interface QuestionRef {
  index: number;
  gsm8k_index: number;
  question: string;
  gold: number;
  answer: string; // the full GSM8K worked solution, ending in "#### <number>"
}

export interface BaselineRecord {
  index: number;
  answer: number | null;
  gold: number;
  correct: boolean;
  tokens: number;
  text: string;
}

export interface ParallelSample {
  answer: number | null;
  tokens: number;
}

/** One row of the notebook's parallel checkpoint table (Cell 15). */
export interface ParallelRow {
  question: string;
  gold: number;
  [key: string]: unknown; // parallel_n{1,4,8,16}_{correct,tokens,vote}
}

export interface SequentialRound {
  round: number;
  answer: number | null;
  tokens: number; // cumulative
  correct: boolean;
  text: string | null;
}

export interface Curve {
  checkpoints: number[];
  x: (number | null)[]; // mean cumulative completion tokens per question
  y: (number | null)[]; // mean accuracy
}

export interface Panel {
  label: string;
  n: number;
  parallel: Curve;
  sequential: Curve;
}

export type ChartData = { easy: Panel; hard: Panel };

export interface PanelFindings {
  n: number;
  empty: boolean;
  parallel_final?: { checkpoint: number; accuracy: number; tokens: number };
  sequential_final?: { checkpoint: number; accuracy: number; tokens: number };
  final_margin?: number;
  sequential_ahead_at_end?: boolean;
  small_subset?: boolean;
}

export interface Summary {
  headline: string;
  notes: string[];
  easy: PanelFindings;
  hard: PanelFindings;
}

export interface Progress {
  questions: number;
  baselines_done: number;
  parallel_samples_done: number;
  parallel_samples_total: number;
  parallel_questions_done: number;
  sequential_rounds_done: number;
  sequential_rounds_total: number;
  easy_so_far: number;
  hard_so_far: number;
  api_calls_so_far: number;
}

export interface RunConfig {
  question_count: number;
  seed: number;
  model: string;
  parallel_n: number;
  sequential_rounds: number;
  checkpoints: number[];
  max_tokens_per_call: number;
  max_concurrency: number;
  question_indices: number[];
  estimated_api_calls: number;
}

export interface RunSnapshot {
  run_id: string;
  status: "running" | "done" | "error";
  phase: "baseline" | "parallel" | "sequential" | "done";
  error: string | null;
  created_at: string;
  config: RunConfig;
  questions: QuestionRef[];
  baselines: (BaselineRecord | null)[];
  parallel: (ParallelRow | null)[];
  parallel_samples: (ParallelSample | null)[][];
  sequential: SequentialRound[][];
  chart_data: ChartData | null;
  summary: Summary | null;
  progress: Progress;
  meta: {
    api_calls: number;
    duration_s: number | null;
    served_from_cache: boolean;
    origin_run_id: string | null;
    cache_key: string;
  };
}

export interface Estimate {
  question_count: number;
  seed: number;
  model: string;
  estimated_api_calls: number;
  cached: boolean;
  cache_key: string | null;
  detail?: string;
}

// --- Learn mode -------------------------------------------------------------
// Mirrors backend/app/lesson.py, which re-reads a completed run and picks the
// questions that make the mechanism visible.

export interface HistogramBar {
  value: number | null;
  count: number;
  correct: boolean;
}

export interface LessonDetail {
  index: number;
  gsm8k_index: number | null;
  question: string;
  gold: number;
  gold_solution: string;
  label_error: { dataset_label: number; correct: number } | null;
  baseline: BaselineRecord;
  baseline_cut_off: boolean;
  samples_at_cap: number;
  token_cap: number;
  histogram: HistogramBar[];
  samples: { answer: number | null; tokens: number; correct: boolean }[];
  sample_count: number;
  distinct_answers: number;
  vote: { n: number; answer: number | null; correct: boolean | null; tokens: number | null };
  sequential: SequentialRound[];
  sequential_correct: boolean | null;
  sequential_tokens: number | null;
}

export interface Lesson {
  run_id: string;
  config: RunConfig;
  counts: { questions: number; easy: number; hard: number };
  hero: LessonDetail | null;
  counter: LessonDetail | null;
  escapee: LessonDetail | null;
  label_error: LessonDetail | null;
  truncation_control: {
    n: number;
    host: string;
    date: string;
    short_host: string | null;
    long_cap: number;
    short_cap: number;
    calls: number;
    one_shot_correct: number;
    one_shot_complete: number;
    revision_changed: number;
    by_budget: { budget: number; parallel: number; sequential: number; continue_short: number | null }[];
  } | null;
  truncation: {
    token_cap: number;
    hard: number;
    cut_off: number;
    finished_wrong: number;
    revision_rescued: number;
    rescued_from_cut_off: number;
    hard_samples: number;
    hard_samples_at_cap: number;
  };
  budget: {
    parallel_tokens: number;
    sequential_tokens: number;
    one_answer_tokens: number;
    parallel_equivalent_answers: number;
    sequential_equivalent_answers: number;
    subset: string;
  } | null;
  chart_data: ChartData;
  summary: Summary;
  coverage: {
    hard: number;
    covered: number;
    vote_captured: number;
    left_on_table: number;
    escaped_pool: number;
    escaped_cut_off: number;
    escaped_indices: number[];
    covered_indices: number[];
  };
  rescue: {
    hard: number;
    easy: number;
    vote_rescued: number;
    revision_rescued: number;
    vote_broke: number;
    revision_broke: number;
  };
  revision_behaviour: {
    questions: number;
    unchanged: number;
    changed: number;
    rescued: number;
    damaged: number;
    when_right: { n: number; unchanged: number; changed: number; rescued: number; damaged: number };
    when_wrong: { n: number; unchanged: number; changed: number; rescued: number; damaged: number };
  };
  verifier: {
    model: string;
    totals: {
      hard: number;
      covered: number;
      vote: number;
      verifier: number;
      converted: number;
      choosable: number;
      extra_calls: number;
    };
  } | null;
  revision_variants: {
    n: number;
    control_rescued: number;
    control_changed: number;
    best_name: string;
    best_rescued: number;
    best_label: string;
    worst_name: string;
    worst_rescued: number;
    margin: number;
    verdict: "helped" | "noise" | "hurt";
    helped: boolean;
    harmful: { name: string; rescued: number; label: string }[];
    variants: {
      name: string;
      label: string;
      temperature: number;
      changed: number;
      rescued: number;
      n: number;
    }[];
  } | null;
  availability: {
    has_hard: boolean;
    hero_is_hard: boolean;
    hero_vote_rescued: boolean;
    hero_revision_failed: boolean;
    counter_is_unanimous: boolean;
  };
}

export interface LessonEntry {
  cache_key: string;
  run_id: string;
  question_count: number;
  seed: number;
  model: string;
  api_calls: number;
  headline: string | null;
  easy: number | null;
  hard: number | null;
  bundled: boolean;
}

export interface CompareRun {
  cache_key: string;
  model: string;
  run_id: string;
  rescue: Lesson["rescue"];
  revision_behaviour: Lesson["revision_behaviour"];
  truncation: Lesson["truncation"];
  chart_data: ChartData;
  headline: string;
}

// --- budget and adaptive ----------------------------------------------------

export interface BudgetRow {
  budget: number;
  strategy: "parallel" | "sequential" | "one-shot" | "verify";
  accuracy?: number | null;
  hard_accuracy?: number | null;
  tokens?: number | null;
  serial_depth?: number;
  available: boolean;
  reason?: string;
  note?: string;
}

export interface BudgetReport {
  budgets: number[];
  rows: BudgetRow[];
  verify: BudgetRow | null;
  max_sequential_round: number;
  extended: boolean;
  questions: number;
  hard: number;
  model: string;
}

export interface AdaptivePoint {
  threshold: number;
  accuracy: number;
  mean_samples: number;
  hard_accuracy: number | null;
  hard_mean_samples: number | null;
}

export interface AdaptiveReport {
  thresholds: AdaptivePoint[];
  fixed: { n: number; accuracy: number; mean_samples: number; hard_accuracy: number | null }[];
  max_n: number;
  trials: number;
  min_n: number;
  questions: number;
  easy: number;
  hard: number;
  full: { n: number; accuracy: number; mean_samples: number };
  match: AdaptivePoint | null;
  near: AdaptivePoint | null;
  dominated: { fixed: { n: number; accuracy: number }; policy: AdaptivePoint } | null;
  saving: number | null;
  near_saving: number | null;
  model: string;
}

export interface SummaryRow {
  model: string;
  strategy: string;
  param: string;
  budget: number;
  subset: string;
  correct: number;
  total: number;
  accuracy: number;
  ci_low: number;
  ci_high: number;
  seed_min: number | string;
  seed_max: number | string;
  n_seeds: number;
  mean_calls: number;
  mean_tokens: number;
  mean_depth: number;
}

export interface PairedRow {
  budget: number;
  seed: number;
  parallel_only: number;
  sequential_only: number;
  both: number;
  neither: number;
  p: number;
  p_range: [number, number];
}

export interface ModelDiagnostics {
  truncation: {
    hard: number;
    cut_off: number;
    finished_wrong: number;
    hard_samples: { at_cap: number; samples: number };
  };
  paired_hard: PairedRow[];
  ties_hard: { n: number; tied_at_16: number };
}

export interface ResultsSummary {
  n_questions: number;
  models: string[];
  matched_budget: SummaryRow[];
  adaptive: SummaryRow[];
  diagnostics?: Record<string, ModelDiagnostics>;
}
