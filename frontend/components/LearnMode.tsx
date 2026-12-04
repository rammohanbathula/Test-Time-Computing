"use client";

import { useEffect, useState } from "react";
import { Chip, num, pct } from "./Primitives";
import { Results } from "./Results";
import { AdaptivePanel } from "./AdaptivePanel";
import { BudgetMatrix } from "./BudgetMatrix";
import { BudgetChoice } from "./BudgetChoice";
import { CoverageBar } from "./CoverageBar";
import { Exercises } from "./Exercises";
import { ModelCompare } from "./ModelCompare";
import { VoteExplorer } from "./VoteExplorer";
import type {
  AdaptiveReport,
  CompareRun,
  Lesson,
  LessonDetail,
  ResultsSummary,
  RunSnapshot,
} from "@/lib/types";

/**
 * The concept, built one act at a time from a real run.
 *
 * Two decisions drive this layout. First, acts are gated: you cannot scroll
 * ahead to the answer, because a reader who sees the result before committing to
 * a prediction reliably concludes "obviously" and learns nothing. Second, every
 * example is chosen from the run's own data by backend/app/lesson.py, so the
 * lesson keeps telling the truth on a run it has never seen, and says so when
 * the run does not contain the example it wanted.
 */

function Histogram({ detail }: { detail: LessonDetail }) {
  const total = detail.histogram.reduce((sum, bar) => sum + bar.count, 0) || 1;
  return (
    <div>
      <div className="hist">
        {detail.histogram.map((bar, i) => (
          <div className="hist-row" key={i} data-correct={bar.correct}>
            <span className="hist-val">{bar.value === null ? "unparsed" : bar.value}</span>
            <span className="hist-track">
              <span className="hist-bar" style={{ width: `${(bar.count / total) * 100}%` }} />
            </span>
            <span className="hist-count">
              {bar.count} of {total}
            </span>
          </div>
        ))}
      </div>
      <div className="hist-note">
        gold answer {detail.gold} · {detail.distinct_answers} distinct answer
        {detail.distinct_answers === 1 ? "" : "s"} across {detail.sample_count} independent samples
      </div>
    </div>
  );
}

function RevisionChain({ detail }: { detail: LessonDetail }) {
  return (
    <div className="chain">
      {detail.sequential.map((round, i) => (
        <span key={round.round} style={{ display: "contents" }}>
          {i > 0 && <span className="chain-arrow">→</span>}
          <span className="chain-step" data-correct={round.correct}>
            K{round.round}: {round.answer ?? "n/a"}
          </span>
        </span>
      ))}
    </div>
  );
}

// A response cut off at the token cap has no final line, so the grader took the
// last number it had written. Saying so wherever such an answer is shown keeps
// "ran out of room" from being read as "reasoned its way to a wrong answer".
function CutOffNote({ detail }: { detail: LessonDetail }) {
  return (
    <div className="callout" data-tone="warn" style={{ marginTop: 12 }}>
      <div className="callout-title">this answer was cut off, not finished</div>
      The response hit the {detail.token_cap}-token limit before writing its final line, so the
      grader took the last number in the partial text. Treat it as unfinished rather than as a
      wrong solution. {detail.samples_at_cap} of {detail.sample_count} of the independent samples
      below were cut off the same way.
    </div>
  );
}

// The rerun that separates finishing an answer from correcting one, shown where
// the run has it (tools/truncation_control.py).
function ControlResult({ control }: { control: NonNullable<Lesson["truncation_control"]> }) {
  return (
    <div className="callout" data-tone="info" style={{ margin: "14px 0" }}>
      <div className="callout-title">so we ran the control</div>
      The same {control.n} hard questions, rerun with a {control.long_cap}-token limit (
      {control.calls} calls on {control.host}, {control.date}, separate from the original run;{" "}
      <span className="mono">tools/truncation_control.py</span>).
      {control.short_host && (
        <> The &ldquo;just continue&rdquo; column ran separately on {control.short_host}, from a
        fresh 512-token answer on that host.</>
      )} One plain
      answer now finishes {control.one_shot_complete} of {control.n} times and gets{" "}
      {control.one_shot_correct} right: those questions were long, not hard.
      <table className="compare-table" style={{ marginTop: 8 }}>
        <thead>
          <tr>
            <th>budget</th>
            <th>parallel @{control.long_cap}</th>
            <th>sequential @{control.long_cap}</th>
            <th>&ldquo;just continue&rdquo; @{control.short_cap}</th>
          </tr>
        </thead>
        <tbody>
          {control.by_budget.map((r) => (
            <tr key={r.budget}>
              <td className="num">B={r.budget}</td>
              <td className="num">{r.parallel}/{control.n}</td>
              <td className="num">{r.sequential}/{control.n}</td>
              <td className="num">
                {r.continue_short === null ? "not run" : `${r.continue_short}/${control.n}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p style={{ marginTop: 8, marginBottom: 0 }}>
        <strong>
          With room to finish, the two strategies tie, and revision changed its answer on{" "}
          {control.revision_changed} of {control.n} questions.
        </strong>{" "}
        {control.by_budget.some((r) => r.continue_short !== null) ? (
          <>
            A prompt that only says &ldquo;continue&rdquo;, with no request to check anything,
            recovers as many answers at the original limit as revision did. The earlier revision
            advantage was the model finishing answers it had run out of room for.
          </>
        ) : (
          <>
            The &ldquo;just continue&rdquo; arm could not be completed on this host (it was
            overloaded), but the tie at {control.long_cap} tokens already shows the earlier revision
            advantage does not survive giving each answer room to finish.
          </>
        )}
      </p>
    </div>
  );
}

function Act({
  n,
  title,
  children,
  done,
}: {
  n: number;
  title: string;
  children: React.ReactNode;
  done?: boolean;
}) {
  return (
    <section className="act" data-done={done}>
      <span className="act-num">{n}</span>
      <h3 className="act-title">{title}</h3>
      <div className="act-body">{children}</div>
    </section>
  );
}

const PREDICTIONS = [
  {
    id: "parallel",
    label: "Ask it 16 more times, take the most common answer",
    sub: "If the mistake was a slip, most of the 16 should land on the right answer and out-vote it.",
  },
  {
    id: "sequential",
    label: "Ask it to check its own work, three times over",
    sub: "If the mistake was in the method, it needs to notice and fix it. Re-rolling would just repeat it.",
  },
  {
    id: "neither",
    label: "Neither. It will just repeat the same mistake",
    sub: "If the model is confidently wrong, more of the same model may not help at all.",
  },
] as const;

export function LearnMode({
  lesson,
  snapshot,
  compare,
  adaptiveReport,
  summary,
  theme,
  onGoToLab,
}: {
  lesson: Lesson;
  snapshot: RunSnapshot | null;
  compare: CompareRun[];
  adaptiveReport: AdaptiveReport | null;
  summary: ResultsSummary | null;
  theme: string;
  onGoToLab: () => void;
}) {
  const [act, setAct] = useState(1);
  const [prediction, setPrediction] = useState<string | null>(null);

  // Remember the prediction so a refresh mid-lesson does not silently hand the
  // reader the reveal without the commitment that makes it worth anything.
  useEffect(() => {
    try {
      const stored = localStorage.getItem("ttc-prediction");
      if (stored) setPrediction(stored);
    } catch {
      /* storage can be blocked; the lesson works without it */
    }
  }, []);

  const hero = lesson.hero;
  const counter = lesson.counter;
  const avail = lesson.availability;
  const behaviour = lesson.revision_behaviour;
  const coverage = lesson.coverage;
  const escapee = lesson.escapee;
  const verifier = lesson.verifier;
  const variants = lesson.revision_variants;

  if (!hero) {
    return (
      <div className="lesson">
        <div className="takeaway">
          <div className="takeaway-head">no lesson available from this run</div>
          <p>
            This run has no question the model got wrong on its first try, so there is nothing for
            either strategy to fix. Run a larger question count, or pick a different seed.
          </p>
        </div>
      </div>
    );
  }

  // What actually happened on the hero question, in the reader's terms.
  const voteWon = hero.vote.correct === true;
  const revisionWon = hero.sequential_correct === true;
  const truth = voteWon && !revisionWon ? "parallel" : revisionWon && !voteWon ? "sequential" : voteWon && revisionWon ? "both" : "neither";
  const predictionRight =
    prediction === truth || (prediction === "neither" && truth === "neither");

  return (
    <div className="lesson">
      <Act n={1} title="Start with one question the model gets wrong" done={act > 1}>
        <p>
          This is a real grade-school maths problem from GSM8K, and a real answer from{" "}
          <span className="mono">{lesson.config.model}</span>. One question, one attempt, nothing
          clever:
        </p>
        <div className="problem">{hero.question}</div>
        <div className="answer-line">
          <span className="dim mono" style={{ fontSize: 11 }}>
            model answered
          </span>
          <span className="answer-big" data-correct={hero.baseline.correct}>
            {hero.baseline.answer ?? "n/a"}
          </span>
          <span className="dim mono" style={{ fontSize: 11 }}>
            correct answer is {hero.gold} · {hero.baseline.tokens} tokens
          </span>
        </div>
        {hero.baseline_cut_off && <CutOffNote detail={hero} />}
        <p style={{ marginTop: 12 }}>
          It&apos;s wrong. The model is fixed. You cannot retrain it, and you cannot make it
          bigger. <strong>But you can let it spend more compute on this one question.</strong> That
          is what &ldquo;test-time compute&rdquo; means: not a better model, just more thinking at
          the moment of answering.
        </p>
        {act === 1 && (
          <div className="act-next">
            <button className="primary" onClick={() => setAct(2)}>
              So how should it spend that?
            </button>
          </div>
        )}
      </Act>

      {act >= 2 && (
        <Act n={2} title="There are two ways to spend it" done={act > 2}>
          <div className="versus">
            <div className="strategy" data-arm="par">
              <h4 className="strategy-name">Parallel: go wide</h4>
              <p className="strategy-how">
                Ask the same question {lesson.config.parallel_n} separate times, each starting fresh
                and allowed to vary. Then take whichever answer came up most often.
              </p>
              <div className="strategy-outcome dim">a vote among {lesson.config.parallel_n} strangers</div>
            </div>
            <div className="strategy" data-arm="seq">
              <h4 className="strategy-name">Sequential: go deep</h4>
              <p className="strategy-how">
                Keep the one conversation. Show the model its own answer and ask it to check for
                mistakes. Repeat {lesson.config.sequential_rounds - 1} times, each round seeing the
                last.
              </p>
              <div className="strategy-outcome dim">one person, marking their own work</div>
            </div>
          </div>
          <p>
            Both cost real compute, and <strong>they don&apos;t cost the same</strong>. Measured in
            tokens, the unit you actually pay for, on this run&apos;s{" "}
            {lesson.budget?.subset.toLowerCase()} questions:
          </p>
          {lesson.budget && (
            <div className="budget">
              {[
                { arm: "one", name: "1 plain answer", tokens: lesson.budget.one_answer_tokens },
                { arm: "seq", name: `revise ${lesson.config.sequential_rounds - 1}×`, tokens: lesson.budget.sequential_tokens },
                { arm: "par", name: `${lesson.config.parallel_n} samples + vote`, tokens: lesson.budget.parallel_tokens },
              ].map((row) => (
                <div className="budget-row" key={row.arm}>
                  <span className="budget-name">{row.name}</span>
                  <span className="budget-track">
                    <span
                      className="budget-bar"
                      data-arm={row.arm}
                      style={{ width: `${(row.tokens / lesson.budget!.parallel_tokens) * 100}%` }}
                    />
                  </span>
                  <span className="budget-val">{num(row.tokens)} tok</span>
                </div>
              ))}
            </div>
          )}
          <p style={{ marginTop: 12 }}>
            Going wide costs about{" "}
            <strong>{lesson.budget ? lesson.budget.parallel_equivalent_answers.toFixed(1) : "n/a"}×</strong>{" "}
            what one plain answer costs. Going deep costs about{" "}
            <strong>{lesson.budget ? lesson.budget.sequential_equivalent_answers.toFixed(1) : "n/a"}×</strong>
            . So the question is not just which one is better, it is{" "}
            <strong>which is better per token</strong>.
          </p>
          <p className="dim" style={{ fontSize: 13 }}>
            These bars count generated (completion) tokens only. Each revision round also resends
            the whole conversation so far as input, which parallel samples never do, so the real
            cost of going deep is higher than its bar shows.
          </p>
          {act === 2 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(3)}>
                Got it, let me guess what happens
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 3 && (
        <Act n={3} title="Before you look: what fixes this question?" done={act > 3}>
          <p>
            Commit to one. Guessing first is what makes the answer mean something.
            if you read the result cold, everything looks obvious in hindsight.
          </p>
          <div className="predict">
            {PREDICTIONS.map((option) => (
              <button
                key={option.id}
                className="predict-option"
                data-chosen={prediction === option.id}
                data-outcome={
                  act > 3 && prediction === option.id ? (predictionRight ? "right" : "wrong") : undefined
                }
                disabled={act > 3}
                onClick={() => {
                  setPrediction(option.id);
                  try {
                    localStorage.setItem("ttc-prediction", option.id);
                  } catch {
                    /* storage blocked; the lesson still works */
                  }
                  setAct(4);
                }}
              >
                <span className="predict-label">{option.label}</span>
                <span className="predict-sub">{option.sub}</span>
              </button>
            ))}
          </div>
        </Act>
      )}

      {act >= 4 && (
        <Act n={4} title="What actually happened" done={act > 4}>
          <p>
            Here are all {hero.sample_count} independent answers to that question, grouped. This is
            the shape of what the model believes:
          </p>
          <Histogram detail={hero} />
          <div className="versus" style={{ marginTop: 16 }}>
            <div className="strategy" data-arm="par">
              <h4 className="strategy-name">Parallel</h4>
              <p className="strategy-how">The vote landed on {hero.vote.answer ?? "n/a"}.</p>
              <div className="strategy-outcome">
                <Chip tone={voteWon ? "ok" : "bad"}>{voteWon ? "correct" : "wrong"}</Chip>{" "}
                <span className="dim">{num(hero.vote.tokens)} tokens</span>
              </div>
            </div>
            <div className="strategy" data-arm="seq">
              <h4 className="strategy-name">Sequential</h4>
              <p className="strategy-how">Each round re-reads the last and revises.</p>
              <RevisionChain detail={hero} />
              <div className="strategy-outcome" style={{ marginTop: 8 }}>
                <Chip tone={revisionWon ? "ok" : "bad"}>{revisionWon ? "correct" : "wrong"}</Chip>{" "}
                <span className="dim">{num(hero.sequential_tokens)} tokens</span>
              </div>
            </div>
          </div>

          {prediction && (
            <div className="verdict" data-outcome={predictionRight ? "right" : "wrong"} style={{ marginTop: 14 }}>
              <div className="verdict-head">
                you predicted: {PREDICTIONS.find((p) => p.id === prediction)?.label.toLowerCase()}
              </div>
              {predictionRight ? (
                <>That&apos;s what happened here. </>
              ) : (
                <>Not what happened here. </>
              )}
              {truth === "parallel" && (
                <>
                  The vote fixed it and revision did not. Look at why: the model&apos;s{" "}
                  <em>first</em> answer was wrong, but{" "}
                  {hero.histogram[0]?.count} of {hero.sample_count} of its independent attempts were
                  right. The knowledge was there. The greedy first attempt just happened to land
                  badly, and voting averaged that noise away.{" "}
                  {new Set(hero.sequential.map((r) => r.answer)).size === 1
                    ? "Revision, meanwhile, repeated its first answer every round: it never noticed the error."
                    : "Revision, meanwhile, changed its answer but never reached the right one."}
                </>
              )}
              {truth === "sequential" &&
                (hero.baseline_cut_off ? (
                  <>
                    Revision reached the right answer and the vote did not. But the first answer
                    was cut off, and every revision round gets a fresh {hero.token_cap}-token
                    budget, so revision may simply have <em>finished</em> the solution rather than
                    corrected it.{" "}
                    {lesson.truncation_control
                      ? "Act 9 shows the control that tells those apart."
                      : "These runs cannot tell those apart."}
                  </>
                ) : (
                  <>
                    Revision fixed it and the vote did not. The model had to notice a specific
                    error and change its method, which re-sampling the same flawed approach cannot
                    do.
                  </>
                ))}
              {truth === "both" && <>Both strategies fixed it, at very different token costs.</>}
              {truth === "neither" && (
                <>Neither fixed it. More compute on a model that is confidently wrong buys nothing.</>
              )}
            </div>
          )}

          {act === 4 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(5)}>
                Let me try it myself
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 5 && (
        <Act n={5} title="Turn the dial yourself" done={act > 5}>
          <p>
            Drag the sliders. Every position is a <strong>real result</strong>, not an estimate.
            The experiment took its four checkpoints as prefixes of one pool of{" "}
            {lesson.config.parallel_n} samples, so re-taking the vote over the first N is exactly
            what the backend did. Nothing here calls the API.
          </p>
          <VoteExplorer detail={hero} config={lesson.config} />
          <p style={{ marginTop: 12 }}>
            Watch the token counter as you push N right. Voting more costs linearly; being right
            does not improve linearly. That gap is the entire subject of the paper.
          </p>
          {act === 5 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(6)}>
                So is voting just better?
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 6 && counter && (
        <Act n={6} title="No, and this is the part that matters" done={act > 6}>
          <p>Same run, different question. The model got this one wrong too:</p>
          <div className="problem">{counter.question}</div>
          {counter.baseline_cut_off && <CutOffNote detail={counter} />}
          <p style={{ marginTop: 12 }}>
            Now look at what its {counter.sample_count} independent attempts said:
          </p>
          <Histogram detail={counter} />
          {avail.counter_is_unanimous ? (
            <div className="takeaway" style={{ marginTop: 14 }}>
              <div className="takeaway-head">the whole concept, in one picture</div>
              <p>
                <strong>Every single sample gave the same wrong answer.</strong> There is nothing to
                out-vote. More samples <em>might</em> eventually include the right answer, but to
                change the vote it would have to come up more often than an answer the model gave{" "}
                {counter.sample_count} times out of {counter.sample_count}.
              </p>
              <p>
                Voting fixes <strong>noise</strong>, meaning the model knows the answer but
                sometimes slips. It cannot fix <strong>belief</strong>, where the model reads or
                solves the problem the same wrong way every time.
              </p>
            </div>
          ) : (
            <div className="takeaway" style={{ marginTop: 14 }}>
              <div className="takeaway-head">what this shows</div>
              <p>
                The samples disagreed with each other and the vote still missed. Voting only helps
                when the correct answer is the <em>most common</em> one. Being present is not
                enough.
              </p>
            </div>
          )}

          <p style={{ marginTop: 18 }}>
            That points at the number that governs this whole strategy.{" "}
            <strong>Ask not what the vote chose, but whether the right answer was ever on the
            ballot.</strong> Across all {coverage.hard} questions the model got wrong:
          </p>
          <CoverageBar coverage={coverage} />
          <p style={{ marginTop: 14 }}>
            Read the red segment as a wall <em>for this pool</em>. On those{" "}
            {coverage.hard - coverage.covered} questions the model never once produced the right
            answer in these {lesson.config.parallel_n} tries, so no rule that picks from these{" "}
            {lesson.config.parallel_n} can find it. Not majority vote, not best-of-N, not a trained
            verifier.{" "}
            <strong>Everything that picks from a fixed pool is capped by that pool&apos;s coverage.</strong>
          </p>
          <p>
            Keep three numbers apart. <em>Fixed-pool coverage</em> is the bar above.{" "}
            <em>Coverage as N grows</em> is different: drawing more samples can add the right
            answer whenever the model produces it with any probability at all, so the wall moves as
            N rises.{" "}
            <em>Majority-vote accuracy</em> is a third thing: a right answer that appears once in a
            thousand samples is covered but will still lose the vote. More samples raise the
            ceiling; they do not guarantee the vote reaches it.
          </p>
          {lesson.truncation.hard_samples_at_cap > 0 && (
            <p className="dim" style={{ fontSize: 13 }}>
              On this run {lesson.truncation.hard_samples_at_cap} of {lesson.truncation.hard_samples}{" "}
              samples on these questions hit the {lesson.truncation.token_cap}-token limit before
              finishing. A cut-off sample counts as an attempt that missed, so part of the red
              segment may be &ldquo;ran out of room&rdquo; rather than &ldquo;never found it&rdquo;.
            </p>
          )}
          {coverage.left_on_table > 0 && (
            <p>
              The amber segment is different. On those {coverage.left_on_table} the right answer{" "}
              <em>was</em> in the pool and lost the vote, which is accuracy left on the table by
              counting rather than choosing. A judge that reads the candidates instead of tallying
              them could recover it, and that is exactly what best-of-N with a verifier does in the
              literature.
            </p>
          )}

          {verifier && verifier.totals.choosable > 0 && (
            <div className="verifier-box">
              <div className="takeaway-head">so we built that judge and measured it</div>
              <p>
                Same pool of samples, one extra call per question: show the model the candidate
                answers and ask it to pick, instead of counting which is most common
                (<span className="mono">tools/verifier_arm.py</span>).
              </p>
              <div className="stat-row" style={{ margin: "10px 0" }}>
                <div className="stat">
                  <span className="stat-value">
                    {verifier.totals.covered}/{verifier.totals.hard}
                  </span>
                  <span className="stat-label">ceiling: answer was in the pool</span>
                </div>
                <div className="stat">
                  <span className="stat-value">
                    {verifier.totals.vote}/{verifier.totals.hard}
                  </span>
                  <span className="stat-label">majority vote captured</span>
                </div>
                <div className="stat">
                  <span className="stat-value">
                    {verifier.totals.verifier}/{verifier.totals.hard}
                  </span>
                  <span className="stat-label">judge captured</span>
                </div>
              </div>
              <p style={{ marginBottom: 0 }}>
                {verifier.totals.verifier > verifier.totals.vote ? (
                  <>
                    Choosing beat counting by{" "}
                    <strong>{verifier.totals.verifier - verifier.totals.vote}</strong> question
                    {verifier.totals.verifier - verifier.totals.vote === 1 ? "" : "s"}, for{" "}
                    {verifier.totals.extra_calls} extra calls against the{" "}
                    {verifier.totals.hard * lesson.config.parallel_n} the pool already cost. The
                    model could recognise the right answer in cases where it could not reliably
                    produce it, which is the property every verifier-based method is built on.
                  </>
                ) : verifier.totals.verifier === verifier.totals.vote ? (
                  <>
                    The judge matched the vote exactly, neither gaining nor losing. On this run
                    there was nothing for a smarter selection rule to recover: counting was already
                    extracting whatever the pool contained.
                  </>
                ) : (
                  <>
                    The judge did <strong>worse</strong> than simply counting, by{" "}
                    {verifier.totals.vote - verifier.totals.verifier} question
                    {verifier.totals.vote - verifier.totals.verifier === 1 ? "" : "s"}. Worth
                    sitting with: the same model that cannot tell its own answer is wrong also
                    cannot reliably tell which of several answers is right, and frequency across
                    independent samples turns out to be the better signal.
                  </>
                )}
              </p>
            </div>
          )}

          {escapee ? (
            <>
              <p style={{ marginTop: 16 }}>
                Now the reason any of this matters. Revision is <strong>not</strong> capped by that
                bar, because it writes a new answer instead of picking an old one. Here is a
                question from this run where it proved it:
              </p>
              <div className="problem">{escapee.question}</div>
              <div className="escape">
                <div className="escape-side">
                  <div className="qblock-title">all {escapee.sample_count} samples said</div>
                  <Histogram detail={escapee} />
                  <div className="escape-verdict" data-ok="false">
                    correct answer {escapee.gold} appeared 0 times
                    {escapee.samples_at_cap > 0 &&
                      ` · ${escapee.samples_at_cap} of ${escapee.sample_count} cut off`}
                  </div>
                </div>
                <div className="escape-side">
                  <div className="qblock-title">revision, same question</div>
                  <RevisionChain detail={escapee} />
                  <div className="escape-verdict" data-ok="true">
                    reached {escapee.gold} by K={escapee.sequential.findIndex((r) => r.correct) + 1}
                  </div>
                </div>
              </div>
              {escapee.baseline_cut_off && (
                <div className="callout" data-tone="warn" style={{ marginTop: 14 }}>
                  <div className="callout-title">read this one carefully</div>
                  The first answer in that chain was cut off at the {escapee.token_cap}-token limit,
                  and {escapee.samples_at_cap} of the {escapee.sample_count} samples were too. Each
                  revision round gets a fresh {escapee.token_cap} tokens, so the chain had room to
                  finish a solution that no single sample did. That is consistent with revision
                  finding a new answer, and equally consistent with it simply completing one.{" "}
                  {lesson.truncation_control
                    ? "The control in act 9 settles it: given more tokens, one plain answer gets most of these right, and “just continue” rescues as many as revision did."
                    : "A control that gives one-shot answers more tokens, or asks the model only to continue, would be needed to tell them apart, and these runs do not include one."}
                </div>
              )}
              <div className="takeaway" style={{ marginTop: 14 }}>
                <div className="takeaway-head">the mechanism, and its limits here</div>
                <p>
                  Sixteen independent attempts never proposed {escapee.gold}. Revision got there
                  anyway.{" "}
                  <strong>
                    A rule that selects from a fixed pool can only choose among answers that pool
                    contains. Revision writes new text, so it is not bounded by the pool.
                  </strong>
                </p>
                <p>
                  So the two strategies are not two speeds of the same thing. They fail in different
                  places. Voting is bounded by what the model is likely to say, and revision is
                  bounded by whether it can tell that what it said was wrong. Which one you want
                  depends on which of those two walls you are standing in front of.
                </p>
              </div>
            </>
          ) : (
            <p style={{ marginTop: 16 }}>
              Sequential revision is the one strategy not capped by that bar, because it writes a
              new answer rather than picking an existing one. In this particular run it never
              actually used that freedom to reach a right answer the samples had missed, which the
              next act is about.
            </p>
          )}

          {lesson.label_error?.label_error && (
            <details className="fold" style={{ marginTop: 16 }}>
              <summary>a different kind of &ldquo;wrong&rdquo;: when the answer key is the mistake</summary>
              <div style={{ marginTop: 8 }}>
                <div className="problem">{lesson.label_error.question}</div>
                <p style={{ marginTop: 10 }}>
                  All {lesson.label_error.sample_count} samples answered{" "}
                  <strong>{lesson.label_error.label_error.correct}</strong>. The dataset says{" "}
                  {lesson.label_error.label_error.dataset_label}. Work it out by hand and{" "}
                  {lesson.label_error.label_error.correct} is right: the reference solution contains
                  a slip (GSM8K test row {lesson.label_error.gsm8k_index}; see{" "}
                  <span className="mono">KNOWN_LABEL_ERRORS</span> in{" "}
                  <span className="mono">backend/ttc_core.py</span>).
                </p>
                <p className="dim" style={{ fontSize: 13 }}>
                  The tables still grade against the dataset label, so this question counts as wrong
                  for every strategy and every model. That is why this page does not use it as an
                  example of a model error: unanimous agreement against the key is sometimes a sign
                  the key is wrong. Benchmark labels are measurements too, and they have errors.
                </p>
              </div>
            </details>
          )}

          {act === 6 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(7)}>
                {escapee ? "So why did revision mostly fail?" : "But why did revision never work?"}
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 7 && (
        <Act n={7} title="Why revision did almost nothing" done={act > 7}>
          <p>
            It is tempting to read that as &ldquo;revision is bad at fixing mistakes.&rdquo; Split
            the questions by whether the model was <em>already right</em> and it says something
            more specific:
          </p>
          <div className="stat-row">
            <div className="stat">
              <span className="stat-value">
                {behaviour.when_right.unchanged}/{behaviour.when_right.n}
              </span>
              <span className="stat-label">when it was right, held its answer</span>
            </div>
            <div className="stat">
              <span className="stat-value">
                {behaviour.when_right.damaged}/{behaviour.when_right.n}
              </span>
              <span className="stat-label">when it was right, revised into a wrong answer</span>
            </div>
            <div className="stat">
              <span className="stat-value">
                {behaviour.when_wrong.changed}/{behaviour.when_wrong.n}
              </span>
              <span className="stat-label">when it was wrong, changed its answer</span>
            </div>
            <div className="stat">
              <span className="stat-value">
                {behaviour.when_wrong.rescued}/{behaviour.when_wrong.n}
              </span>
              <span className="stat-label">changed it to the correct answer</span>
            </div>
          </div>
          <p style={{ marginTop: 13 }}>
            When the model was already right it usually held firm, but not always
            {behaviour.when_right.damaged > 0 && (
              <>
                : on {behaviour.when_right.damaged} question
                {behaviour.when_right.damaged === 1 ? "" : "s"} it revised a correct answer into a
                wrong one
              </>
            )}
            . When it was wrong it often did not move at all, and when it did move it usually moved
            to another wrong answer.{" "}
            <strong>
              Revision is not mainly failing to correct. It cannot tell whether it needs
              correcting.
            </strong>
          </p>
          <p>
            That is the missing piece. Voting works because agreement among independent samples is
            itself a weak signal of correctness. The model does not have to know it was wrong for
            the vote to fix it. Revision has no such signal. It has to <em>decide</em> to change,
            and deciding requires knowing you were wrong, which is the very thing the model cannot
            do here.
          </p>
          <p>
            So the honest headline is not &ldquo;sequential scaling loses.&rdquo; It is{" "}
            <strong>this naive form of it has no error signal</strong>. Snell et al. did not use a
            stock model and a &ldquo;check your work&rdquo; prompt: they used a model fine-tuned to
            revise <em>and</em> a separate verifier to judge which revision to keep. The verifier is
            the part supplying the signal, and it is exactly the part missing here.
          </p>

          {variants && (
            <details className="fold" open style={{ marginTop: 12 }}>
              <summary>
                so we tried to fix it with prompting, and{" "}
                {variants.helped ? "one of them worked" : "none of them worked"}
              </summary>
              <div style={{ marginTop: 8 }}>
                <p>
                  Three plausible culprits, each tested on the same {variants.n} hard questions,
                  continuing the same baseline conversations, changing one factor at a time
                  (<span className="mono">tools/revision_diagnostic.py</span>):
                </p>
                <div className="compare" style={{ marginTop: 10 }}>
                  <table className="compare-table">
                    <thead>
                      <tr>
                        <th>revision prompt</th>
                        <th>changed its answer</th>
                        <th>ended correct</th>
                      </tr>
                    </thead>
                    <tbody>
                      {variants.variants.map((v) => (
                        <tr
                          key={v.name}
                          className={v.name === variants.best_name && variants.helped ? "compare-key-row" : undefined}
                        >
                          <td>
                            <span className="mono">{v.name}</span>
                            <span className="dim" style={{ display: "block", fontSize: 12 }}>
                              {v.label}
                            </span>
                          </td>
                          <td className="num">
                            {v.changed}/{v.n}
                          </td>
                          <td className="num">
                            {v.rescued}/{v.n}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="compare-verdict">
                    {variants.verdict === "helped" && (
                      <>
                        <strong>
                          The &ldquo;{variants.best_name}&rdquo; prompt beat the control,{" "}
                          {variants.control_rescued}/{variants.n} to {variants.best_rescued}/
                          {variants.n}.
                        </strong>{" "}
                        {variants.best_name === "no_exit" ? (
                          <>
                            The notebook&apos;s wording permits{" "}
                            <em>&ldquo;if it&apos;s already correct, briefly confirm why&rdquo;</em>,
                            and this model takes that option constantly: its control chain moved on
                            only {variants.control_changed} of {variants.n} questions. Forbid
                            confirming, demand a fresh derivation, and it starts genuinely
                            re-solving. So for a model in this state the bottleneck was never
                            exploration or self-flattery. The prompt offered a cheap way out and the
                            model took it.
                          </>
                        ) : (
                          <>Which is worth knowing, though it is one intervention on a small subset.</>
                        )}
                      </>
                    )}
                    {variants.verdict === "noise" && (
                      <>
                        <strong>
                          Nothing beat the control by more than one question ({variants.control_rescued}
                          /{variants.n} against the best variant&apos;s {variants.best_rescued}/
                          {variants.n}).
                        </strong>{" "}
                        On a subset this size that is noise, not a result. This model&apos;s control
                        chain already changed its answer on {variants.control_changed} of{" "}
                        {variants.n} questions, so unlike a model that simply refuses to revise,
                        there was no obvious slack for a prompt to take up.
                      </>
                    )}
                    {variants.verdict === "hurt" && (
                      <>
                        <strong>
                          Every intervention did worse than leaving the prompt alone.
                        </strong>{" "}
                        The control rescued {variants.control_rescued}/{variants.n}; the best
                        variant managed {variants.best_rescued}/{variants.n}.
                      </>
                    )}
                    {variants.harmful.length > 0 && (
                      <>
                        {" "}
                        Worth reading the losers as carefully as the winner:{" "}
                        {variants.harmful.map((h, i) => (
                          <span key={h.name}>
                            {i > 0 && ", "}
                            <span className="mono">{h.name}</span> fell to {h.rescued}/{variants.n}
                          </span>
                        ))}
                        . The adversarial framing asserts that the solution contains an error, and
                        when that premise is false on a question the model was close to getting
                        right, it goes looking for a mistake until it manufactures one. A prompt
                        that lies to the model to make it try harder will happily talk it out of a
                        correct answer.
                      </>
                    )}
                  </div>
                </div>
                <p className="dim" style={{ fontSize: 13, marginTop: 10 }}>
                  {variants.n} hard questions, so one question is about{" "}
                  {Math.round(100 / Math.max(1, variants.n))} points. Suggestive, not settled.
                </p>
              </div>
            </details>
          )}

          {compare.length > 1 && (
            <>
              <p style={{ marginTop: 14 }}>
                Is that a fact about revision, or a fact about this model? The only way to tell is
                to hold the questions fixed and change the model, using the same{" "}
                {lesson.counts.questions} questions, same prompts:
              </p>
              <ModelCompare runs={compare} />

            </>
          )}

          {act === 7 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(8)}>
                Show me the whole run
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 8 && (
        <Act n={8} title="Two questions prove nothing. Here is the whole run" done>
          <p>
            Same experiment on all {lesson.counts.questions} questions. Every question got one plain
            answer first. <strong>Whatever the model got right became &ldquo;easy&rdquo; and
            whatever it got wrong became &ldquo;hard.&rdquo;</strong> The model sorts its own
            questions; nobody labelled them.
          </p>
          <p>
            Then both strategies ran on all of them. Accuracy goes up the side, <strong>tokens
            spent goes along the bottom</strong>, so a point further right cost more. A strategy is
            winning when its line is higher <em>and</em> further left.
          </p>
          {snapshot && (
            <div style={{ margin: "14px 0" }}>
              <Results snapshot={snapshot} theme={theme} />
            </div>
          )}
          <p>
            But hold that chart at arm&apos;s length for a moment, because it is comparing N=16 with
            K=4. That is sixteen model calls against four, and the wide arm is being handed four
            times the budget.
          </p>
          {act === 8 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(9)}>
                Then show me a fair fight
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 9 && summary && (
        <Act n={9} title="The real question: where should a fixed budget go?" done={act > 9}>
          <p>
            Give both strategies exactly <strong>B model calls</strong> and let them spend it how
            they like. Parallel draws B samples and votes. Sequential revises B times. Now each
            column is a fair fight.
          </p>

          <div className="callout" data-tone="info" style={{ margin: "12px 0 14px" }}>
            <div className="callout-title">first, how to read these numbers</div>
            The evaluation set is finite, so a measured accuracy is an <em>estimate</em> of an
            underlying rate, not a property of the strategy. Every cell below shows its numerator
            and denominator and a 95% Wilson interval: the range of underlying accuracies that would
            plausibly produce what we observed. Wilson rather than the usual normal approximation
            because these samples are small and the rates run near 0 and 1, where the normal
            approximation produces intervals below 0% or above 100%.{" "}
            <strong>
              An interval describes one estimate. It is not a test of whether two strategies differ.
            </strong>{" "}
            Both strategies were scored on the <em>same</em> questions, so the right comparison is
            paired: count the questions where only one of them was right.
          </div>

          <BudgetMatrix rows={summary.matched_budget} model={lesson.config.model} theme={theme} />

          {(() => {
            const diag = summary.diagnostics?.[lesson.config.model];
            if (!diag) return null;
            return (
              <div className="callout" data-tone="info" style={{ margin: "14px 0" }}>
                <div className="callout-title">the paired view, same questions</div>
                <table className="compare-table" style={{ marginTop: 6 }}>
                  <thead>
                    <tr>
                      <th>budget</th>
                      <th>only parallel right</th>
                      <th>only sequential right</th>
                      <th>exact McNemar p</th>
                    </tr>
                  </thead>
                  <tbody>
                    {diag.paired_hard.map((r) => (
                      <tr key={r.budget}>
                        <td className="num">B={r.budget}</td>
                        <td className="num">{r.parallel_only}</td>
                        <td className="num">{r.sequential_only}</td>
                        <td className="num">
                          {r.p.toFixed(3)}
                          <span className="dim"> ({r.p_range[0].toFixed(3)}–{r.p_range[1].toFixed(3)} across orderings)</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p style={{ marginTop: 8, marginBottom: 0 }}>
                  Only the discordant questions carry evidence about which strategy is better. Two
                  marginal intervals can overlap while the paired test still finds a difference, and
                  the reverse. Five budgets also means five tests, so a single p near 0.05 is weak
                  evidence on its own.
                </p>
              </div>
            );
          })()}

          {lesson.truncation.cut_off > 0 && (
            <div className="callout" data-tone="warn" style={{ margin: "14px 0" }}>
              <div className="callout-title">what &ldquo;hard&rdquo; means on this run</div>
              {lesson.truncation.cut_off} of the {lesson.truncation.hard} hard questions are there
              because the first answer was cut off at the {lesson.truncation.token_cap}-token limit,
              not because the model finished a wrong solution. Revision rounds get fresh tokens, and{" "}
              {lesson.truncation.rescued_from_cut_off} of the {lesson.truncation.revision_rescued}{" "}
              questions revision rescued started from a cut-off answer.{" "}
              {lesson.truncation.cut_off * 2 > lesson.truncation.hard ? (
                <strong>
                  On this model the sequential column mostly measures finishing an answer that ran
                  out of room, not correcting a wrong one
                  {lesson.truncation_control ? "." : ", and these runs include no control that separates the two."}
                </strong>
              ) : (
                <>Most of this model&apos;s hard questions are finished wrong answers, so it is the
                cleaner test of revision.</>
              )}
            </div>
          )}
          {lesson.truncation_control && <ControlResult control={lesson.truncation_control} />}

          <p style={{ marginTop: 14 }}>
            This is the shift that makes test-time compute a subject rather than a trick.{" "}
            <strong>
              Inference compute is a budget, and the interesting question is not whether to spend
              more of it but where to put it.
            </strong>{" "}
            Read the point estimates, the intervals and the paired counts together before saying one
            strategy is better, and remember that equal calls are not equal cost: revision resends a
            growing conversation as input on every round.
          </p>

          <div className="takeaway" style={{ marginTop: 4 }}>
            <div className="takeaway-head">a lesson hiding inside the experiment</div>
            <p>
              Look at the &ldquo;across sample orderings&rdquo; row. Majority vote over{" "}
              &ldquo;the first 4 of 16&rdquo; depends on <em>which</em> 4, and the recorded order is
              one arbitrary draw. Re-taking the same vote over five permutations of the identical
              pool moves the result by twenty points or more at small budgets. At B=16 every sample
              is used, so the spread shrinks, but it does not always vanish: majority vote breaks
              ties by order, and a question whose 16 samples split evenly
              {summary.diagnostics?.[lesson.config.model]?.ties_hard.tied_at_16
                ? ` (${summary.diagnostics[lesson.config.model].ties_hard.tied_at_16} of the hard questions here)`
                : ""}{" "}
              can still go either way.
            </p>
            <p>
              Be precise about what those five &ldquo;seeds&rdquo; are. They are reorderings of one
              set of recorded samples, not five independent runs: no new samples were drawn. They
              measure how much the result depends on order. They do not measure how much it would
              change if you sampled again, a separate source of variation these runs cannot
              estimate. The sequential arm has no ordering to vary at all, which is why it shows no
              range.
            </p>
            <p style={{ marginBottom: 0 }}>
              <strong>
                At low budgets, order alone can move the result by more than the difference between
                the strategies you are trying to compare.
              </strong>{" "}
              A single-ordering number at B=4 is close to meaningless. This is not a quirk of this
              run; it is the reason evaluation protocols specify seeds and repetitions.
            </p>
          </div>

          <p style={{ marginTop: 14 }}>
            Read the serial-depth row too. Parallel is depth 1 at every budget, because independent
            samples can all be issued together. Sequential is depth B, because round r cannot begin
            until r-1 comes back.{" "}
            <strong>
              That is a statement about structure, not about wall-clock time.
            </strong>{" "}
            Whether lower depth actually becomes a faster answer depends on batching, rate limits
            and provider queueing, none of which this experiment controls, and none of which it
            measured. What it does establish is that two allocations costing identical tokens are
            not therefore interchangeable.
          </p>
          {act === 9 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(10)}>
                One more idea: stop wasting the budget
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 10 && adaptiveReport && (
        <Act n={10} title="Do not spend the same budget on every question" done={act > 10}>
          <p>
            Everything so far gave all {adaptiveReport.questions} questions the same treatment. But
            most were settled after two samples, and only a handful were genuinely contested. Fixed
            N pays full price for both.
          </p>
          <p>
            So draw samples one at a time and stop as soon as they agree strongly enough. The rule
            never sees the right answer. All it sees is how much its own samples agree so far.
          </p>
          <AdaptivePanel report={adaptiveReport} theme={theme} />
          <p style={{ marginTop: 14 }}>
            <strong>
              More inference compute should not be spread evenly. It should go to the questions that
              need it.
            </strong>{" "}
            That is a more useful conclusion than &ldquo;more samples improve accuracy&rdquo;, and it
            is the direction the field has actually moved: from how much extra compute to spend, to
            how to allocate it.
          </p>
          {act === 10 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(11)}>
                What should I take away?
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 11 && (
        <Act n={11} title="You have a budget of 8 calls. What do you do?" done={act > 11}>
          <p>
            No hints this time. Pick the strategy you would actually use, then see what it scored on
            the questions each model got wrong.
          </p>
          {summary ? (
            <BudgetChoice rows={summary.matched_budget} budget={8} />
          ) : (
            <div className="callout" data-tone="warn">
              <div className="callout-title">results not generated</div>
              Run <span className="mono">python3 experiments/run_all.py</span> to produce
              results/summary.json, which this section reads.
            </div>
          )}
          {act === 11 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(12)}>
                Now let me try the analysis myself
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 12 && summary && (
        <Act n={12} title="Work it out yourself" done={act > 12}>
          <p>
            Six questions. The answers are computed from{" "}
            <span className="mono">results/records.csv</span> when you open them, so they stay
            correct if you re-run the experiments with different models or a larger evaluation set.
          </p>
          <Exercises summary={summary} />
          {act === 12 && (
            <div className="act-next">
              <button className="primary" onClick={() => setAct(13)}>
                What does this NOT show?
              </button>
            </div>
          )}
        </Act>
      )}

      {act >= 13 && (
        <Act n={13} title="What these experiments do not establish" done>
          <div className="takeaway" data-tone="warn">
            <div className="takeaway-head">read this before quoting any number above</div>
            <ul className="notes" style={{ marginTop: 0 }}>
              <li>
                <strong>That sequential refinement is better.</strong> It scored higher for the
                gpt-oss models at most budgets and lower for gemma at every budget. On both gpt-oss
                models almost every hard question was an answer cut off at the{" "}
                {lesson.truncation.token_cap}-token limit. Rerun on both gpt-oss models with room to
                finish, no difference between the strategies was significant at any budget, and on
                gpt-oss-120b &ldquo;just continue&rdquo; matched revision, so that gain was
                completion, not correction. Gemma, whose hard
                questions are mostly finished wrong answers, is the cleaner test, and there revision
                did not beat voting.
              </li>
              <li>
                <strong>That revision is safe.</strong> It sometimes talks the model out of a
                correct answer. On this run it did so on {behaviour.when_right.damaged} of{" "}
                {behaviour.when_right.n} questions the model had right.
              </li>
              <li>
                <strong>That every &ldquo;wrong&rdquo; answer is a model error.</strong> At least one
                question has a wrong gold label, and every strategy is graded against it.
              </li>
              <li>
                <strong>That parallel sampling is better.</strong> Same objection, reversed.
              </li>
              <li>
                <strong>That adaptive sampling saves 83%.</strong> That figure is one stopping rule,
                on one evaluation set, on questions where this model happens to agree with itself
                early. The saving is a property of the pairing, not of the technique.
              </li>
              <li>
                <strong>That agreement means correctness.</strong> Every selection method here leans
                on that assumption, and the run contains a question where all 16 samples agreed on a
                wrong answer.
              </li>
              <li>
                <strong>That these results generalise.</strong> Three models from two families on
                GSM8K, plus a later MATH-500 check where both models tested (gpt-oss-120b and
                DeepSeek-V4.1-Flash) answered 95 and 99 of 100 at the first attempt, leaving too few
                hard questions to compare strategies. Two allocation strategies, {lesson.counts.questions} questions, of which{" "}
                {lesson.counts.hard} are hard on this model. Most intervals above span 20 to 40
                points. Everything above is an observation about this setup. The general principles
                the lesson teaches (match the budget, keep coverage and selection apart, compare
                paired outcomes, count all the cost) are about how to run the experiment, not about
                which strategy wins.
              </li>
              <li>
                <strong>That compute-equivalent strategies are latency-equivalent.</strong> Serial
                depth is exact and is a structural fact. Wall-clock latency is not the same thing,
                depends on batching, rate limits and provider queueing, and was not measured for the
                main runs. Do not read the depth row as a timing result.
              </li>
              <li>
                <strong>That equal calls means equal cost.</strong> The token figures count generated
                tokens only. Revision resends the whole conversation every round, so its input cost
                grows with depth while parallel sampling&apos;s does not.
              </li>
              <li>
                <strong>That any of this generalises beyond these models and one dataset.</strong>{" "}
                GSM8K is grade-school arithmetic with a single numeric answer, which is close to the
                friendliest possible setting for majority voting. Nothing here speaks to tasks where
                answers are long, open-ended, or not comparable for equality.
              </li>
            </ul>
          </div>
          <div className="takeaway" style={{ marginTop: 14 }}>
            <div className="takeaway-head">what they do show</div>
            <p style={{ fontSize: 15.5 }}>
              How compute allocation interacts with model capability, question difficulty,
              verification and stopping criteria. Not which strategy to use, but{" "}
              <strong>what determines which strategy to use</strong>, and how to run the experiment
              that answers it for your own model and task.
            </p>
          </div>
          <p style={{ marginTop: 16 }}>
            Now go break it: change the question count and the seed, watch the split come out
            differently, and read the per-sample traces yourself.
          </p>
          <div className="act-next">
            <button className="primary" onClick={onGoToLab}>
              Open the lab →
            </button>{" "}
            <button
              onClick={() => {
                setAct(1);
                setPrediction(null);
                try {
                  localStorage.removeItem("ttc-prediction");
                } catch {
                  /* ignore */
                }
              }}
            >
              start over
            </button>
          </div>
        </Act>
      )}
    </div>
  );
}
