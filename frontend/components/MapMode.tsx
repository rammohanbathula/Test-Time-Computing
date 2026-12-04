"use client";

/**
 * Where the two arms sit in the wider field.
 *
 * The lesson teaches one comparison in depth, which is the right way to learn a
 * concept but leaves a reader thinking test-time compute *is* that comparison.
 * This is the map: the six stages the idea moved through, and the families that
 * exist beyond the two the lab implements.
 *
 * Every row says plainly whether this artifact implements it, because a taxonomy
 * that quietly implies more coverage than the code has is worse than no taxonomy.
 */

const STAGES = [
  {
    n: 1,
    name: "One-shot inference",
    formula: "x → f(x) → y",
    body: "One input, one generation, one answer. The only scaling question anyone asked was how much compute to spend before deployment: more parameters, more data, longer training.",
    status: "built",
    where: "the baseline pass, and B=1 in the budget table",
  },
  {
    n: 2,
    name: "Repeated sampling",
    formula: "x → {y₁ … y_N} → pick one",
    body: "Ask the same question many times and keep the best answer. The moment you need to decide what 'best' means, you have invented the selection problem that the rest of this list is about.",
    status: "built",
    where: "the 16-sample pool",
  },
  {
    n: 3,
    name: "Self-consistency",
    formula: "x → {r₁ … r_N} → vote(answers)",
    body: "For reasoning tasks, different chains reach different answers. Take the most common one. Cheap, needs no extra model, and it is the strongest baseline most people never try.",
    status: "built",
    where: "majority vote at N=1/4/8/16",
  },
  {
    n: 4,
    name: "Sequential refinement",
    formula: "x → y₁ → critique → y₂ → critique → y₃",
    body: "Instead of independent attempts, let the model see its own answer and revise. Of the families built here, it is the only one that can produce an answer the sample pool never proposed (search and tool use can too), and it depends on the model knowing it was wrong.",
    status: "built",
    where: "the revision chains, K=1 to 16",
  },
  {
    n: 5,
    name: "Verification and search",
    formula: "generate → score → expand → score",
    body: "Once you can score a candidate you can also search: keep promising branches, prune the rest. Verifiers, reward models, process supervision and tree search all live here, and they are what the strongest published systems actually run.",
    status: "partial",
    where: "an LLM judge over the pool. No tree search, no trained verifier, no process supervision",
  },
  {
    n: 6,
    name: "Adaptive allocation",
    formula: "C(x) = f(difficulty(x))",
    body: "The modern question is not how much extra compute to spend, but where to put it. Easy questions should cost two calls and contested ones sixteen, decided at inference time without knowing the answer.",
    status: "built",
    where: "the early-stopping policy sweep",
  },
];

const FAMILIES = [
  ["Repeated sampling", "Generate multiple answers", "built"],
  ["Self-consistency", "Sample reasoning paths and vote", "built"],
  ["Sequential refinement", "Generate, critique, improve", "built"],
  ["Verification", "Generate candidates, then score them", "partial"],
  ["Adaptive compute", "Spend more only on hard problems", "built"],
];

export function MapMode({ onGoToLesson }: { onGoToLesson: () => void }) {
  return (
    <div className="lesson">
      <div className="takeaway" style={{ marginBottom: 26 }}>
        <div className="takeaway-head">the one sentence</div>
        <p style={{ fontSize: 16 }}>
          Traditional scaling asks how much computation to spend{" "}
          <strong>before</strong> deployment. Test-time compute asks how intelligently to spend it{" "}
          <strong>after</strong> the problem arrives.
        </p>
      </div>

      <div className="ttc-diagram">
        <pre>{`                 TEST-TIME COMPUTE
                       │
             ┌─────────┴─────────┐
             │                   │
        SEQUENTIAL            PARALLEL
             │                   │
     refine / critique      sample N answers
             │                   │
             └─────────┬─────────┘
                       │
                VERIFY / SELECT
                       │
                  FINAL ANSWER`}</pre>
      </div>

      <h3 className="act-title" style={{ marginTop: 30 }}>How the idea developed</h3>
      <div className="stages">
        {STAGES.map((stage) => (
          <div className="stage" key={stage.n} data-status={stage.status}>
            <div className="stage-num">{stage.n}</div>
            <div className="stage-body">
              <div className="stage-head">
                <h4 className="stage-name">{stage.name}</h4>
                <span className="stage-tag" data-status={stage.status}>
                  {stage.status === "built" ? "implemented here" : stage.status === "partial" ? "partly implemented" : "not implemented"}
                </span>
              </div>
              <div className="stage-formula mono">{stage.formula}</div>
              <p className="stage-text">{stage.body}</p>
              <p className="stage-where mono">{stage.where}</p>
            </div>
          </div>
        ))}
      </div>

      <h3 className="act-title" style={{ marginTop: 34 }}>The families this artifact covers</h3>
      <p className="act-body" style={{ marginBottom: 12 }}>
        A resource that implements a few of these well is more useful than one that name-checks
        the whole field, so this lists what is actually built, not everything the literature
        contains.
      </p>
      <div className="compare">
        <table className="compare-table">
          <thead>
            <tr>
              <th>family</th>
              <th>core idea</th>
              <th>here?</th>
            </tr>
          </thead>
          <tbody>
            {FAMILIES.map(([name, idea, status]) => (
              <tr key={name}>
                <td>
                  <strong>{name}</strong>
                </td>
                <td className="dim">{idea}</td>
                <td>
                  <span className="stage-tag" data-status={status}>
                    {status}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3 className="act-title" style={{ marginTop: 34 }}>
        A different axis: training a model to use compute well
      </h3>
      <p className="act-body" style={{ marginBottom: 12 }}>
        Every family above is about spending compute at inference time, with a model that is
        already trained. There is a separate question this artifact does not touch at all: how do
        you train a model to be <em>good</em> at using that compute in the first place?{" "}
        <strong>GRPO</strong> (Group Relative Policy Optimization), the reinforcement-learning
        method behind DeepSeek-R1&apos;s long reasoning chains, answers that question at training
        time, not inference time.
      </p>

      <div className="ttc-diagram">
        <pre>{`prompt
  │
  ├─ sample a GROUP of N completions        (same move as the parallel arm above)
  │
  ├─ score each completion                  (reward model, or a rule-based check)
  │
  ├─ advantage = reward − group mean        ← no separate value network to train
  │
  └─ policy update: raise the probability of above-average completions,
                    lower it for below-average ones`}</pre>
      </div>

      <ul className="act-body" style={{ marginTop: 4, paddingLeft: 18, lineHeight: 1.7 }}>
        <li>
          <strong>Group sampling</strong>: draw N completions for the same prompt, structurally
          the same move as this artifact&apos;s parallel arm, except the samples become training
          signal instead of a final answer.
        </li>
        <li>
          <strong>Group-relative advantage</strong>: each completion is scored against its own
          group&apos;s mean reward, not a learned value function. This is GRPO&apos;s actual
          departure from PPO: one fewer network to train.
        </li>
        <li>
          <strong>Policy update</strong>: a gradient step that raises the probability of
          above-average completions in the group and lowers it for below-average ones, repeated
          over many prompts until the policy reliably favours the reasoning that pays off.
        </li>
      </ul>

      <div className="takeaway" style={{ marginTop: 20 }}>
        <div className="takeaway-head">how this relates to what is built here</div>
        <p>
          Not a rival to sequential or parallel scaling: a different axis entirely. Sequential and
          parallel are both about how a <em>fixed, already-trained</em> model spends compute once
          deployed. GRPO is about how a model gets trained, before deployment, to spend that
          compute well. It needs a reward signal and a training loop, not a chat API, which is why
          it is discussed here and not implemented.
        </p>
      </div>

      <div className="act-next" style={{ marginTop: 22 }}>
        <button className="primary" onClick={onGoToLesson}>
          Start the walkthrough →
        </button>
      </div>
    </div>
  );
}
