"use client";

import { Chip } from "./Primitives";
import type { CompareRun } from "@/lib/types";

/**
 * Same questions, same prompts, two models.
 *
 * The single-model lesson can show that revision did nothing, but it cannot say
 * whether that is a fact about revision or a fact about the model. Holding the
 * question set fixed and varying only the model is the one comparison that
 * separates them, so it gets its own table rather than a sentence.
 */
export function ModelCompare({ runs }: { runs: CompareRun[] }) {
  if (runs.length < 2) return null;

  // The verdict is computed, not written: whichever model revised its way out of
  // the most wrong answers is named, and if none did, the table says that too.
  const byRevision = [...runs].sort(
    (a, b) =>
      b.rescue.revision_rescued / Math.max(1, b.rescue.hard) -
      a.rescue.revision_rescued / Math.max(1, a.rescue.hard)
  );
  const best = byRevision[0];
  const worst = byRevision[byRevision.length - 1];
  const someoneRevised = best.rescue.revision_rescued > 0;
  const bestName = best.model.split("/").pop();
  const worstName = worst.model.split("/").pop();
  const broke = runs.reduce((sum, r) => sum + r.rescue.revision_broke, 0);
  const bestFromCutOff = best.truncation.rescued_from_cut_off;

  return (
    <div className="compare">
      <table className="compare-table">
        <thead>
          <tr>
            <th>on the same questions</th>
            {runs.map((run) => (
              <th key={run.cache_key} className="mono">
                {run.model.split("/").pop()}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>got it wrong first try (hard)</td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.rescue.hard} of {r.rescue.hard + r.rescue.easy}
              </td>
            ))}
          </tr>
          <tr>
            <td>of those, first answer cut off at the token limit</td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.truncation.cut_off} of {r.truncation.hard}
              </td>
            ))}
          </tr>
          <tr>
            <td>
              <span style={{ color: "var(--parallel)" }}>parallel</span> rescued
            </td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.rescue.vote_rescued} of {r.rescue.hard}
              </td>
            ))}
          </tr>
          <tr>
            <td>
              <span style={{ color: "var(--sequential)" }}>revision</span> rescued
            </td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.rescue.revision_rescued} of {r.rescue.hard}
              </td>
            ))}
          </tr>
          <tr className="compare-key-row">
            <td>revision never changed the answer</td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.revision_behaviour.unchanged} of {r.revision_behaviour.questions}
              </td>
            ))}
          </tr>
          <tr>
            <td>revision broke a correct answer</td>
            {runs.map((r) => (
              <td key={r.cache_key} className="num">
                {r.rescue.revision_broke}
              </td>
            ))}
          </tr>
        </tbody>
      </table>

      <div className="compare-verdict">
        {someoneRevised ? (
          <>
            <strong>
              {bestName} revised its way out of {best.rescue.revision_rescued} of{" "}
              {best.rescue.hard} wrong answers; {worstName} managed{" "}
              {worst.rescue.revision_rescued} of {worst.rescue.hard}.
            </strong>{" "}
            {bestFromCutOff * 2 > best.rescue.revision_rescued ? (
              <>
                But {bestFromCutOff} of {bestName}&apos;s {best.rescue.revision_rescued} rescues
                started from a first answer that was cut off at the token limit, and each revision
                round gets fresh tokens. Much of that gap may be revision <em>finishing</em> answers
                rather than correcting them; the truncation control in act 9 tests this directly.
                So the comparison shows the models behave differently under revision; it does not
                show that one of them can correct itself and the other cannot.
              </>
            ) : (
              <>
                So revision&apos;s value depends on the model, not only on the technique: it is
                worth its tokens when the model can tell that it was wrong, and wasted when it
                cannot.
              </>
            )}{" "}
            {broke > 0 ? (
              <>
                Revision is not free of risk either: across these runs it turned {broke} correct
                answer{broke === 1 ? "" : "s"} wrong (last row of the table).
              </>
            ) : (
              <>On these runs revision did not turn any correct answer wrong.</>
            )}
          </>
        ) : (
          <>
            <strong>Neither model revised its way out of a single wrong answer.</strong> On this
            evidence the limitation looks structural rather than a matter of scale, but these are
            small hard subsets, so it is a hypothesis, not a conclusion.
          </>
        )}
      </div>
    </div>
  );
}
