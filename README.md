# Test-Time Compute: Same Compute, Different Allocation

An interactive laboratory for studying a simple question:

**Given the same inference budget, is it better to sample multiple answers or spend the compute revising one answer?**

This project compares parallel sampling and sequential revision on **100 real GSM8K questions** using real Together AI completions. Three completed runs ship with the repository (gemma-3n-E4B-it, gpt-oss-120b and gpt-oss-20b), 2,000 billed API calls each for the main experiment. Nothing is simulated, and no experimental number is typed by hand.

**NeurIPS 2026 Education Track (accepted).**

> **Scope.** One main task (GSM8K) with three models from two families, plus a second-task check on MATH-500 added for the camera-ready (two models, one of them a third family), two allocation strategies, one prompt per strategy, a 512-token cap per call for the main GSM8K runs. Every finding below is an observation about this setup. What the lab teaches as general is the *method*: match the budget, keep coverage and selection apart, compare paired outcomes, and count all of the cost.

---

## Run the App

### What you need

| To do this | You need | API key? |
|---|---|---|
| Use the lesson, charts and results | Python 3.11+ (tested 3.13), Node.js 18.18+ (tested 23), the repository | No: three completed runs ship in `fixtures/` |
| Regenerate every table, figure and check | Python only (`experiments/run_all.py`, `verify_claims.py`) | No |
| Launch a new run from the Lab, or run the notebook | `TOGETHER_API_KEY` in `backend/.env`. GSM8K downloads automatically from Hugging Face (`openai/gsm8k`, public, no login) on first use | Yes, billed |
| Rerun the truncation control | `TOGETHER_API_KEY`, or `OPENROUTER_API_KEY` for models Together no longer serves | Yes, billed (cents) |

All commands below are run from the repository root unless a `cd` says otherwise.

```bash
git clone https://github.com/ChandraPrakash-Bathula/Test-Time-Computing.git
cd Test-Time-Computing

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
(cd frontend && npm install)
```

Start the backend:

```bash
.venv/bin/python -m uvicorn backend.app.main:app \
  --host 127.0.0.1 --port 8010
```

Start the frontend:

```bash
cd frontend
BACKEND_URL=http://127.0.0.1:8010 PORT=3001 npm run dev
```

Open:

```text
http://localhost:3001
```

Or start both with one script, which checks the virtualenv and `node_modules` first (`./stop-dev.sh` stops them):

```bash
./run-dev.sh
```

The application includes three completed 100-question runs in `fixtures/`, so the full lesson, charts, and results work **without an API key or additional spending**.

The browser only communicates with the Next.js frontend. API requests are proxied to FastAPI, so the Together API key is never exposed to the client.

### Run Your Own Experiment

```bash
cp backend/.env.example backend/.env
```

Set:

```text
TOGETHER_API_KEY=your-together-api-key-here
```

Restart the backend.

Without a key, the application still works with the bundled experiments. New runs are simply disabled rather than producing fake results.

---

## What the App Shows

### Lesson

The lesson is 13 gated acts, each unlocked by finishing the one before:

1. Start with one question the model gets wrong
2. There are two ways to spend it
3. Before you look: what fixes this question?
4. What actually happened
5. Turn the dial yourself
6. No, and this is the part that matters (coverage, and the label-error aside)
7. Why revision did almost nothing
8. Two questions prove nothing. Here is the whole run
9. The real question: where should a fixed budget go? (matched budget, paired tests, the truncation control)
10. Do not spend the same budget on every question
11. You have a budget of 8 calls. What do you do?
12. Work it out yourself
13. What these experiments do not establish

### Teaching it in one lecture

The full lesson has 13 gated acts. For a single 60–75 minute session, this core path covers both failure modes the learning objectives promise (coverage limits selection, error detection limits revision):

| Act | Why it is in the core path | ~min |
|---|---|---|
| 1–4 | One wrong answer, the two strategies, a committed prediction, the reveal | 15 |
| 6 | Coverage of a fixed pool vs. coverage as N grows vs. vote accuracy; the label-error aside | 10 |
| 7 | Why revision fails: it cannot tell when it is wrong, and sometimes breaks a right answer | 10 |
| 8–9 | Matched budget, Wilson intervals, the paired view, what "hard" means on each model | 20 |
| 13 | What the experiments do not establish | 5 |

Acts 5 (sliders), 10 (adaptive stopping), 11 (budget choice) and 12 (exercises) work well as homework or a second session. The acts are gated in the app, so an instructor running the short path clicks through 5 without discussion.

### Map

The map shows the progression from one-shot inference to adaptive compute allocation and places the implemented strategies in that larger picture.

### Lab

The lab lets you select the number of questions, estimate the cost, launch a run, inspect per-question traces, and compare token-normalized compute.

---

## Reproducing the Results

All reported numbers are generated from the experiment records.

```bash
.venv/bin/python experiments/run_all.py --config experiments/config.yaml
.venv/bin/python experiments/verify_claims.py
```

Run both from the repository root. Neither makes API calls.

The pipeline is:

```text
fixtures/ + run_cache/
        |
        v
experiments/export_records.py
        |
        v
results/records.csv
        |
        v
experiments/analyse.py
        |
        ├── results/matched_budget.csv
        ├── results/adaptive.csv
        ├── results/summary.json
        └── results/tables.md
        |
        v
experiments/diagnostics.py
        |
        └── results/diagnostics.json, results/diagnostics.md
            (truncation audit, paired McNemar tests, revision damage,
             vote ties, coverage as N grows, input-token estimates)
        |
        v
experiments/make_figures.py
        |
        v
figures/*.png
```

Each record contains:

```text
run_key,n_questions,model,strategy,param,budget,
problem_id,seed,subset,correct,calls,tokens,depth,latency_ms
```

`verify_claims.py` traces the reported claims back to the raw experiment records and checks the calculations. It does not make API calls.

---

## Parallel vs Sequential

The experiment compares two basic strategies.

### Parallel Sampling

Generate multiple independent answers and choose the majority answer.

```text
Question
   ├── sample 1
   ├── sample 2
   ├── sample 3
   ├── ...
   └── sample N
          ↓
     majority vote
```

### Sequential Revision

Generate an answer and repeatedly ask the model to revise it.

```text
Question
   ↓
Answer 1
   ↓
Revision 1
   ↓
Revision 2
   ↓
...
   ↓
Answer N
```

Both strategies use the same number of model calls. The difference is **how that compute is allocated**.

---

# Findings

The bundled experiments use the same 100 questions (seed 42) across three models. "Hard" means the model's one-shot answer was graded wrong; each model sorts its own questions. Full diagnostics are in [results/diagnostics.md](results/diagnostics.md).

## 1. Read This First: What "Hard" Means on Each Model

Every call was capped at 512 tokens. A response that hits the cap has no `Final Answer:` line, and the grader then takes the last number in the partial text, usually an intermediate value.

| Model | Hard questions | Cut off at 512 tokens | Finished, wrong | B=4 revision rescues from cut-off answers |
| --- | ---: | ---: | ---: | ---: |
| gemma-3n-E4B-it | 12 | 1 | 11 | 0 of 3 |
| gpt-oss-120b | 17 | 16 | 1 | 11 of 11 |
| gpt-oss-20b | 18 | 17 | 1 | 12 of 12 |

On both gpt-oss models, every hard question except one is a response that ran out of room, and the one exception is a dataset label error (see below). The parallel samples on those questions were cut off too (186 of 272 for 120b, 195 of 288 for 20b). Each revision round gets a fresh 512 tokens, so **the gpt-oss revision gains may be revision finishing a solution rather than correcting one**. In 4 of gpt-oss-120b's 11 rescues the right number was already written in the cut-off text.

**The truncation control settles it for gpt-oss-120b.** `tools/truncation_control.py` reran the same 17 hard questions (391 calls) with a 2048-token limit, plus a chain that resumes the original cut-off answer with a prompt that only says "continue":

| Hard questions (n=17) | B=1 | B=2 | B=4 | B=8 | B=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| parallel, 2048 tokens | 12 | 12 | 12 | 12 | 12 |
| sequential, 2048 tokens | 12 | 12 | 12 | – | – |
| "just continue", 512 tokens | 0 | 12 | 12 | – | – |
| original revision, 512 tokens | 0 | 6 | 11 | – | – |

*Run on Together AI on 2026-10-26 with the same model (`openai/gpt-oss-120b`), prompts and temperatures as the original run; 391 calls, separate from the original 2,000. Provider serving can drift over time, so this is not a byte-for-byte replay of the August run.*

* With room to finish, a single answer gets 12 of the 17 right and every response finishes (607 tokens on average). Those questions were long, not hard.
* Parallel and sequential **tie at every shared budget (B=1, 2, 4)** (exact McNemar p = 1). Revision at 2048 tokens did not change its answer on any of the 17 questions.
* A prompt that only asks the model to continue rescues 12 by its second call, against 6 for the original revision prompt. **The gpt-oss-120b revision advantage was completion, not correction.**
* The 5 still wrong are 1309 (label error, below), 1161 (the ambiguous question below; gpt-oss also answers 140, 16 of 16), 255 and 552 (consistent wrong answers, in 14 and 12 of 16 samples), and 93 (answers 36.36 against a gold of 36).

**gpt-oss-20b shows the same thing.** Together removed it from serverless on 2026-09-15, so its control ran through OpenRouter, pinned to one provider (DeepInfra, bf16) with no fallback (378 calls, 2026-10-26). A fresh 512-token baseline on that host cut off 13 of the 18 hard questions; the original Together run cut off 17, and a calibration a few minutes earlier on the same host cut off 16, so truncation at 512 tokens varies from run to run even at temperature 0.

| Hard questions (n=18), 2048 tokens | B=1 | B=2 | B=4 | B=8 | B=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| parallel (range over 5 orderings) | 13 (13–16) | 13 (13–16) | 14 (14–16) | 14 (14–16) | 15 (15–15) |
| sequential | 15 | 15 | 15 | – | – |

* A single answer at 2048 tokens gets 15 of 18 right. The three still wrong are 1309 (label error), 1161 (the ambiguous question) and 255 (no visible answer even at 2048 tokens).
* No paired difference is significant at any budget (exact McNemar p = 0.5, 0.5, 1.0). Sequential's small lead at B=1 is greedy versus sampled decoding, not revision: revision changed its answer on 1 of the 18 questions and still got it wrong.
* The "just continue" and replayed-revision arms at 512 tokens could not be completed: DeepInfra's shared pool for the model returned `engine_overloaded` on every request, and the arms were not moved to another host, so as not to mix hosts within one comparison.

*gpt-oss-20b control: run through OpenRouter (DeepInfra, bf16) on 2026-10-26, same prompts and temperatures, separate from the original Together run. A different host from the original run, so treat it as a replication, not a replay.*

**gemma is the clean test of revision**: 11 of its 12 hard questions are finished wrong answers. On the 10 that are finished and correctly labelled, voting scored 5/10 at every budget from B=1 to B=8 (4/10 at B=16), and revision 0, 1, 3, 3, 3.

## 2. Coverage: Three Numbers to Keep Apart

* **Fixed-pool coverage.** Any rule that *selects* from a pool (majority vote, best-of-N, a verifier) can only return an answer that is in it. If the correct answer is not among these 16 samples, no selection rule over these 16 can recover it.
* **Coverage as N grows.** Drawing more samples can add the correct answer. On gemma's hard questions, expected coverage rises from 4.3 at N=1 to 7.0 at N=16 (of 12). The fixed pool is a ceiling; more sampling moves it.
* **Majority-vote accuracy.** An answer can be covered and still lose the vote. On gemma at N=16, 7 of 12 hard questions were covered and the vote got 5.

Sequential revision is not bounded by the pool because it writes new text. The runs contain questions where the correct answer appeared in 0 of 16 samples and revision later reached it, but **every one of those is on a gpt-oss model, with the baseline and all 16 samples cut off at the token cap**. They illustrate the mechanism; they do not demonstrate it. In the 2048-token rerun, GSM8K 13 (the lesson's 0-of-16 example on gpt-oss-120b) is answered correctly by a single uncut response.

## 3. Matched-Budget Results, With Paired Tests

Hard-subset accuracy (parallel = first sample ordering):

| Strategy                   |  B=1 |  B=2 |   B=4 |   B=8 |  B=16 |
| -------------------------- | ---: | ---: | ----: | ----: | ----: |
| gemma-3n-E4B-it parallel   | 6/12 | 6/12 |  6/12 |  6/12 |  5/12 |
| gemma-3n-E4B-it sequential | 0/12 | 2/12 |  3/12 |  3/12 |  3/12 |
| gpt-oss-120b parallel      | 4/17 | 4/17 |  4/17 |  7/17 |  8/17 |
| gpt-oss-120b sequential    | 0/17 | 6/17 | 11/17 | 11/17 | 12/17 |

Both arms are scored on the same questions, so the comparison is paired. The evidence is in the discordant questions (exact McNemar, two-sided):

| Model | B | only parallel right | only sequential right | p |
| --- | ---: | ---: | ---: | ---: |
| gemma-3n-E4B-it | 4 | 3 | 0 | 0.25 |
| gpt-oss-120b | 4 | 0 | 7 | 0.016 |
| gpt-oss-20b | 4 | 0 | 6 | 0.031 |

Overlapping Wilson intervals were used as the test in the original submission. That was wrong: an interval describes one estimate, and two overlapping intervals can still hide a significant paired difference (as on gpt-oss-120b at B=4). With five budgets per model, a single p near 0.05 is weak evidence on its own. The gpt-oss differences are the ones confounded by truncation, and on gpt-oss-120b the difference disappears entirely when the token limit is raised (Finding 1). Note also that sequential at B=1 is 0% by construction: the hard subset is defined by that same one-shot answer.

## 4. Sample-Ordering Variance (Not Sampling Variance)

The five "seeds" are **reorderings of one recorded pool of 16 samples**, not five independent runs. No new samples were drawn. They measure how much a prefix vote depends on which samples come first, not how much results would change if you sampled again. The sequential arm has no ordering freedom, so it has a single value.

For gpt-oss-120b:

| Budget | First ordering | Across orderings |
| ------ | ---------: | -----------: |
| B=4    |      23.5% |   23.5-47.1% |
| B=16   |      47.1% |   47.1-47.1% |

At B=16 every sample is used, so the spread shrinks, but it does not always disappear: majority vote breaks ties by order. gemma (41.7-50.0%) and gpt-oss-20b (55.6-61.1%) each have 2 hard questions with a tied 16-sample vote.

## 5. Revision Does Not Automatically Know When It Is Wrong, and Is Not Free

Sequential revision is not the same as having a verifier.

For gemma, the model left its answer unchanged on **85 of 88 questions it had already answered correctly**, but it is not harmless: by B=4 revision had turned **3 correct gemma answers and 1 correct gpt-oss-120b answer wrong**. On incorrect answers, it often either confirmed the mistake or changed to another incorrect answer.

This suggests that the missing component is an **error signal**.

Additional prompt experiments showed that even small changes in how revision is framed can produce very different results:

* gemma: **2/12 to 5/12** (the "no exit" prompt, which forbids simply confirming)
* gpt-oss-120b: **10/17 to 6/17** (the "no exit" prompt made it worse)
* adversarial error framing caused gpt-oss-120b to fall to **1/17**

The gpt-oss figures share the truncation confound of Finding 1: they are revision runs at 512 tokens, continuing baselines that were mostly cut off.

The model can revise, but it does not reliably know **when revision is necessary**.

---

## 6. Equal Calls Are Not Equal Cost

The matched budget holds the number of model calls fixed. It does not hold cost fixed.

* **Completion tokens differ.** At B=16 on gpt-oss-120b's hard questions, parallel sampling generated about 7,817 completion tokens per question and sequential revision about 5,681.
* **Input tokens differ more.** Every revision call resends the whole conversation so far; a parallel sample resends only the question. Estimated from the recorded text (characters/4), at B=4 on the hard questions that is roughly 450 input tokens per question for parallel against 1,680 for sequential on gpt-oss-120b, and 370 against 1,950 on gemma. The original runs did not record provider-reported input tokens, so these are estimates, and they are only computed up to B=4, where the full conversation text was stored.
* **Serial depth differs.** Parallel is depth 1; sequential is depth B.

## 7. Adaptive Stopping Can Reduce Compute

Instead of always using the full sample budget, the experiment also tests early stopping.

The adaptive policy generates answers one at a time and stops when the answers agree enough. It never sees the correct answer while making the decision.

Same agreement threshold (0.6) for both models. Accuracy is on the first sample ordering; mean calls average all five:

| Model           | Full N=16 | Adaptive, threshold 0.6 |
| --------------- | --------: | ----------------------: |
| gemma-3n-E4B-it |    92/100 | 92/100 at **2.22 calls** |
| gpt-oss-120b    |    90/100 | 88/100 at **3.07 calls** |

The full sweep from 0.5 to 1.0 is in `results/tables.md`.

For the bundled runs, this reduced the number of calls by about **86% for gemma while keeping the same accuracy**.

This is a result of this particular stopping rule and evaluation set, not a general claim about adaptive inference.

---

## 8. A Third Model Shows the Same Pattern, With the Same Caveat

A third model, gpt-oss-20b, was tested after the original two-model comparison above, to check whether the sequential advantage seen on gpt-oss-120b reflects the model family rather than one model.

Hard-subset accuracy at matched budgets:

| Strategy              |  B=1 |  B=2 |  B=4 |  B=8 | B=16 |
| ---------------------- | ---: | ---: | ---: | ---: | ---: |
| gpt-oss-20b parallel   | 3/18 | 3/18 | 6/18 | 10/18 | 10/18 |
| gpt-oss-20b sequential | 0/18 | 11/18 | 12/18 | 14/18 | 13/18 |

It does: sequential leads from B=2 onward, peaking at 14/18 (77.8%) at B=8 before a small non-monotonic dip to 13/18 (72.2%) at B=16, the same saturate-then-wobble pattern seen on gpt-oss-120b. This is two data points from one family, not a family-level claim, and it inherits Finding 1: 17 of gpt-oss-20b's 18 hard questions are cut-off responses, and all 12 of its B=4 revision rescues came from them. Rerun at 2048 tokens on another host (Finding 1), the lead disappears: a single answer gets 15 of 18, and no paired difference between the strategies is significant.

---

# Added for the Camera-Ready: A Second Task

*This section was added after review, in response to the reviewers' point that one task and few models are a narrow base. The GSM8K findings above are unchanged. Results: `results/math500/`.*

## 9. MATH-500: Both Models Were Near Ceiling

The same protocol (greedy baseline, 16 samples at temperature 0.7, revision with the same prompt, matched budgets, 5 sample orderings) on 100 problems from MATH-500 (Lightman et al., ICLR 2024; problems from Hendrycks et al., NeurIPS 2021), restricted to the 311 whose answer is a plain integer so grading stays exact-match. The per-call limit was 8192 tokens. One gpt-oss-120b baseline was still cut off, and 3 of its 80 hard-question samples hit the cap. Run with `tools/run_task.py` on Together AI, 2026-11-21. gemma-3n-E4B-it and gpt-oss-20b are no longer served, so the models are gpt-oss-120b and DeepSeek-V4.1-Flash, a third model family.

| Model | One-shot | Parallel B=4 / B=16 | Sequential B=4 / B=16 | Hard questions | Hard answers cut off |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-oss-120b | 95/100 | 96 / 97 | 96 / 97 | 5 | 1 |
| DeepSeek-V4.1-Flash | 99/100 | 100 / 100 | 98 / 99 | 1 | 0 |

* **Too few hard questions to compare strategies.** With 5 and 1 hard questions, no paired difference can be significant (exact McNemar p ≥ 0.5 at every budget). This task does not tell us which allocation is better; it tells us that for these models, with room to finish, almost nothing was left to allocate compute to.
* **Consistent with the truncation control.** With an adequate token limit, gpt-oss-120b's one-shot accuracy is high here too, and only 3 of 80 hard-question samples hit the cap.
* **Revision is still not free.** On DeepSeek-V4.1-Flash, revision turned 1 correct answer wrong by B=4 (99 to 98).
* **What this means for the lesson.** A matched-budget comparison needs questions the model gets wrong at the first attempt. Choosing a task that is hard for the model under test is part of designing the experiment, not a detail.

A harder task (for example competition problems such as AIME) would leave more hard questions, but needs a far larger token limit per call; it is the natural next extension.

---

# What These Experiments Do Not Establish

These experiments are deliberately limited.

* They do **not** show that sequential revision is always better.
* They do **not** show that parallel sampling is always better.
* They do **not** show a self-correction advantage on any model. On both gpt-oss models the apparent advantage disappears with a 2048-token limit (Finding 1); on gpt-oss-120b, asking the model only to continue recovered as much as revision did.
* They do **not** show the strategies differ on either gpt-oss model once the token limit is adequate, on 17 and 18 questions.
* They do **not** show that revision is safe: it turned correct answers wrong on every model at some budget (by B=4: 3 on gemma, 1 on gpt-oss-120b; gpt-oss-20b broke 2 at B=2).
* They do **not** establish that adaptive inference generally saves 86% compute.
* They do **not** measure sampling variance: the five "seeds" reorder one pool of samples.
* Agreement does not guarantee correctness. gemma gave the same wrong answer in all 16 samples on GSM8K 1161, a question with two readings (see below).
* Equal calls do not mean equal cost or equal latency (Finding 6).
* The results do not establish generalization beyond GSM8K, the MATH-500 check (where both models were near ceiling), these four models and these two strategies. GSM8K's short numerical answers are particularly favourable to majority voting.

**Evaluation-label errors.** GSM8K test row 1309 has gold answer 2280, but the reference solution adds Maryam's $400 increase where Sarah's $300 belongs; the correct total is 750 + 430 + 300 + 700 = **2180**. All 16 samples from all three models answer 2180. Every table still grades against the dataset label (so all three models lose this question under every strategy), but the lesson no longer uses it as an example of a model error; it appears as an example of a label error instead. Known label errors are listed in `KNOWN_LABEL_ERRORS` in `backend/ttc_core.py`, and `results/diagnostics.md` reports the hard-subset results with them removed.

GSM8K 1161 ("he sold another 1/4 of his land") can be read as a quarter of the original land or of the remainder. All 16 of gemma's samples resolve the ambiguity the same way, against the key. That is why it is the lesson's example of unanimous agreement: it shows that consensus measures how consistently a model reads a question, not whether it reads it correctly.

---

# Cost Controls

Live experiments can become expensive quickly, so the application includes several safeguards.

| Control          | Implementation                                                         |
| ---------------- | ---------------------------------------------------------------------- |
| Default run      | 10 questions                                                           |
| Maximum run      | 30 questions                                                           |
| Cost estimate    | `/api/ttc/estimate`                                                    |
| Result cache     | `backend/app/cache.py`                                                 |
| Cache validation | Model, sampling parameters, prompts, and question indices are included |

Identical configurations are served from cache instead of being billed again.

Changing the model, prompts, sampling parameters, or question set creates a new experiment.

---

# Replacing a Deprecated Model

Together AI's serverless model catalog changes over time. A model can be deprecated with a few weeks' notice, and its replacement is not guaranteed to behave the same way.

This already happened once: Together AI issued a deprecation notice for `openai/gpt-oss-20b` (effective 2026-09-15), the model used for the run in Finding 8 above. That run is unaffected: it is a completed, frozen 100-question run shipped in `fixtures/`, not a live dependency. It happened again in November 2026, when `meta-llama/Llama-3.3-70B-Instruct-Turbo`, the model then pinned for new Lab runs, left serverless too. The model now pinned in `backend/ttc_core.py` for **new** runs is `deepseek-ai/DeepSeek-V4.1-Flash`, with a per-call limit of 8192 tokens (`MAX_TOKENS_PER_CALL`), because every model Together still serves without a dedicated endpoint is a reasoning model and needs room to finish (Finding 1). Every run records which model produced it (`config.model`), so this is never ambiguous.

If the model currently pinned in `backend/ttc_core.py` stops working in turn, replace it the same way:

**1. Check what is currently available.**

```text
https://api.together.xyz/v1/models
```

**2. Test the candidate model directly, before changing any code.** A `200` response is not enough on its own: some models spend the full token budget on internal reasoning and return an empty `content` field on harder questions. Confirm `content` is non-empty and ends with a real `Final Answer: <number>` line.

```python
import httpx

resp = httpx.post(
    "https://api.together.xyz/v1/chat/completions",
    headers={"Authorization": f"Bearer {TOGETHER_API_KEY}"},
    json={
        "model": "candidate/model-name",
        "messages": [{"role": "user", "content": "<a real, multi-step GSM8K question>"}],
        "temperature": 0.0,
        "max_tokens": 8192,  # reasoning models need room; check finish_reason is "stop"
    },
)
data = resp.json()
content = data["choices"][0]["message"]["content"]
print(len(content), content[-100:])
```

Also send a handful of concurrent requests to check the model holds up under this app's actual concurrency, not just a single call.

**3. Update the model in two places.**

```python
# backend/ttc_core.py
MODEL = "candidate/model-name"
```

```yaml
# experiments/config.yaml
models:
  - candidate/model-name
```

**4. Restart the backend and launch a new run from the Lab.** The run is saved under its own cache key, so it does not overwrite or get confused with a previous model's results.

**5. Fold the new run into the tables and figures.**

```bash
.venv/bin/python experiments/run_all.py --config experiments/config.yaml
```

Every record stores which model produced it (`config.model` in each run, `model` in `results/records.csv`), so old and new results stay distinguishable even after the pinned model changes again. Old results are never overwritten or deleted when a model is replaced.

---

# API

```text
GET  /api/health
GET  /api/ttc/estimate
POST /api/ttc/run
GET  /api/ttc/run/{run_id}
GET  /api/ttc/cached/{cache_key}
GET  /api/ttc/lessons
GET  /api/ttc/lesson/{cache_key}
GET  /api/ttc/adaptive/{cache_key}
GET  /api/ttc/compare
GET  /api/ttc/summary
```

Runs are polled by the frontend. A `POST` request returns a `run_id`, and the frontend checks the run approximately every 900 ms.

---

# Project Structure

```text
backend/
  ttc_core.py
  app/
    runner
    cache
    adaptive
    routes

frontend/
  Next.js lesson, map, and lab

src/
  records.py
  metrics.py

experiments/
  config.yaml
  run_all.py
  verify_claims.py

tools/
  verify_port.py
  extend_sequential.py
  verifier_arm.py
  revision_diagnostic.py
  truncation_control.py   (billed: reruns hard questions at 2048 tokens)

fixtures/
  completed experiment runs

results/
  generated tables and summaries

figures/
  generated figures
```

---

## The Main Takeaway

The experiment is not trying to prove that one test-time compute strategy wins.

The main point is that **the same inference budget can behave very differently depending on how the compute is allocated**.

Parallel sampling spends compute on **breadth**.

Sequential revision spends compute on **depth**.

Which one works better depends on the model, the task, whether the model has a reliable way to recognize its own errors, and whether the token budget lets each response finish. A cap that cuts answers off can make either strategy look better than it is.

That is the question the interactive lab is designed to let students explore directly.

---

# License

* **Code** (backend, frontend, experiments, tools, notebook code): [MIT](LICENSE).
* **Teaching content** (lesson text, exercises, README and docs, paper, slides, poster, figures and result tables): [CC BY 4.0](LICENSE-CONTENT). Reuse and adapt it in your own course with attribution:

  > "Same Compute, Different Allocation: An Interactive Lab for Test-Time Compute" by Chandra Prakash Bathula and Ram Mohan Bathula (NeurIPS 2026 Education Track), CC BY 4.0.

Third-party material keeps its own terms: GSM8K (OpenAI, MIT License), MATH-500 (from the MATH dataset, Hendrycks et al.), and the recorded model outputs in `fixtures/` and `run_cache/`, which are subject to the respective model licenses and provider terms.
