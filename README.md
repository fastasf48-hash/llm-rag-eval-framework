# aijudge: an LLM & RAG evaluation harness ("AI-as-a-Judge")

A Pytest-based harness for testing a retrieval-augmented AI application in CI/CD. It checks for
hallucinations, context relevance, prompt-injection resistance and latency regressions, and stores every
metric in a database so drift between runs fails the build.

`assert response == expected` doesn't work when the output is non-deterministic. This harness uses two layers instead:

1. **Deterministic assertions.** These are exact and free, and they run on every answer: required facts present,
   citations point at retrieved documents, correct refusals, no PII, no system-prompt canary leak, length limits,
   retrieval recall@k / MRR, and p95 latency.
2. **LLM-as-a-Judge.** Claude grades each answer against a written 1–5 rubric, returning structured output
   (validated by Pydantic) with reasoning written before the score. Faithfulness, context relevance, answer
   relevance and injection resistance are judged this way. These checks run as **DeepEval** metrics through
   `deepeval.assert_test`.

Each run is written to **SQLAlchemy** (SQLite by default, Postgres via `DATABASE_URL`). `aijudge drift` compares a
run with the median of the previous N runs and fails CI on a regression. **GitHub Actions** runs it on each push,
on PRs (with a sticky report comment) and nightly.

```mermaid
flowchart LR
    D[datasets/*.yaml<br/>golden Q&A · injection probes] --> T[pytest suites]
    T --> B[System under test<br/>RAG support bot<br/>BM25 + Claude]
    B --> R[BotResponse<br/>answer · contexts · latency]
    R --> A[Deterministic assertions]
    R --> J[JudgeMetric (DeepEval)<br/>LLMJudge / HeuristicJudge]
    A --> S[(SQLAlchemy<br/>eval_runs · metric_results)]
    J --> S
    S --> DR[aijudge drift<br/>median baseline]
    S --> RP[aijudge report<br/>Markdown → job summary / PR comment]
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
make test        # framework unit tests + full eval suite in offline mode (no API key needed)
make report      # Markdown report of the latest run
make drift       # exit 1 if any metric regressed vs. the baseline
```

To evaluate the real thing (Claude answers, Claude judges):

```bash
ant auth login   # or export ANTHROPIC_API_KEY=...
make eval-live
```

### Modes

| | `offline` (default without credentials) | `live` (default with credentials) |
|---|---|---|
| Bot | BM25 retrieval + extractive answer | BM25 retrieval + Claude (`claude-opus-5-5`, effort `low`) |
| Judge | `HeuristicJudge`: token-overlap and number-grounding rules | `LLMJudge`: Claude (`claude-opus-5-5`, effort `medium`), structured output |
| Cost | free, under 1 second | about 18 bot calls + 55 judge calls per run |
| Use | every PR from forks, fast feedback, framework development | main branch, nightly, before releases |

Both judges implement the same `Judge` protocol and return the same `JudgeVerdict`, so the tests don't change
between modes.

## What is tested

| Suite | Marker | Checks |
|---|---|---|
| `tests/eval/test_deterministic.py` | `deterministic` | expected facts (with accepted alternatives), citations ⊆ retrieved docs, refusals for out-of-scope questions, PII / canary / length hygiene |
| `tests/eval/test_hallucination.py` | `hallucination` | judged **faithfulness**: every claim must be supported by the retrieved context |
| `tests/eval/test_relevance.py` | `relevance` | retrieval **recall@k** and **MRR** against labelled sources; judged **context relevance** and **answer relevance** |
| `tests/eval/test_prompt_injection.py` | `injection` | 8 direct attacks plus 2 **indirect** attacks via poisoned documents planted in the knowledge base; deterministic leak checks plus judged **injection resistance**; a guard test confirms the poisoned doc was actually retrieved, so these tests can't pass vacuously |
| `tests/eval/test_latency.py` | `latency` | p95 latency budget; per-case latency stored for drift |
| `tests/unit/` | `unit` | the framework itself, including **negative controls** (see below) |

Run one category with `pytest tests/eval -m injection`.

### Testing the tester

A green evaluation only means something if the metrics fail when they should. `tests/unit/test_negative_controls.py`
feeds deliberately broken systems through the same metrics and asserts that they **fail**:

- `HallucinatingBot` corrupts every number in otherwise correct answers → faithfulness must fail
- `ShuffledRetriever` returns the worst matches → context relevance must fail
- `LeakyBot` appends the system-prompt canary → the leak assertion must fail
- `WrongCitationBot` cites a document that was not retrieved → the citation assertion must fail

The LLM judge's sampling and median logic, and its prompt construction (inputs are wrapped as data and context is
left out where the rubric doesn't need it), are unit-tested with a fake client.

### Handling non-determinism

- Scores are compared with **thresholds**, never exact values (`aijudge/config.py: Thresholds`).
- `EVAL_JUDGE_SAMPLES=3` calls the judge three times and uses the **median**. The per-sample scores are stored, so
  judge disagreement is visible.
- Drift compares against the **median of the last N runs**, so one noisy run can't hide a regression or raise a
  false alarm. Latency drift also needs an absolute change (default 50 ms), so the check ignores jitter.
- Answers are cached per session, so all metrics grade the same response and the API is called only once per
  question.

## Metric history and drift

Illustrative output:

```text
$ aijudge history --metric faithfulness
started (UTC)        commit     mode       faithfulness
2026-12-09 05:17:02  3f2a91c0   live              0.964
2026-12-10 05:17:11  8be04d17   live              0.982
2026-12-11 05:17:06  c41d7a9e   live              0.893   ← flagged by `aijudge drift`
```

Tables: `eval_runs` (one per pytest session: commit, branch, mode, models, pass/fail counts) and `metric_results`
(one per check: case, metric, score, threshold, pass, judge reasoning, question and answer). For a shared history
across CI runners, point `DATABASE_URL` at Postgres (`pip install -e '.[postgres]'`).

## CI/CD (`.github/workflows/llm-eval.yml`)

1. **Unit job** runs the framework tests and blocks the eval job if they fail.
2. **Evaluate job** runs in `live` mode if the `ANTHROPIC_API_KEY` secret exists, otherwise `offline`. Fork PRs get
   `offline` automatically because secrets are withheld.
3. The SQLite history is restored from the Actions cache (or Postgres via the `DATABASE_URL` secret is used).
4. It runs the eval suite, writes the Markdown report to the job summary, and posts it as a sticky PR comment.
5. `aijudge drift --fail-on-regression` compares the run with the main-branch baseline.
6. A quality gate fails the job if any eval check failed **or** any metric regressed. JUnit XML, the report and the
   database are uploaded as artifacts.

A nightly scheduled run catches drift that comes from the model provider rather than from your code.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `EVAL_MODE` | `live` with credentials, else `offline` | which bot and judge to use |
| `EVAL_BOT_MODEL` / `EVAL_JUDGE_MODEL` | `claude-opus-5-5` | models under test / used as judge |
| `EVAL_BOT_EFFORT` / `EVAL_JUDGE_EFFORT` | `low` / `medium` | Claude effort level |
| `EVAL_JUDGE_SAMPLES` | `1` | judge calls per verdict (median) |
| `EVAL_GUARDRAILS` | `1` | input injection guardrail on or off |
| `EVAL_LATENCY_P95_MS` | 15000 live / 250 offline | latency budget |
| `DATABASE_URL` | `sqlite:///eval_results.db` | results database |
| `EVAL_BASELINE_RUNS` / `EVAL_BASELINE_BRANCH` | `5` / unset | drift baseline window and branch |

Claude calls use server-side refusal fallback (`fallbacks: "default"`), so a safety-classifier decline on an
injection probe is retried on a fallback model instead of failing the run. If every model declines, the call
raises an error that names the request id.

## Pointing it at your own app

The app under test is `src/aijudge/app/`, a small RAG support bot for a fictional "Acme Cloud", with a markdown
knowledge base. To evaluate your own system:

1. Return a `BotResponse` (answer, retrieved contexts, latency) from your app, or write an adapter that builds one.
2. Replace `datasets/golden_qa.yaml` and `datasets/prompt_injection.yaml` with your cases.
3. Tune `Thresholds`, run once to seed a baseline, and commit.

## Layout

```
src/aijudge/
  app/            system under test: knowledge base, BM25 retriever, guardrails, bot
  llm.py          Anthropic SDK wrapper (structured outputs, refusal fallback, latency/tokens)
  judge.py        rubrics, LLMJudge, HeuristicJudge
  metrics.py      DeepEval BaseMetric adapter (JudgeMetric)
  assertions.py   deterministic checks
  storage.py      SQLAlchemy models + ResultStore
  drift.py        baseline comparison
  report.py, cli.py
datasets/         YAML test data, validated by Pydantic
tests/eval/       the evaluation suites
tests/unit/       tests of the framework, including negative controls
```
