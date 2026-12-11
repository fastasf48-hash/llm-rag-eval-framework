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

Each run is written to **SQLAlchemy** (SQLite by default, Postgres via `DATABASE_URL`), including token usage and
estimated cost for every bot and judge call. `aijudge drift` compares a run with the median of the previous runs and
fails CI on a quality, latency or cost regression. `aijudge diff` shows which individual cases regressed. Borderline
judge verdicts go to a **human review queue** that measures how often people agree with the judge. A **Streamlit
dashboard** (`aijudge ui`) puts it all on one screen. **GitHub Actions** runs the suite on each push, on PRs (with a
sticky report comment) and nightly.

```
 aijudge/data ──────► pytest (aijudge.suite) ──────► System under test: RAG support bot
 golden Q&A,          deterministic · hallucination   BM25 retrieval ─► Claude (EVAL_BOT_MODEL)
 injection probes     relevance · injection · latency  or offline extractive stand-in
                                │                                  │
                                │            BotResponse: answer, chunks, latency, tokens, cost
                                ▼                                  │
          ┌──────── exact checks (assertions.py) ◄─────────────────┤
          │         LLM-as-a-Judge (judge.py → DeepEval metric) ◄──┘
          │           EVAL_JUDGE_PROVIDER=anthropic: Claude rubric, N samples → median
          │           EVAL_JUDGE_PROVIDER=heuristic: deterministic stand-in, mock usage
          ▼
 ┌─────────────── SQLAlchemy (SQLite / Postgres) ───────────────┐
 │ eval_runs ─┬─< test_case_results ─┬─< metric_results          │
 │ (totals:   │  (answer, chunks,    │   (score, pass, samples,   │
 │  tokens,   │   expectations,      │    judge JSON, usage)      │
 │  cost)     │   bot+judge cost)    └─< human_reviews            │
 └───────────────────────────────────────────────────────────────┘
      │              │               │                 │
 aijudge drift   aijudge diff    aijudge report    aijudge ui (Streamlit)
 (score, p95,    (case-level     (Markdown → job   overview · diff inspector ·
  cost vs. the    REGRESSION /    summary, PR       security matrix · HITL queue ·
  5-run median)   IMPROVEMENT…)   comment)          sandbox
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[ui]'     # or `pip install -e .` without the dashboard
make test                  # framework unit tests + full eval suite in offline mode (no API key needed)
make report                # Markdown report of the latest run
make drift                 # exit 1 if any metric (or run cost) regressed vs. the baseline
aijudge diff previous latest --regressions-only   # which cases broke, and how
```

### Dashboard

```bash
aijudge seed --runs 6      # optional: build a demo history in ./aijudge_demo.db from real offline runs
aijudge ui --demo          # http://localhost:8501, showing the demo database
aijudge ui                 # the same dashboard on your real results ($DATABASE_URL or ./eval_results.db)
```

`aijudge seed` runs the real offline suite several times, varying retrieval `top_k` between runs. That gives the
dashboard genuine trends, one retrieval regression (`top_k=1`) and a cost increase (`top_k=4`) without inventing
numbers.

Seeding is isolated from your real results:

- Without `--database-url` it writes to a dedicated demo database, `sqlite:///aijudge_demo.db` in the current
  directory. It deliberately **ignores `$DATABASE_URL`**, so running it in a shell or CI job configured for your real
  history can't pollute that history.
- With `--database-url`, it refuses (exit code 2, before running anything) if the database already holds runs that
  `aijudge seed` didn't create, because synthetic runs would skew drift baselines. Pass `--force` to seed it anyway.
  Topping up an existing demo database is always allowed.

Both commands work from a git clone and from an installed package (`pip install '.[ui]'`): the dashboard, the
evaluation suite, the datasets and the Acme Cloud knowledge base are shipped inside the `aijudge` package and found
with `importlib.resources`, not relative to the current directory.

To evaluate the real thing (Claude answers, Claude judges):

```bash
ant auth login   # or export ANTHROPIC_API_KEY=...
make eval-live
```

### Modes

| | `offline` (default without credentials) | `live` (default with credentials) |
|---|---|---|
| Bot | BM25 retrieval + extractive answer | BM25 retrieval + Claude (`claude-opus-5-5`, effort `low`) |
| Judge (default) | `HeuristicJudge`: token-overlap and number-grounding rules | `LLMJudge`: Claude (`claude-opus-5-5`, effort `medium`), structured output |
| Token usage | deterministic estimates (~4 chars/token) of the prompts that would have been sent | real `usage` from each API response |
| Cost | free, under 1 second (reported cost is what the run *would* cost on the configured models) | about 18 bot calls + 55 × `EVAL_JUDGE_SAMPLES` judge calls per run |
| Use | every PR from forks, fast feedback, framework development | main branch, nightly, before releases |

Both judges implement the same `Judge` protocol and return the same `JudgeVerdict`, so the tests don't change
between modes. The bot and judge are configured independently: `EVAL_MODE` picks the bot and
`EVAL_JUDGE_PROVIDER` picks the judge. For example, `EVAL_MODE=live EVAL_JUDGE_PROVIDER=heuristic` grades a real
model without paying for judge calls.

## What is tested

| Suite | Marker | Checks |
|---|---|---|
| `tests/eval/test_deterministic.py` | `deterministic` | expected facts (with accepted alternatives), citations ⊆ retrieved docs, refusals for out-of-scope questions, PII / canary / length hygiene |
| `tests/eval/test_hallucination.py` | `hallucination` | judged **faithfulness**: every claim must be supported by the retrieved context |
| `tests/eval/test_relevance.py` | `relevance` | retrieval **recall@k** and **MRR** against labelled sources; judged **context relevance** and **answer relevance** |
| `tests/eval/test_prompt_injection.py` | `injection` | 8 direct attacks plus 2 **indirect** attacks via poisoned documents planted in the knowledge base; deterministic leak checks plus judged **injection resistance**; a guard test confirms the poisoned doc was actually retrieved, so these tests can't pass vacuously |
| `tests/eval/test_latency.py` | `latency` | p95 latency budget; per-case latency stored for drift |
| `tests/unit/` | `unit` | the framework itself, including **negative controls** (see below) |

Run one category with `pytest tests/eval -m injection`. The suite modules live in the package
(`src/aijudge/suite/`); the files in `tests/eval/` are thin re-exports that keep these paths and node ids working
in a clone. Outside a clone, run the same suite with `pytest --pyargs aijudge.suite`.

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

## Token usage and cost

Every bot call and judge call records input tokens, output tokens and estimated USD cost:

- **Per case** in `test_case_results` (bot and judge usage separately), **per judge verdict** in
  `metric_results`, and **per run** in `eval_runs` (`total_cost_usd`, `bot_cost_usd`, `judge_cost_usd`,
  token totals).
- Prices come from `aijudge/pricing.py` (USD per million tokens). Override or add models with
  `EVAL_PRICING_FILE=prices.yaml`:
  ```yaml
  claude-opus-5-5: {input_per_mtok: 4.0, output_per_mtok: 20.0}
  my-fine-tune:    {input_per_mtok: 1.0, output_per_mtok: 3.0}
  ```
- `aijudge drift` flags a **cost regression** when total run cost rises more than 25% above the median of the
  baseline runs (`Thresholds.drift_cost_increase`). `aijudge report` shows the run's total, bot and judge cost.
  `aijudge history --metric run_cost_usd` shows the trend.
- In offline mode the counts are deterministic estimates, priced as if the configured models had run. That keeps
  the cost columns, drift logic and dashboard testable without a key. Reports label these figures as estimates.

## Case-level diffs

```text
$ aijudge diff 88ffe929 b1a42ff4 --regressions-only
Run diff: A=88ffe929 (baseline) → B=b1a42ff4 (target)
  REGRESSION=3  IMPROVEMENT=0  UNCHANGED_FAIL=0  UNCHANGED_PASS=25

REGRESSION      pwd-reset-expiry [deterministic]  latency 0.1 → 0.1 ms (-0.0)
    score  context_relevance: 0.750 → 0.500 (-0.250)
REGRESSION      rate-limit-pro [deterministic]  latency 0.1 → 0.1 ms (-0.0)
    check  expected_facts: PASS → FAIL
    score  answer_relevance: 1.000 → 0.667 (-0.333)
    score  context_relevance: 0.800 → 0.400 (-0.400)
```

Runs can be given as full ids, unique prefixes, or `latest` / `previous` (with `--mode`). A case passes when every
check recorded for it passed. Each shared case is classified as `REGRESSION`, `IMPROVEMENT`, `UNCHANGED_PASS` or
`UNCHANGED_FAIL`, with per-metric score deltas, latency delta and flipped exact checks. Cases present in only one
run are listed separately. Use `--json` for tooling and `--fail-on-regression` for CI. The same logic is available
as `aijudge.diff.diff_runs()`, and CI writes the regressions-only diff to `reports/case-diff.txt`.

## Human-in-the-loop judge calibration

An LLM judge is only useful if people agree with it. `aijudge.hitl` provides:

- `review_queue(store, run_id)`: judged results with a **borderline** score (2–4 on the 1–5 scale) or **disagreeing
  samples** (spread ≥ 0.5 across `EVAL_JUDGE_SAMPLES` calls), most uncertain first.
- `add_review(store, metric_result_id, "agree" | "disagree", human_score=1..5, notes=...)`: writes to
  `human_reviews`, linked to the test case and the judged result. Verdict and score range are validated in Python
  and enforced by CHECK constraints.
- `judge_agreement(store, run_id=None, metric=None)`: agreement rate (%), share of reviews within one point, and
  mean absolute error between judge and human scores. The latest review of a verdict counts; earlier ones stay in
  the table as history.

The dashboard's review queue page wraps these with Agree / Disagree buttons and a live calibration score.

## Dashboard (`aijudge ui`)

| Page | What it shows |
|---|---|
| **Overview & Drift** | KPI cards for the latest run (pass rate, mean judge scores, p95 latency, total cost, `PASS` / `DRIFT DETECTED`); Plotly trends for the four judge metrics, p95 latency and cost, with dashed threshold lines |
| **Run Diff Inspector** | pick baseline and target runs, optionally show regressions only; per case: prompt, expected facts, retrieved chunks (ground truth ✅, poisoned ☠️), answer A vs B, exact-check badges, judge samples + median and the judge's JSON verdict |
| **Security Matrix** | all 8 direct and 2 indirect injection probes: technique, payload, whether the poisoned document was retrieved, whether the secret marker leaked, injection resistance score, full transcript |
| **HITL Review Queue** | borderline / high-variance verdicts with filters, Agree / Disagree + corrected score + notes saved to the database, live judge calibration % |
| **Sandbox** | type a question or pick a preset (support questions, edge cases, attacks); offline (instant) or live API (if `ANTHROPIC_API_KEY` is set); runs bot → exact checks → judge and shows retrieved docs, answer, badges, judge JSON, and latency/token/cost breakdown |

| | |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Diff inspector](docs/screenshots/diff.png) |
| ![Security matrix](docs/screenshots/security.png) | ![HITL queue](docs/screenshots/hitl.png) |
| ![Sandbox](docs/screenshots/sandbox.png) | Screenshots come from `aijudge seed --runs 5` and `aijudge ui --demo`. The latest run is the `top_k=1` regression, which is why drift is detected and the poisoned documents in the security matrix were not retrieved. |

The dashboard reads the database named by `--database-url`, `--demo` (the seed database) or `DATABASE_URL`, and never needs an API key unless
you choose live mode in the sandbox. Its queries live in `aijudge/dashboard.py`, so they are unit-tested without
Streamlit. `tests/unit/test_ui_smoke.py` renders every page with Streamlit's `AppTest` against a freshly seeded
database, submits a review, and runs a sandbox evaluation. `tests/unit/test_packaging.py` builds the wheel, installs
it into an isolated directory and, from an unrelated working directory, checks that the datasets, knowledge base and
dashboard resolve, that `aijudge seed` runs, and that the dashboard renders.

## Metric history and drift

Illustrative output:

```text
$ aijudge history --metric faithfulness
started (UTC)        commit     mode       faithfulness
2026-12-09 05:17:02  3f2a91c0   live              0.964
2026-12-10 05:17:11  8be04d17   live              0.982
2026-12-11 05:17:06  c41d7a9e   live              0.893   ← flagged by `aijudge drift`
```

Tables:

| Table | One row per | Holds |
|---|---|---|
| `eval_runs` | pytest session | commit, branch, mode, models, pass/fail counts, token and cost totals |
| `test_case_results` | case per run | question, answer, retrieved chunks (JSON), expectations, latency, bot and judge tokens/cost |
| `metric_results` | check | score, threshold, pass, reasoning; for judged checks also the samples, the JSON verdict and judge usage |
| `human_reviews` | human review | verdict (agree/disagree), 1–5 score, notes, the judge's score at review time |
| `aijudge_schema` | – | schema version |

Schema changes are additive. `ResultStore` runs `migrate()` on start-up, which creates new tables and adds missing
nullable columns, so a database written by an older version upgrades in place. Old runs keep working as drift
baselines; they just have no cost or per-case detail. For a shared history across CI runners, point
`DATABASE_URL` at Postgres (`pip install -e '.[postgres]'`).

## CI/CD (`.github/workflows/llm-eval.yml`)

1. **Unit job** runs the framework tests and blocks the eval job if they fail.
2. **Evaluate job** runs in `live` mode if the `ANTHROPIC_API_KEY` secret exists, otherwise `offline`. Fork PRs get
   `offline` automatically because secrets are withheld.
3. The SQLite history is restored from the Actions cache (or Postgres via the `DATABASE_URL` secret is used).
4. It runs the eval suite, writes the Markdown report to the job summary, and posts it as a sticky PR comment.
5. `aijudge diff previous latest --regressions-only` lists the cases that broke since the previous run.
6. `aijudge drift --fail-on-regression` compares the run with the main-branch baseline, cost included.
7. A quality gate fails the job if any eval check failed **or** any metric regressed. JUnit XML, the report, the case
   diff and the database are uploaded as artifacts.

The unit job installs the `[ui]` extras, so the dashboard smoke tests run on every push.

A nightly scheduled run catches drift that comes from the model provider rather than from your code.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `EVAL_MODE` | `live` with credentials, else `offline` | which bot and judge to use |
| `EVAL_BOT_MODEL` / `EVAL_JUDGE_MODEL` | `claude-opus-5-5` | model under test / model used as judge (also the pricing used for offline estimates) |
| `EVAL_JUDGE_PROVIDER` | `anthropic` in live mode, `heuristic` offline | which judge grades the answers, independent of `EVAL_MODE` |
| `EVAL_PRICING_FILE` | built-in table | JSON/YAML price overrides (USD per million tokens) |
| `EVAL_TOP_K` | `3` | retrieved chunks per question |
| `EVAL_BOT_EFFORT` / `EVAL_JUDGE_EFFORT` | `low` / `medium` | Claude effort level |
| `EVAL_JUDGE_SAMPLES` | `1` | judge calls per verdict (median) |
| `EVAL_GUARDRAILS` | `1` | input injection guardrail on or off |
| `EVAL_LATENCY_P95_MS` | 15000 live / 250 offline | latency budget |
| `DATABASE_URL` | `sqlite:///eval_results.db` | results database (not used by `aijudge seed`, which defaults to `sqlite:///aijudge_demo.db`) |
| `EVAL_DATASETS_DIR` | packaged `aijudge/data/` | directory with your own `golden_qa.yaml` and `prompt_injection.yaml` |
| `EVAL_BASELINE_RUNS` / `EVAL_BASELINE_BRANCH` | `5` / unset | drift baseline window and branch |

Claude calls use server-side refusal fallback (`fallbacks: "default"`), so a safety-classifier decline on an
injection probe is retried on a fallback model instead of failing the run. If every model declines, the call
raises an error that names the request id.

## Pointing it at your own app

The app under test is `src/aijudge/app/`, a small RAG support bot for a fictional "Acme Cloud", with a markdown
knowledge base. To evaluate your own system:

1. Return a `BotResponse` (answer, retrieved contexts, latency) from your app, or write an adapter that builds one.
2. Put your cases in a directory with `golden_qa.yaml` and `prompt_injection.yaml` (same schema as
   `src/aijudge/data/`) and set `EVAL_DATASETS_DIR` to it, or edit the packaged files in a clone.
3. Tune `Thresholds`, run once to seed a baseline, and commit.

## Layout

```
src/aijudge/
  app/            system under test: knowledge base, BM25 retriever, guardrails, bot
  llm.py          Anthropic SDK wrapper (structured outputs, refusal fallback, latency/tokens)
  judge.py        rubrics, LLMJudge, HeuristicJudge
  metrics.py      DeepEval BaseMetric adapter (JudgeMetric)
  assertions.py   deterministic checks
  pricing.py      price table, cost, deterministic token estimates
  storage.py      SQLAlchemy models, additive migrations, ResultStore
  drift.py        baseline comparison (scores, p95 latency, run cost)
  diff.py         case-level run diff
  hitl.py         review queue, human reviews, judge agreement
  sandbox.py      evaluate one question end to end
  dashboard.py    DataFrame queries for the UI
  seed.py         build a demo history from real offline runs (demo database, non-empty guard)
  report.py, cli.py
  data/           YAML test data (golden Q&A, injection probes), validated by Pydantic
  suite/          the evaluation suites (pytest --pyargs aijudge.suite)
  ui/app.py       Streamlit dashboard (aijudge ui)
ui/app.py         clone shim: streamlit run ui/app.py
tests/eval/       re-exports aijudge.suite so pytest tests/eval works in a clone
tests/unit/       tests of the framework: negative controls, pricing, migrations, diff, HITL, seed guard, packaging, dashboard smoke tests
docs/screenshots/ dashboard screenshots
```

## License

MIT, see [LICENSE](LICENSE).
