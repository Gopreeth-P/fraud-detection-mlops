# Fraud decisioning loop

Serve a decision → log it → get the label → measure → ask an agent about it.

A FastAPI service scores card transactions with XGBoost, logs every decision to Postgres, accepts ground-truth labels that arrive late, computes live precision and recall from the joined data, and answers natural-language questions about its own behaviour through a tool-using LLM agent that can only call fixed, read-only tools.

| | Test PR-AUC | Recall / precision at threshold | Live replay (56,746 decisions) |
|---|---|---|---|
| XGBoost | 0.704 (95% CI 0.581-0.821) | 0.797 / 0.532 | precision 0.521, recall 0.790, p95 latency ~3 ms |

Held-out, later-in-time test set with only 74 frauds, so the intervals are wide. Details and caveats below.

Analyst agent eval (17 questions, ground truth from direct SQL, `gemini-3.5-flash-lite`): **17/17 correct, 17/17 grounded, 17/17 right tool, 17/17 valid JSON** after fixing two tool-design bugs the first run exposed (16/17). See [Agent eval](#agent-eval).

This is the same loop as a recommender: serve, log, collect feedback, measure.

## Quickstart

Requires Python 3.12+ and Docker.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # serving + training + tests

# Optional, for /v1/ask and the agent eval: put the key in .env (gitignored) in the repo root.
#   GEMINI_API_KEY=...        (and optionally GEMINI_MODEL=...)
# docker compose reads .env automatically, and evals/run_eval.py loads it too.
# Or export it BEFORE `docker compose up api` (compose passes it into the container at start):
export GEMINI_API_KEY=...

docker compose up -d db                    # Postgres 16 on localhost:5432
python scripts/fetch_data.py               # downloads the dataset to data/creditcard.csv (OpenML id 1597)
python src/train.py                        # writes models/model.json, model_meta.json, metrics.md

docker compose up -d --build api           # API on http://localhost:8000 (docs at /docs)

export DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud   # for the host-side commands below
python scripts/replay.py                   # replays the test slice through the API, then posts late labels
python -m evals.run_eval --check-model     # confirm the Gemini model exists for your key
python -m evals.run_eval                   # agent eval against the replayed data
pytest -q                                  # tests; DB tests need DATABASE_URL (skipped otherwise)
```

Warning: `/v1/ask` has no authentication or rate limit and calls a paid LLM. Keep it local, or put it behind an API key, before deploying anywhere.

To run the API outside Docker: `DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud uvicorn src.api:app`. The Gemini model defaults to `gemini-3.5-flash-lite` (the model the eval was run with) and can be changed with `GEMINI_MODEL`. On the free tier set `GEMINI_RPM` (e.g. `8`) so the client paces its own requests; see `.env.example`.

Install only what you need: `requirements-serve.txt` (API), `requirements-train.txt` (adds MLflow), `requirements-dev.txt` (adds pytest).

## API

Score a transaction. `Time` is not a feature; `event_time` is optional (replay supplies it, otherwise it defaults to now).

```bash
curl -s localhost:8000/v1/score -H 'content-type: application/json' -d '{
  "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38, "V5": -0.34, "V6": 0.46, "V7": 0.24,
  "V8": 0.10, "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62, "V13": -0.99, "V14": -0.31,
  "V15": 1.47, "V16": -0.47, "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25, "V21": -0.02,
  "V22": 0.28, "V23": -0.11, "V24": 0.07, "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
  "Amount": 149.62
}'
```

```json
{
  "decision_id": "<uuid>",
  "model_version": "v1-5b24b33a",
  "score": 0.0012,
  "flagged": false,
  "threshold": 0.0074
}
```

Unknown fields, NaN/inf and negative `Amount` are rejected with 422. Other endpoints:

- `POST /v1/decisions/{decision_id}/feedback` with `{"is_fraud": true}` records the label (idempotent upsert).
- `GET /v1/stats?model_version=&since=&until=` returns hourly volume / flag rate / score percentiles / latency and per-version live precision and recall.
- `GET /health` reports model version and database status.
- `POST /v1/ask` asks the analyst agent a question (example, values illustrative):

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What was the live precision and recall of the active model, and how many labels are still pending?"}'
```

```json
{
  "answer": {
    "answer": "Live precision is 0.521 and recall is 0.790; 5,684 decisions are still waiting for labels.",
    "citations": [
      {"tool_call_id": "t1", "metric": "precision", "value": 0.521},
      {"tool_call_id": "t1", "metric": "recall", "value": 0.790},
      {"tool_call_id": "t1", "metric": "pending_labels", "value": 5684}
    ],
    "caveats": ["Precision and recall use labelled decisions only."]
  },
  "grounded": true,
  "tool_calls": [{"id": "t1", "tool": "get_stats", "args": {"model_version": "v1-5b24b33a", "since": "...", "until": "..."}}],
  "model": "gemini-3.5-flash-lite"
}
```

## Offline results

Split: time-ordered 60/20/20, `Time` dropped, exact duplicates removed. Hyperparameters and the threshold were chosen on validation only; the test set is reported once. Test set: 56,746 transactions, 74 frauds. Model version `v1-5b24b33a`.

| Metric | XGBoost | Logistic regression baseline |
|---|---|---|
| Test PR-AUC | 0.704 (95% CI 0.581-0.821) | 0.696 (95% CI 0.586-0.795) |
| Test ROC-AUC | 0.976 | - |
| Recall at precision >= 0.90 | 0.676 | - |
| Precision at threshold | 0.532 | - |
| Recall at threshold | 0.797 | - |
| Expected cost at threshold (FP cost 5) | 2658 | - |
| Flags per 10k transactions | 19.6 | - |

Paired bootstrap (2000 resamples, same indices for both models): PR-AUC difference XGBoost minus LR = +0.013 (95% CI -0.075 to +0.095). The two models are statistically tied.

The threshold, 0.0074, is a cost-optimal ranking cutoff (Amount-weighted miss cost versus a flat review cost of 5), not a calibrated probability. At that cutoff the model catches about 80% of fraud on the later-in-time test set while flagging about 20 per 10k transactions.

Caveats:

- Only 74 frauds in the test set, so confidence intervals are wide.
- Scores are not calibrated at low values; the threshold is a ranking cutoff.
- Hyperparameters and threshold were chosen on 57 validation frauds; differences between configs are within noise.
- The iid bootstrap ignores temporal dependence between transactions.
- The model is not refit on train+val.

Full table: [`models/metrics.md`](models/metrics.md).

## Live replay

`scripts/replay.py` posts the entire test slice to `/v1/score` in time order (`event_time` = 2013-09-01T00:00Z + the dataset's `Time` seconds, so the data spans 2013-09-02), then delivers true labels to the feedback endpoint for 90% of decisions, leaving the rest pending, as in production where labels arrive late.

| Measure | Value |
|---|---|
| Decisions logged | 56,746 |
| Labels delivered / pending | 51,062 / 5,684 |
| Live precision (labelled only) | 0.521 (49 TP / 45 FP) |
| Live recall (labelled only) | 0.790 (13 FN among labelled) |
| p95 scoring latency | about 3 ms |

Live precision and recall sit close to the offline numbers (0.532 / 0.797) and differ because 10% of labels are still pending and the sample of frauds is small.

## Analyst agent

`POST /v1/ask` runs a bounded loop: the LLM (Gemini, function calling) picks from three read-only tools, the service executes them against Postgres, and the model returns a structured answer.

Tools:

- `get_stats(model_version, since, until)`: volume, flags, labelled / pending counts, TP / FP / FN, precision, recall for one version over `[since, until)`.
- `compare_versions(a, b, since)`: the same metrics for two versions side by side. Untested on real data: only one model version exists in the replayed database, so the two-version path is covered by unit tests with fake data only.
- `list_flagged(since, min_score, limit)`: `{count, limit, items}` with the highest-scoring flagged decisions (ties broken by amount, then id), `is_fraud` null when no label has arrived. The explicit `count` lets the agent cite a number instead of counting rows itself.

Tool outputs round amounts to 2 decimals and rates/scores to 4 significant figures, so small rates such as a 0.196% flag rate keep their precision.

Answer schema (pydantic, enforced as the model's JSON response schema):

```json
{"answer": "string", "citations": [{"tool_call_id": "t1", "metric": "precision", "value": 0.521}], "caveats": ["string"]}
```

Guardrails:

- The agent cannot write or run SQL. Each tool wraps a fixed, parameterised query; arguments are validated (ISO timestamps, non-empty strings, bounded `limit`) and invalid calls return a tool error the model can correct.
- At most 5 tool calls per question. Whether the model stops on its own or hits that cap, the runner always makes one explicit final call with tools disabled, JSON mode and the `Answer` response schema. That call is given the question and the tool results summarised as plain text (no function-call parts, which Gemini does not accept without tool declarations), so hitting the cap yields a forced final answer rather than an error. Invalid JSON in the final call gets one retry, then a 502.
- Gemini calls use a 30 s HTTP timeout and up to 5 tries on 429 / 500 / 503, honouring the API's "retry in Ns" hint on 429 and backing off exponentially otherwise. `GEMINI_RPM` adds client-side pacing for free-tier keys. `python -m evals.run_eval --check-model` (also run at eval start) lists models via the API and confirms the configured one exists.
- Off-topic questions are refused without tool calls, and the agent does not explain individual predictions.
- Ambiguity (no version or window) resolves to the active model and full data range, and is stated in `caveats`.
- Groundedness check (`grounded` in the response, details in the trace). What it verifies, exactly:
  - Each citation must name a real `tool_call_id` and its value must match the number at the result key named by `metric` (nested keys such as `a.recall` and indices such as `items[0].amount` are supported): integers exactly, other numbers within 1% or as a percentage (0.79 cited as 79). Only if `metric` is not a key of that result does it fall back to "any number in that tool result"; the mode used is recorded per citation.
  - Every number in the answer text must appear (within 1%, as a percentage, or rounded to 2 decimals) in some tool result, a tool argument, the question or the data-range context; otherwise it is listed in `ungrounded_numbers`. Timestamps and version ids are ignored.
  - If tools were called and the answer contains numbers but there are no citations, it is not grounded.
  It does not check that the number answers the question asked, that the right tool or window was chosen, or that the prose around a number is true. That is what the eval's correctness check is for.

### Agent eval

`evals/questions.jsonl` holds 17 questions: totals and windows, flag rate, precision, recall, pending and labelled counts, TP/FP, flagged-above-score, top flagged decision, a version comparison, two off-topic prompts and one ambiguous question. Ground truth is computed at eval time by direct SQL (`evals/truth.py`), written independently of the agent's tools. Each answer is scored for correctness (integers exact, other values within 2% or as a percentage), groundedness (the check above), tool choice and valid JSON.

Results on the full replayed test slice (56,746 decisions), `gemini-3.5-flash-lite`, temperature 0. Full table in [`evals/results.md`](evals/results.md).

| Run | Correct | Grounded | Right tool | Valid JSON |
|---|---|---|---|---|
| First run | 16/17 | 16/17 | 17/17 | 17/17 |
| After two tool fixes | **17/17** | **17/17** | **17/17** | **17/17** |

The first run's two failures were tool-design bugs, not model hallucinations:

- `flag_rate`: the agent faithfully cited `0.002`, but the tool had rounded the true rate (0.00196) to 4 decimal places. Tools now keep 4 significant figures for values below 1.
- `flagged_above_score`: the agent answered 46 correctly, but it had counted the returned rows itself, so the strict groundedness check rejected the number as not present in any tool output. `list_flagged` now returns an explicit `count`.

Limits of this eval: 17 questions is a small set; only one model version exists, so `compare_recall` only checks that the agent says so; the ambiguous-question check only verifies that a caveat is present, not that it states the assumption made; a refusal counts only if no tool was called, there are no citations and the answer contains an explicit refusal phrase; LLM output can vary between runs even at temperature 0. The free tier of `gemini-3.8-flash` allowed only 20 requests a day, too few for a full run (about 2-3 calls per question), which is why the eval uses `gemini-3.5-flash-lite`.

```bash
# GEMINI_API_KEY in the environment or in .env; GEMINI_RPM=8 on a free-tier key
DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud python -m evals.run_eval   # writes evals/results.md and results.json
```

## Data model

`schema.sql`:

```sql
CREATE TABLE IF NOT EXISTS model_versions (
  id          SERIAL PRIMARY KEY,
  version     TEXT UNIQUE NOT NULL,
  git_sha     TEXT,
  trained_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  threshold   REAL NOT NULL,
  val_pr_auc  REAL,
  test_pr_auc REAL,
  params      JSONB,
  is_active   BOOLEAN NOT NULL DEFAULT false
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_model ON model_versions (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS decisions (
  id               UUID PRIMARY KEY,
  model_version_id INT NOT NULL REFERENCES model_versions(id),
  event_time       TIMESTAMPTZ NOT NULL,          -- replay: base_ts + dataset Time seconds; live: now()
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
  amount           NUMERIC(12,2) NOT NULL,
  features         JSONB NOT NULL,
  score            REAL NOT NULL,
  flagged          BOOLEAN NOT NULL,
  latency_ms       INT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_version_time ON decisions (model_version_id, event_time);

CREATE TABLE IF NOT EXISTS feedback (
  decision_id UUID PRIMARY KEY REFERENCES decisions(id),
  is_fraud    BOOLEAN NOT NULL,
  source      TEXT NOT NULL DEFAULT 'replay',
  labeled_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

`/v1/stats` runs two queries (`src/db.py`). Hourly volume, flag rate, score distribution and latency (a shifting score distribution shows up here, which replaces a separate drift report):

```sql
SELECT date_trunc('hour', d.event_time)                                   AS hour,
       count(*)                                                           AS volume,
       count(*) FILTER (WHERE d.flagged)                                  AS flagged,
       count(*) FILTER (WHERE d.flagged)::float / NULLIF(count(*), 0)     AS flag_rate,
       percentile_cont(0.5)  WITHIN GROUP (ORDER BY d.score)              AS score_p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY d.score)              AS score_p95,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY d.latency_ms)         AS latency_p95_ms
FROM decisions d
JOIN model_versions m ON m.id = d.model_version_id
WHERE (%(model_version)s::text IS NULL OR m.version = %(model_version)s)
  AND (%(since)s::timestamptz IS NULL OR d.event_time >= %(since)s)
  AND (%(until)s::timestamptz IS NULL OR d.event_time <  %(until)s)
GROUP BY 1
ORDER BY 1
```

Live precision and recall per model version, from decisions joined to late feedback; only labelled decisions count and the rest are reported as `pending_labels`:

```sql
SELECT m.version                                                   AS model_version,
       count(*)                                                    AS decisions,
       count(f.decision_id)                                        AS labeled,
       count(*) FILTER (WHERE f.decision_id IS NULL)               AS pending_labels,
       count(*) FILTER (WHERE d.flagged AND f.is_fraud)            AS tp,
       count(*) FILTER (WHERE d.flagged AND NOT f.is_fraud)        AS fp,
       count(*) FILTER (WHERE NOT d.flagged AND f.is_fraud)        AS fn,
       count(*) FILTER (WHERE d.flagged AND f.is_fraud)::float
         / NULLIF(count(*) FILTER (WHERE d.flagged AND f.decision_id IS NOT NULL), 0)  AS precision,
       count(*) FILTER (WHERE d.flagged AND f.is_fraud)::float
         / NULLIF(count(*) FILTER (WHERE f.is_fraud), 0)           AS recall
FROM decisions d
JOIN model_versions m ON m.id = d.model_version_id
LEFT JOIN feedback f ON f.decision_id = d.id
WHERE (%(model_version)s::text IS NULL OR m.version = %(model_version)s)
  AND (%(since)s::timestamptz IS NULL OR d.event_time >= %(since)s)
  AND (%(until)s::timestamptz IS NULL OR d.event_time <  %(until)s)
GROUP BY m.version
ORDER BY m.version
```

## Design decisions

- **Time-ordered split, `Time` dropped.** Fraud labels are evaluated on later data than the model saw, which is how it will be used. `Time` is seconds since the first transaction and does not exist at serving time, so it is not a feature.
- **No reweighting or resampling.** The metric of interest is ranking quality (PR-AUC) and a chosen operating point; reweighting distorts scores and the threshold is chosen explicitly anyway.
- **Cost-based threshold.** A missed fraud costs its Amount; a flag costs a flat review fee. The threshold minimises that cost on validation, and the cost curve is reported so the choice can be inspected.
- **Raw SQL on Postgres, no ORM.** The interesting logic is the join between decisions and late labels; two readable queries beat an abstraction. Postgres gives `percentile_cont`, `FILTER` and JSONB for the feature snapshot.
- **The agent cannot write SQL.** Text-to-SQL on a decision log is hard to bound and harder to audit. Fixed tools make every number traceable to a known query and make groundedness checkable.
- **No per-prediction LLM explanations.** Features V1-V28 are anonymised PCA components; any natural-language story about why a transaction was flagged would be invented.

## Project structure

```
.
├── src/
│   ├── api.py            # FastAPI: score, feedback, stats, ask, health
│   ├── db.py             # Postgres access (psycopg, raw SQL)
│   ├── data.py           # loading, dedupe, time-ordered split
│   ├── train.py          # training, threshold, bootstrap CIs, baseline
│   └── agent/            # llm.py (Gemini), tools.py, runner.py, schema.py
├── scripts/              # fetch_data.py, replay.py
├── evals/                # agent eval: questions, SQL ground truth, runner
├── tests/                # pytest; DB tests run against Postgres
├── models/               # model.json, model_meta.json, metrics.md (committed)
├── schema.sql
├── Dockerfile  docker-compose.yml
├── requirements-serve.txt / -train.txt / -dev.txt
└── .github/workflows/ci.yml   # pytest with a Postgres service, docker build
```

CI runs the test suite against a Postgres 16 service container (no mocks for the database, no network, no API key) and builds the image.

## Next steps

- Idempotency keys on `/v1/score` and feedback.
- Batch scoring endpoint.
- API keys and rate limiting.
- Per-feature PSI on the logged feature snapshots.
- Deploy with a managed Postgres.
