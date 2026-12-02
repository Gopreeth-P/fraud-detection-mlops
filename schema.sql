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
CREATE INDEX IF NOT EXISTS decisions_flagged_score ON decisions (score DESC) WHERE flagged;
