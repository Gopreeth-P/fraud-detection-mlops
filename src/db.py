"""Postgres access: raw SQL via psycopg 3, no ORM."""
import os
from datetime import datetime
from typing import Any
from uuid import UUID

from psycopg.errors import ForeignKeyViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "schema.sql")

# Query 1: hourly volume, flag rate, score distribution and latency.
# This replaces a separate drift report: a shifting score distribution shows up here.
HOURLY_STATS_SQL = """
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
"""

# Query 2: live precision / recall per model version from decisions joined to late feedback.
# Only labelled decisions count toward precision and recall; the rest are pending_labels.
VERSION_METRICS_SQL = """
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
"""


def make_pool(database_url: str) -> ConnectionPool:
    pool = ConnectionPool(database_url, min_size=1, max_size=20, timeout=5, open=False)
    pool.open(wait=True, timeout=30)
    return pool


def init_db(pool: ConnectionPool) -> None:
    with open(SCHEMA_PATH) as f:
        schema = f.read()
    with pool.connection() as conn:
        conn.execute(schema)


def register_model(pool: ConnectionPool, meta: dict[str, Any]) -> int:
    """Upsert the model version and make it the only active one, atomically."""
    trained_at = datetime.fromisoformat(meta["trained_at"]) if meta.get("trained_at") else None
    with pool.connection() as conn:  # one transaction, committed on exit
        conn.execute("UPDATE model_versions SET is_active = false WHERE is_active AND version <> %s",
                     (meta["model_version"],))
        row = conn.execute(
            """
            INSERT INTO model_versions
                (version, git_sha, trained_at, threshold, val_pr_auc, test_pr_auc, params, is_active)
            VALUES (%s, %s, COALESCE(%s, now()), %s, %s, %s, %s, true)
            ON CONFLICT (version) DO UPDATE SET
                git_sha = EXCLUDED.git_sha, trained_at = EXCLUDED.trained_at,
                threshold = EXCLUDED.threshold, val_pr_auc = EXCLUDED.val_pr_auc,
                test_pr_auc = EXCLUDED.test_pr_auc, params = EXCLUDED.params, is_active = true
            RETURNING id
            """,
            (meta["model_version"], meta.get("git_sha"), trained_at, meta["threshold"],
             meta.get("val_metrics", {}).get("pr_auc"), meta.get("test_metrics", {}).get("pr_auc"),
             Jsonb(meta.get("params", {}))),
        ).fetchone()
    return row[0]


def insert_decision(pool: ConnectionPool, *, decision_id: UUID, model_version_id: int,
                    event_time: datetime, amount: float, features: dict[str, float],
                    score: float, flagged: bool, latency_ms: int) -> None:
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO decisions
                (id, model_version_id, event_time, amount, features, score, flagged, latency_ms)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (decision_id, model_version_id, event_time, amount, Jsonb(features),
             score, flagged, latency_ms),
        )


def insert_feedback(pool: ConnectionPool, decision_id: UUID, is_fraud: bool, source: str) -> bool:
    """Single-statement upsert. Returns False if the decision does not exist."""
    try:
        with pool.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO feedback (decision_id, is_fraud, source)
                SELECT %s, %s, %s WHERE EXISTS (SELECT 1 FROM decisions WHERE id = %s)
                ON CONFLICT (decision_id) DO UPDATE
                    SET is_fraud = EXCLUDED.is_fraud, source = EXCLUDED.source, labeled_at = now()
                RETURNING decision_id
                """,
                (decision_id, is_fraud, source, decision_id),
            ).fetchone()
    except ForeignKeyViolation:  # decision deleted between the EXISTS check and the insert
        return False
    return row is not None


def _query(pool: ConnectionPool, sql: str, model_version: str | None,
           since: datetime | None, until: datetime | None) -> list[dict[str, Any]]:
    params = {"model_version": model_version, "since": since, "until": until}
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchall()


def hourly_stats(pool, model_version=None, since=None, until=None) -> list[dict[str, Any]]:
    return _query(pool, HOURLY_STATS_SQL, model_version, since, until)


def version_metrics(pool, model_version=None, since=None, until=None) -> list[dict[str, Any]]:
    return _query(pool, VERSION_METRICS_SQL, model_version, since, until)


def ping(pool: ConnectionPool) -> bool:
    try:
        with pool.connection(timeout=3) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


# --- Read-only queries used by the analyst agent tools (src/agent/tools.py) ---

# Per-version volume, flags and label-based metrics in a half-open window [since, until).
AGENT_STATS_SQL = """
SELECT m.version                                                   AS model_version,
       count(*)                                                    AS volume,
       count(*) FILTER (WHERE d.flagged)                           AS flagged,
       count(f.decision_id)                                        AS labeled,
       count(*) FILTER (WHERE f.decision_id IS NULL)               AS pending_labels,
       count(*) FILTER (WHERE d.flagged AND f.is_fraud)            AS tp,
       count(*) FILTER (WHERE d.flagged AND NOT f.is_fraud)        AS fp,
       count(*) FILTER (WHERE NOT d.flagged AND f.is_fraud)        AS fn
FROM decisions d
JOIN model_versions m ON m.id = d.model_version_id
LEFT JOIN feedback f ON f.decision_id = d.id
WHERE m.version = %(model_version)s
  AND d.event_time >= %(since)s
  AND d.event_time <  %(until)s
GROUP BY m.version
"""

LIST_FLAGGED_SQL = """
SELECT d.id AS decision_id, d.event_time, d.amount, d.score, f.is_fraud
FROM decisions d
LEFT JOIN feedback f ON f.decision_id = d.id
WHERE d.flagged
  AND d.event_time >= %(since)s
  AND d.score >= %(min_score)s
ORDER BY d.score DESC, d.amount DESC, d.id
LIMIT %(limit)s
"""

OVERVIEW_SQL = """
SELECT min(d.event_time) AS min_time, max(d.event_time) AS max_time, count(*) AS decisions
FROM decisions d
"""

VERSIONS_SQL = "SELECT version, is_active FROM model_versions ORDER BY id"


def agent_stats(pool, model_version: str, since: datetime, until: datetime) -> dict[str, Any] | None:
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(AGENT_STATS_SQL, {"model_version": model_version,
                                             "since": since, "until": until}).fetchone()


def list_flagged_rows(pool, since: datetime, min_score: float, limit: int) -> list[dict[str, Any]]:
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(LIST_FLAGGED_SQL, {"since": since, "min_score": min_score,
                                              "limit": limit}).fetchall()


def overview(pool) -> dict[str, Any]:
    """Time range of logged decisions and known model versions (context for the agent)."""
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        o = cur.execute(OVERVIEW_SQL).fetchone()
        versions = cur.execute(VERSIONS_SQL).fetchall()
    return {**o, "versions": versions}
