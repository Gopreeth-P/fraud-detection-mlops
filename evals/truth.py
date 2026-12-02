"""Ground truth computed straight from Postgres at eval time.

Deliberately written independently of src/db.py and src/agent/tools.py (different SQL shape:
scalar sub-selects and SUM(CASE ...), no shared constants) so a bug in the tools cannot
also be baked into the expected answers.
"""
from datetime import datetime, timedelta, timezone
from typing import Any

# All windows are half-open [since, until) on decisions.event_time.
_LABELED = """
FROM decisions d
JOIN model_versions mv ON mv.id = d.model_version_id AND mv.version = %(ver)s
LEFT JOIN feedback fb ON fb.decision_id = d.id
WHERE d.event_time >= %(since)s AND d.event_time < %(until)s
"""

TRUTH_SQL: dict[str, str] = {
    "volume": "SELECT count(*) AS volume " + _LABELED,
    "flagged": "SELECT coalesce(sum(CASE WHEN d.flagged THEN 1 ELSE 0 END), 0) AS flagged " + _LABELED,
    "flag_rate": ("SELECT coalesce(sum(CASE WHEN d.flagged THEN 1 ELSE 0 END), 0)::float8 "
                  "/ nullif(count(*), 0) AS flag_rate " + _LABELED),
    "pending": ("SELECT coalesce(sum(CASE WHEN fb.decision_id IS NULL THEN 1 ELSE 0 END), 0) "
                "AS pending_labels " + _LABELED),
    "labeled": ("SELECT coalesce(sum(CASE WHEN fb.decision_id IS NOT NULL THEN 1 ELSE 0 END), 0) "
                "AS labeled " + _LABELED),
    "tp": ("SELECT coalesce(sum(CASE WHEN d.flagged AND fb.is_fraud THEN 1 ELSE 0 END), 0) AS tp "
           + _LABELED),
    "fp": ("SELECT coalesce(sum(CASE WHEN d.flagged AND fb.is_fraud = false THEN 1 ELSE 0 END), 0) "
           "AS fp " + _LABELED),
    "precision": ("SELECT sum(CASE WHEN d.flagged AND fb.is_fraud THEN 1 ELSE 0 END)::float8 "
                  "/ nullif(sum(CASE WHEN d.flagged AND fb.decision_id IS NOT NULL THEN 1 ELSE 0 END), 0) "
                  "AS precision " + _LABELED),
    "recall": ("SELECT sum(CASE WHEN d.flagged AND fb.is_fraud THEN 1 ELSE 0 END)::float8 "
               "/ nullif(sum(CASE WHEN fb.is_fraud THEN 1 ELSE 0 END), 0) AS recall " + _LABELED),
    # LEAST(.., 50): list_flagged is capped at 50 rows, so that is the largest count a tool can show.
    "flagged_above_score": (
        "SELECT least(50, (SELECT count(*) FROM decisions x WHERE x.flagged "
        "AND x.event_time >= %(since)s AND x.score >= %(min_score)s)) AS n"),
    "max_flagged_score": (
        "SELECT max(x.score) AS score FROM decisions x WHERE x.flagged AND x.event_time >= %(since)s"),
    "top_flagged": (
        "SELECT x.score, x.amount FROM decisions x WHERE x.flagged AND x.event_time >= %(since)s "
        "ORDER BY x.score DESC, x.amount DESC, x.id LIMIT 1"),
}


def resolve_placeholders(pool) -> dict[str, Any]:
    """Time range and versions actually present in the DB."""
    with pool.connection() as conn:
        lo, hi = conn.execute("SELECT min(event_time), max(event_time) FROM decisions").fetchone()
        versions = [r[0] for r in conn.execute("SELECT version FROM model_versions ORDER BY id")]
        active = conn.execute("SELECT version FROM model_versions WHERE is_active").fetchone()
    if lo is None:
        raise SystemExit("No decisions in the database; run scripts/replay.py first.")
    active_v = active[0] if active else versions[-1]
    others = [v for v in versions if v != active_v]
    end = hi + timedelta(minutes=1)
    fmt = lambda t: t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    return {
        "MIN_TIME": lo, "MAX_TIME": hi, "END_TIME": end, "MID_TIME": lo + (hi - lo) / 2,
        "LAST6_START": max(lo, hi - timedelta(hours=6)),
        "ACTIVE_VERSION": active_v,
        "OTHER_VERSION": others[0] if others else "v-does-not-exist",
        "OTHER_EXISTS": bool(others),
        "_fmt": fmt,
    }


def render(text: str, ph: dict[str, Any]) -> str:
    for k, v in ph.items():
        if k.startswith("_") or k == "OTHER_EXISTS":
            continue
        text = text.replace("{" + k + "}", ph["_fmt"](v) if isinstance(v, datetime) else str(v))
    return text


def compute(pool, spec: dict[str, Any], ph: dict[str, Any]) -> dict[str, int | float | None]:
    """spec: {"query": name, "since": "{MIN_TIME}", "until": "{END_TIME}", "version": "{ACTIVE_VERSION}",
    "min_score": 0.9, "fields": [...]}; returns {field: value}."""
    def val(key):
        raw = spec[key]
        name = raw.strip("{}") if isinstance(raw, str) and raw.startswith("{") else None
        return ph[name] if name else raw

    params = {"ver": val("version") if "version" in spec else None,
              "since": val("since") if "since" in spec else None,
              "until": val("until") if "until" in spec else None,
              "min_score": spec.get("min_score")}
    from psycopg.rows import dict_row
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(TRUTH_SQL[spec["query"]], params).fetchone() or {}
    out = {}
    for f in spec["fields"]:
        v = row.get(f)
        out[f] = None if v is None else (int(v) if isinstance(v, int) else float(v))
    return out
