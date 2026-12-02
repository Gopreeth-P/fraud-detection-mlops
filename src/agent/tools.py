"""Typed, read-only tools for the analyst agent. The LLM never writes SQL."""
from datetime import datetime, timezone
from typing import Any

from src import db

MAX_LIMIT = 50


class ToolError(ValueError):
    """Bad tool arguments or unknown tool; the message is fed back to the model."""


def _dt(value: Any, name: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            raise ToolError(f"{name} must be an ISO 8601 timestamp, got {value!r}")
    else:
        raise ToolError(f"{name} must be an ISO 8601 timestamp string")
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name} must be a non-empty string")
    return value.strip()


def _r(x: Any) -> Any:
    """Round floats and make DB types JSON-serialisable.

    Values >= 1 (amounts) keep 2 decimal places; values < 1 (rates, scores) keep 4 significant
    figures, so a 0.00196 flag rate does not collapse to 0.002 (an early eval run caught that).
    """
    if x is None:
        return None
    if hasattr(x, "as_tuple"):  # Decimal
        x = float(x)
    if not isinstance(x, float):
        return x
    return round(x, 2) if abs(x) >= 1 else float(f"{x:.4g}")


def _metrics(row: dict[str, Any] | None) -> dict[str, Any]:
    row = row or {}
    volume = int(row.get("volume") or 0)
    flagged = int(row.get("flagged") or 0)
    tp, fp, fn = (int(row.get(k) or 0) for k in ("tp", "fp", "fn"))
    out = {
        "volume": volume,
        "flagged": flagged,
        "flag_rate": _r(flagged / volume) if volume else None,
        "labeled": int(row.get("labeled") or 0),
        "pending_labels": int(row.get("pending_labels") or 0),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": _r(tp / (tp + fp)) if tp + fp else None,
        "recall": _r(tp / (tp + fn)) if tp + fn else None,
    }
    if volume == 0:
        out["note"] = "no decisions for this model version in this time range"
    return out


def get_stats(pool, model_version: str, since: datetime, until: datetime) -> dict[str, Any]:
    model_version = _str(model_version, "model_version")
    since, until = _dt(since, "since"), _dt(until, "until")
    if since >= until:
        raise ToolError("since must be earlier than until")
    return _metrics(db.agent_stats(pool, model_version, since, until))


def compare_versions(pool, a: str, b: str, since: datetime) -> dict[str, Any]:
    a, b = _str(a, "a"), _str(b, "b")
    since = _dt(since, "since")
    until = datetime(2100, 1, 1, tzinfo=timezone.utc)  # open-ended window
    return {"a": _metrics(db.agent_stats(pool, a, since, until)),
            "b": _metrics(db.agent_stats(pool, b, since, until))}


def list_flagged(pool, since: datetime, min_score: float = 0.0, limit: int = 10) -> dict[str, Any]:
    since = _dt(since, "since")
    try:
        min_score = float(min_score)
        limit = int(limit)
    except (TypeError, ValueError):
        raise ToolError("min_score must be a number and limit an integer")
    if not 0.0 <= min_score <= 1.0:
        raise ToolError("min_score must be between 0 and 1")
    limit = max(1, min(limit, MAX_LIMIT))
    rows = db.list_flagged_rows(pool, since, min_score, limit)
    items = [{"decision_id": str(r["decision_id"]),
              "event_time": r["event_time"].isoformat(),
              "amount": _r(r["amount"]), "score": _r(r["score"]),
              "is_fraud": r["is_fraud"]} for r in rows]
    # Return the count explicitly so the agent can cite it instead of counting rows itself
    # (a derived count is not grounded in any tool output).
    return {"count": len(items), "limit": limit, "items": items}


_TS = {"type": "string", "description": "ISO 8601 timestamp with timezone, e.g. 2013-09-02T10:00:00Z"}

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_stats",
        "description": ("Volume, flag rate and label-based precision/recall for ONE model version "
                        "over [since, until)."),
        "parameters": {
            "type": "object",
            "properties": {"model_version": {"type": "string"}, "since": _TS, "until": _TS},
            "required": ["model_version", "since", "until"],
        },
    },
    {
        "name": "compare_versions",
        "description": "The same metrics for two model versions a and b, side by side, from `since` onward.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "since": _TS},
            "required": ["a", "b", "since"],
        },
    },
    {
        "name": "list_flagged",
        "description": ("Flagged decisions since `since` with score >= min_score, highest score first. "
                        "Returns {count, limit, items}; count is the number of items returned "
                        "(capped at limit). is_fraud is null if no label has arrived yet."),
        "parameters": {
            "type": "object",
            "properties": {"since": _TS,
                           "min_score": {"type": "number", "description": "0 to 1"},
                           "limit": {"type": "integer", "description": f"max {MAX_LIMIT}"}},
            "required": ["since", "min_score", "limit"],
        },
    },
]

TOOLS = {"get_stats": get_stats, "compare_versions": compare_versions, "list_flagged": list_flagged}


def call_tool(pool, name: str, args: dict[str, Any]) -> Any:
    fn = TOOLS.get(name)
    if fn is None:
        raise ToolError(f"unknown tool {name!r}")
    try:
        return fn(pool, **args)
    except TypeError as e:
        raise ToolError(f"bad arguments for {name}: {e}")
