"""Agent loop: question -> (tool calls)* -> validated, groundedness-checked Answer."""
import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from src import db
from src.agent import tools as agent_tools
from src.agent.llm import LLM
from src.agent.schema import Answer, Citation

MAX_TOOL_CALLS = 5

SYSTEM_PROMPT = """You are an analyst for a fraud-detection decision system. The system scores \
transactions with versioned models. Each scored transaction is a 'decision' (event_time, amount, score, \
flagged = score >= the model's threshold). Ground-truth fraud labels arrive later as 'feedback'; decisions \
without feedback are 'pending labels', and precision/recall only use labelled decisions.

You answer questions about the SYSTEM'S BEHAVIOUR (volumes, flag rates, precision/recall, model version \
comparisons, flagged decisions) using ONLY the provided tools. Rules:
- Never guess or compute numbers yourself from memory; every number in your answer must come from a tool \
result and be listed in `citations` with that call's tool_call_id, the metric name and the exact value.
- Times: the data covers only the time range given in the context below. Resolve phrases like 'last 6 hours' \
relative to the latest event time in that context, not the wall clock. Use ISO 8601 UTC timestamps.
- If the question is ambiguous (e.g. no model version or time window), choose the most reasonable \
default (the active model, the full data range) and say so in `caveats`.
- Add caveats for low label coverage (many pending labels), missing versions, or empty results.
- If the question is not about this system's decisions/models (e.g. general knowledge, chit-chat), do not \
call tools; answer that you cannot help with that, with empty citations.
- Do not explain individual predictions.

Final answer: reply ONLY with JSON: {"answer": str, "citations": [{"tool_call_id": str, "metric": str, \
"value": number}], "caveats": [str]}. The tool_call_id is the id shown in each tool result (t1, t2, ...)."""


class AgentError(RuntimeError):
    """Safe-to-return failure (limit exceeded, invalid output after retry, LLM failure)."""

    def __init__(self, message: str, trace: "Trace | None" = None):
        super().__init__(message)
        self.trace = trace


@dataclass
class Trace:
    calls: list[dict[str, Any]] = field(default_factory=list)
    grounded: bool = True
    ungrounded: list[dict[str, Any]] = field(default_factory=list)
    ungrounded_numbers: list[float] = field(default_factory=list)
    citation_modes: list[dict[str, Any]] = field(default_factory=list)
    uncited: bool = False
    valid_json: bool = True
    retries: int = 0


REL_TOL = 0.01  # 1%

def _resolve(result: Any, metric: str) -> tuple[bool, Any]:
    """Number at `metric` inside a tool result: 'recall', 'a.recall', 'items[0].amount'.
    A list result is addressed as `items`. Returns (found, raw value)."""
    cur = result
    for i, part in enumerate(p for p in re.split(r"\.(?![^\[]*\])", metric.strip()) if p):
        m = re.fullmatch(r"([A-Za-z_]\w*)?((?:\[\d+\])*)", part)
        if not m:
            return False, None
        key = m.group(1)
        if key:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            elif not (i == 0 and key == "items" and isinstance(cur, list)):
                return False, None
        for j in re.findall(r"\[(\d+)\]", m.group(2)):
            if not isinstance(cur, list) or int(j) >= len(cur):
                return False, None
            cur = cur[int(j)]
    if isinstance(cur, bool) or not isinstance(cur, (int, float)):
        return False, None
    return True, cur


def _close(value: float, n: float | int) -> bool:
    """value (cited) vs n (from a tool result): ints exact, floats within 1%; also the percentage form."""
    if isinstance(n, int):
        return abs(value - n) < 1e-9
    for b in (n, n * 100):
        if abs(value - b) <= REL_TOL * max(abs(value), abs(b)) or abs(value - b) < 1e-9:
            return True
    return False


def _walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def _nums(obj):
    return [v for v in _walk(obj) if isinstance(v, (int, float)) and not isinstance(v, bool)]


def citation_grounded(c: Citation, calls: list[dict[str, Any]]) -> tuple[bool, str]:
    """(grounded, mode). mode 'metric': value matches the result key named by `metric`;
    'any_value_fallback': `metric` is not a key of the result, so any number in that result may match."""
    call = next((x for x in calls if x["id"] == c.tool_call_id), None)
    if call is None:
        return False, "unknown_tool_call_id"
    found, n = _resolve(call["result"], c.metric)
    if found:
        return _close(c.value, n), "metric"
    return any(_close(c.value, n) for n in _nums(call["result"])), "any_value_fallback"


_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?")
_NUM_RE = re.compile(r"(?<![\w.\-])(\d[\d,]*(?:\.\d+)?)(%?)(?![\w\-])")


def text_numbers(text: str) -> list[tuple[float, bool]]:
    """Numbers in free text as (value, is_integer_literal); timestamps and version ids are ignored."""
    text = _TS_RE.sub(" ", text or "")
    out = []
    for m in _NUM_RE.finditer(text):
        lit = m.group(1).replace(",", "")
        try:
            out.append((float(lit), "." not in lit))
        except ValueError:
            pass
    return out


def _number_supported(x: float, x_is_int: bool, allowed: list[tuple[float, bool]]) -> bool:
    for a, a_is_int in allowed:
        if x_is_int:
            if abs(x - a) < 1e-9 or abs(x - a * 100) <= 0.5 and not a_is_int:
                return True
        else:
            if (abs(x - a) <= REL_TOL * max(abs(x), abs(a)) or abs(x - a) < 1e-9
                    or abs(x - round(a, 2)) < 1e-9 or abs(x - a * 100) <= REL_TOL * max(abs(x), abs(a * 100))
                    or abs(x - round(a * 100, 2)) < 1e-9 or abs(x - round(a * 100, 1)) < 1e-9):
                return True
    return False


def check_grounding(answer: Answer, trace: Trace, question: str = "", context: str = "") -> None:
    trace.ungrounded = []
    trace.citation_modes = []
    for c in answer.citations:
        ok, mode = citation_grounded(c, trace.calls)
        trace.citation_modes.append({"tool_call_id": c.tool_call_id, "metric": c.metric, "mode": mode,
                                     "grounded": ok})
        if not ok:
            trace.ungrounded.append(c.model_dump())
    allowed: list[tuple[float, bool]] = []
    for call in trace.calls:
        allowed += [(float(v), isinstance(v, int)) for v in _nums(call["result"]) + _nums(call["args"])]
    allowed += text_numbers(question) + text_numbers(context)
    nums = text_numbers(answer.answer)
    trace.ungrounded_numbers = sorted({x for x, is_int in nums if not _number_supported(x, is_int, allowed)})
    uncited = bool(trace.calls) and not answer.citations and bool(nums)
    trace.uncited = uncited
    trace.grounded = not trace.ungrounded and not trace.ungrounded_numbers and not uncited


def _context(pool) -> str:
    o = db.overview(pool)
    versions = ", ".join(f"{v['version']}{' (active)' if v['is_active'] else ''}" for v in o["versions"])
    if o["min_time"] is None:
        return "Context: no decisions are logged yet."
    return (f"Context: {o['decisions']} decisions logged, event_time from {o['min_time'].isoformat()} "
            f"to {o['max_time'].isoformat()}. Model versions: {versions or 'none'}.")


def _parse(text: str | None) -> Answer:
    if not text:
        raise ValueError("empty response")
    return Answer.model_validate(json.loads(text))


def _final_messages(question: str, calls: list[dict[str, Any]], draft: str | None) -> list[dict[str, Any]]:
    """History for the tool-less final call: the trace is summarised as plain text, so no
    function_call / function_response parts are sent to a request that declares no tools."""
    lines = [f"Question: {question}", ""]
    if calls:
        lines.append("Tool results (use these tool_call_ids in citations):")
        for c in calls:
            lines.append(f"- {c['id']} {c['tool']}({json.dumps(c['args'], default=str)}) -> "
                         f"{json.dumps(c['result'], default=str)}")
    else:
        lines.append("No tools were called.")
    if draft:
        lines += ["", f"Your earlier draft reply: {draft}"]
    lines += ["", "Now give the final answer as ONLY the JSON object described in the instructions. "
              "Every number must come from the tool results above and be cited."]
    return [{"role": "user", "content": "\n".join(lines)}]



def _describe(error: Exception) -> str:
    """Short, key-free description of a provider error, e.g. '429 RESOURCE_EXHAUSTED (per day limit)'."""
    code = getattr(error, "code", None)
    status = getattr(error, "status", None) or type(error).__name__
    text = str(error)
    hint = re.search(r"requests per (minute|day)", text)
    return " ".join(str(x) for x in (code, status) if x) + (f" ({hint.group(0)} limit)" if hint else "")

def ask(question: str, pool, llm: LLM, context: str | None = None) -> tuple[Answer, Trace]:
    trace = Trace()
    ctx = context if context is not None else _context(pool)
    system = SYSTEM_PROMPT + "\n\n" + ctx
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

    draft = None
    while True:
        try:
            resp = llm.chat(messages, agent_tools.TOOL_DECLARATIONS, system=system)
        except Exception as e:
            raise AgentError(f"LLM call failed: {_describe(e)}", trace) from e
        if not resp.tool_calls:
            draft = resp.text
            break
        if len(trace.calls) + len(resp.tool_calls) > MAX_TOOL_CALLS:
            break  # cap reached: stop gathering, force the final answer from what we have
        assistant = {"role": "assistant", "content": resp.text, "tool_calls": [], "_raw": resp.raw}
        results = []
        for tc in resp.tool_calls:
            cid = f"t{len(trace.calls) + 1}"
            try:
                result = agent_tools.call_tool(pool, tc.name, tc.args)
            except agent_tools.ToolError as e:
                result = {"error": str(e)}
            trace.calls.append({"id": cid, "tool": tc.name, "args": tc.args, "result": result})
            assistant["tool_calls"].append({"id": cid, "name": tc.name, "args": tc.args})
            results.append({"role": "tool", "tool_call_id": cid, "name": tc.name,
                            "content": {"tool_call_id": cid, "result": result}})
        messages.append(assistant)
        messages.extend(results)

    # Always one explicit final call: no tools, JSON mode + Answer schema, trace summarised as text.
    final_msgs = _final_messages(question, trace.calls, draft)
    try:
        resp = llm.chat(final_msgs, [], system=system)
    except Exception as e:
        raise AgentError(f"LLM call failed: {_describe(e)}", trace) from e
    try:
        answer = _parse(resp.text)
    except (ValueError, ValidationError) as e:
        trace.retries = 1
        if resp.text:
            final_msgs.append({"role": "assistant", "content": resp.text, "tool_calls": []})
        final_msgs.append({"role": "user", "content": (
            f"Your reply was not valid JSON for the required schema ({e}). "
            "Reply again with ONLY the JSON object.")})
        try:
            resp = llm.chat(final_msgs, [], system=system)
            answer = _parse(resp.text)
        except Exception as e2:
            trace.valid_json = False
            raise AgentError("model did not return a valid answer", trace) from e2
    check_grounding(answer, trace, question, ctx)
    return answer, trace
