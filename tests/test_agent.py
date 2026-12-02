"""Agent tests with a scripted fake LLM and monkeypatched DB queries: no DB, no API key."""
import json
from datetime import datetime, timezone

import pytest

from src import db
from src.agent import runner, tools
from src.agent.llm import LLMResponse, ToolCall

CTX = "Context: test."
T0 = "2013-09-02T00:00:00Z"
T1 = "2013-09-02T06:00:00Z"
ROW = {"model_version": "v1", "volume": 1000, "flagged": 20, "labeled": 800, "pending_labels": 200,
       "tp": 10, "fp": 5, "fn": 5}


class FakeLLM:
    model = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat(self, messages, tools, system=None):
        self.calls.append({"n_messages": len(messages), "tools": bool(tools)})
        return self.script.pop(0)


def call(name="get_stats", **args):
    return LLMResponse(tool_calls=[ToolCall(name, args)])


def stop():
    """Tool-enabled turn in which the model stops calling tools (the runner then forces the final call)."""
    return LLMResponse(text="draft")


def final(answer="x", citations=(), caveats=()):
    return LLMResponse(text=json.dumps({"answer": answer, "citations": list(citations),
                                        "caveats": list(caveats)}))


@pytest.fixture(autouse=True)
def fake_db(monkeypatch):
    monkeypatch.setattr(db, "agent_stats", lambda pool, mv, s, u: ROW if mv == "v1" else None)
    seen = {}

    def rows(pool, since, min_score, limit):
        seen["limit"] = limit
        return [{"decision_id": "abc", "event_time": datetime(2013, 9, 2, tzinfo=timezone.utc),
                 "amount": 12.34567, "score": 0.987654, "is_fraud": None}]
    monkeypatch.setattr(db, "list_flagged_rows", rows)
    return seen


GS = dict(model_version="v1", since=T0, until=T1)


def test_happy_path_grounded():
    llm = FakeLLM([call(**GS), stop(), final("Volume 1000", [
        {"tool_call_id": "t1", "metric": "volume", "value": 1000},
        {"tool_call_id": "t1", "metric": "precision", "value": 0.6667}])])
    answer, trace = runner.ask("volume?", None, llm, CTX)
    assert trace.grounded and trace.ungrounded == []
    assert answer.citations[0].value == 1000
    assert trace.calls[0]["id"] == "t1" and trace.calls[0]["result"]["volume"] == 1000


def test_percentage_form_is_grounded():
    llm = FakeLLM([call(**GS), stop(), final("rate 2%", [{"tool_call_id": "t1", "metric": "flag_rate", "value": 2.0}])])
    _, trace = runner.ask("q", None, llm, CTX)
    assert trace.grounded


def test_fabricated_citation_not_grounded():
    llm = FakeLLM([call(**GS), stop(), final("Volume 999", [
        {"tool_call_id": "t1", "metric": "volume", "value": 999},
        {"tool_call_id": "t9", "metric": "volume", "value": 1000}])])
    _, trace = runner.ask("volume?", None, llm, CTX)
    assert not trace.grounded and len(trace.ungrounded) == 2


def test_tool_call_limit():
    llm = FakeLLM([call(**GS) for _ in range(6)] + [final("capped")])
    answer, trace = runner.ask("q", None, llm, CTX)
    assert len(trace.calls) == 5 and answer.answer == "capped"  # 6th rejected, forced final answer
    assert llm.calls[-1]["tools"] is False and len(llm.script) == 0


def test_five_calls_allowed():
    llm = FakeLLM([call(**GS) for _ in range(5)] + [stop(), final()])
    _, trace = runner.ask("q", None, llm, CTX)
    assert len(trace.calls) == 5


def test_invalid_json_retries_once():
    llm = FakeLLM([stop(), LLMResponse(text="not json"), final("ok")])
    answer, trace = runner.ask("q", None, llm, CTX)
    assert answer.answer == "ok" and trace.retries == 1
    assert llm.calls[2]["tools"] is False  # retry runs in JSON mode without tools


def test_invalid_json_twice_errors():
    llm = FakeLLM([stop(), LLMResponse(text="nope"), LLMResponse(text="still nope")])
    with pytest.raises(runner.AgentError) as e:
        runner.ask("q", None, llm, CTX)
    assert e.value.trace.valid_json is False


def test_final_call_is_tool_less_text_summary():
    seen = []

    class Spy(FakeLLM):
        def chat(self, messages, tools, system=None):
            seen.append((messages, tools))
            return super().chat(messages, tools, system)

    llm = Spy([call(**GS), stop(), final("Volume 1000", [{"tool_call_id": "t1", "metric": "volume", "value": 1000}])])
    runner.ask("volume?", None, llm, CTX)
    msgs, tools_ = seen[-1]
    assert tools_ == [] and [m["role"] for m in msgs] == ["user"]
    assert "t1" in msgs[0]["content"] and "get_stats" in msgs[0]["content"] and '"volume": 1000' in msgs[0]["content"]


def test_out_of_scope_refusal():
    llm = FakeLLM([stop(), final("I can't help with that; I only analyse fraud-decision metrics.")])
    answer, trace = runner.ask("what's the weather?", None, llm, CTX)
    assert answer.citations == [] and trace.calls == [] and trace.grounded


def test_tool_error_is_fed_back_not_raised():
    llm = FakeLLM([call(model_version="v1", since=T1, until=T0), stop(), final("bad window")])
    _, trace = runner.ask("q", None, llm, CTX)
    assert "error" in trace.calls[0]["result"]


def test_limit_clamped(fake_db):
    out = tools.list_flagged(None, since=T0, min_score=0.5, limit=500)
    assert fake_db["limit"] == 50
    assert out == {"count": 1, "limit": 50,
                   "items": [{"decision_id": "abc", "event_time": "2013-09-02T00:00:00+00:00",
                              "amount": 12.35, "score": 0.9877, "is_fraud": None}]}
    json.dumps(out)


def test_rounding_keeps_small_rates_and_amounts_precise():
    assert tools._r(0.0019560850103972085) == 0.001956   # 4 sig figs, not 0.002
    assert tools._r(349.08) == 349.08                    # amounts keep cents
    assert tools._r(0.52127659) == 0.5213
    assert tools._r(42) == 42


def test_since_after_until_rejected():
    with pytest.raises(tools.ToolError):
        tools.get_stats(None, "v1", T1, T0)
    with pytest.raises(tools.ToolError):
        tools.call_tool(None, "drop_tables", {})


def test_metrics_rounded_and_json_safe():
    out = tools.get_stats(None, "v1", T0, T1)
    assert out["precision"] == round(10 / 15, 4) and out["recall"] == round(10 / 15, 4)
    assert out["flag_rate"] == 0.02
    json.dumps(out)


def test_compare_versions_missing_version_graceful():
    out = tools.compare_versions(None, "v1", "v2", T0)
    assert out["a"]["volume"] == 1000 and out["b"]["volume"] == 0 and "note" in out["b"]
    assert out["b"]["precision"] is None


def test_ask_endpoint_with_fake_llm(client_nodb, monkeypatch):
    """Endpoint wiring: a fake pool object plus an injected LLM."""
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    client_nodb.app.state.pool = object()
    client_nodb.app.state.llm = FakeLLM([call(**GS), stop(), final("v", [
        {"tool_call_id": "t1", "metric": "volume", "value": 1000}])])
    monkeypatch.setattr(runner, "_context", lambda pool: CTX)
    try:
        r = client_nodb.post("/v1/ask", json={"question": "volume?"})
    finally:
        client_nodb.app.state.pool = None
        client_nodb.app.state.llm = None
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True and body["model"] == "fake"
    assert body["tool_calls"] == [{"id": "t1", "tool": "get_stats", "args": GS}]


def test_ask_503_when_llm_not_configured(client_nodb):
    client_nodb.app.state.pool = object()
    try:
        r = client_nodb.post("/v1/ask", json={"question": "hi"})
    finally:
        client_nodb.app.state.pool = None
    assert r.status_code == 503 and r.json() == {"detail": "LLM not configured"}


# --- grounding ---

def test_rounded_number_in_text_is_grounded():
    llm = FakeLLM([call(**GS), stop(), final("Precision is 0.67", [
        {"tool_call_id": "t1", "metric": "precision", "value": 0.6667}])])
    _, trace = runner.ask("q", None, llm, CTX)
    assert trace.grounded and trace.ungrounded_numbers == []
    assert trace.citation_modes[0]["mode"] == "metric"


def test_volume_cited_as_precision_is_ungrounded():
    llm = FakeLLM([call(**GS), stop(), final("Precision is 1000", [
        {"tool_call_id": "t1", "metric": "precision", "value": 1000}])])
    _, trace = runner.ask("q", None, llm, CTX)
    assert not trace.grounded and len(trace.ungrounded) == 1


def test_no_citations_with_numbers_is_ungrounded():
    llm = FakeLLM([call(**GS), stop(), final("Volume was 1000")])
    _, trace = runner.ask("q", None, llm, CTX)
    assert not trace.grounded and trace.uncited


def test_number_not_in_any_result_flagged():
    llm = FakeLLM([call(**GS), stop(), final("Volume 1000 and 77 frauds", [
        {"tool_call_id": "t1", "metric": "volume", "value": 1000}])])
    _, trace = runner.ask("q", None, llm, CTX)
    assert not trace.grounded and trace.ungrounded_numbers == [77.0]


def test_unknown_metric_falls_back_to_any_value():
    llm = FakeLLM([call(**GS), stop(), final("1000", [
        {"tool_call_id": "t1", "metric": "decisions_scored", "value": 1000}])])
    _, trace = runner.ask("q", None, llm, CTX)
    assert trace.grounded and trace.citation_modes[0]["mode"] == "any_value_fallback"


def test_nested_and_indexed_metric_paths():
    cmp_ = {"a": {"recall": 0.5, "volume": 10}, "b": {"recall": 0.25}}
    lst = [{"amount": 12.3457, "score": 0.9877}]
    calls = [{"id": "t1", "tool": "compare_versions", "args": {}, "result": cmp_},
             {"id": "t2", "tool": "list_flagged", "args": {}, "result": lst}]
    C = runner.Citation
    assert runner.citation_grounded(C(tool_call_id="t1", metric="a.recall", value=0.5), calls) == (True, "metric")
    assert runner.citation_grounded(C(tool_call_id="t1", metric="b.recall", value=0.5), calls)[0] is False
    assert runner.citation_grounded(C(tool_call_id="t2", metric="items[0].amount", value=12.3457), calls)[0]
    assert runner.citation_grounded(C(tool_call_id="t2", metric="items[0].score", value=12.3), calls)[0] is False


def test_text_numbers_ignore_timestamps_and_versions():
    nums = runner.text_numbers("v1-5b24b33a scored 1,000 on 2013-09-02T10:00:00Z, flag rate 2.5%")
    assert [n for n, _ in nums] == [1000.0, 2.5]
