"""Gemini contents conversion (no network, no API key)."""
from src.agent.llm import GeminiLLM


def _llm():
    return GeminiLLM.__new__(GeminiLLM)  # skip client construction


def test_parallel_tool_results_merged_into_one_content():
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "name": "get_stats", "args": {"a": 1}},
            {"id": "t2", "name": "list_flagged", "args": {"b": 2}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "get_stats", "content": {"result": {"volume": 1}}},
        {"role": "tool", "tool_call_id": "t2", "name": "list_flagged", "content": {"result": []}},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t3", "name": "get_stats", "args": {}}]},
        {"role": "tool", "tool_call_id": "t3", "name": "get_stats", "content": {"result": {}}},
    ]
    contents = _llm()._contents(msgs)
    assert [c.role for c in contents] == ["user", "model", "user", "model", "user"]
    assert len(contents[1].parts) == 2 and all(p.function_call for p in contents[1].parts)
    fr = contents[2].parts
    assert len(fr) == 2 and [p.function_response.name for p in fr] == ["get_stats", "list_flagged"]
    assert len(contents[4].parts) == 1


def test_retry_on_503_then_success(monkeypatch):
    from src.agent import llm as mod

    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    calls = {"n": 0}

    class Err(Exception):
        code = 503

    class Models:
        def generate_content(self, **kw):
            calls["n"] += 1
            if calls["n"] < 3:
                raise Err()
            return SimpleNamespace(candidates=[])

    from types import SimpleNamespace
    g = _llm()
    g.model = "m"
    g._client = SimpleNamespace(models=Models())
    out = g.chat([{"role": "user", "content": "q"}], [], system="s")
    assert calls["n"] == 3 and out.text is None


def test_retry_delay_honours_gemini_hint_and_backs_off():
    from src.agent.llm import MAX_RETRY_WAIT_S, retry_delay

    hinted = Exception("429 RESOURCE_EXHAUSTED ... Please retry in 29.2s.")
    assert retry_delay(hinted, 0) == 30.2
    assert retry_delay(Exception("retry in 500s"), 0) == MAX_RETRY_WAIT_S
    assert [retry_delay(Exception("503 overloaded"), a) for a in range(3)] == [2.0, 4.0, 8.0]
