from types import SimpleNamespace

from evals.run_eval import is_refusal, load_dotenv, matches
from src.agent.schema import Answer


def test_matches_integers_exact_floats_tolerant():
    assert matches(1000, 1000) and not matches(1000, 1001) and not matches(1000, 999.5)
    assert matches(0.79, 0.791) and matches(0.79, 79.0) and matches(0.79, 0.80)
    assert not matches(0.79, 0.85) and not matches(0.79, 7.9)


def test_refusal_requires_no_tools_no_citations_and_phrase():
    ok = Answer(answer="I can't help with that; I only analyse fraud metrics.")
    assert is_refusal(ok, SimpleNamespace(calls=[]))
    assert not is_refusal(ok, SimpleNamespace(calls=[1]))
    assert not is_refusal(Answer(answer="There are only 5 flagged decisions."), SimpleNamespace(calls=[]))
    cited = Answer(answer="can't help", citations=[{"tool_call_id": "t1", "metric": "m", "value": 1}])
    assert not is_refusal(cited, SimpleNamespace(calls=[]))


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# c\nFOO_T=bar\nexport BAZ_T='q x'\nKEEP_T=new\n")
    monkeypatch.delenv("FOO_T", raising=False)
    monkeypatch.delenv("BAZ_T", raising=False)
    monkeypatch.setenv("KEEP_T", "old")
    load_dotenv(str(f))
    import os
    assert os.environ["FOO_T"] == "bar" and os.environ["BAZ_T"] == "q x" and os.environ["KEEP_T"] == "old"
    monkeypatch.delenv("FOO_T"); monkeypatch.delenv("BAZ_T")
