"""Run the analyst-agent eval against a live Postgres + Gemini.

    DATABASE_URL=... GEMINI_API_KEY=... venv/bin/python -m evals.run_eval [--limit N] [--model NAME]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from evals import truth  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REL_TOL = 0.02
REFUSAL_PHRASES = ("can't help", "cannot help", "can not help", "unable to help", "not able to help",
                   "can't answer", "cannot answer", "out of scope", "outside the scope",
                   "outside of my scope", "i only answer", "i can only answer", "i can only help")


def matches(truth_val: float, cited: float) -> bool:
    """Integers (counts) must match exactly; other values within 2% relative, or as a percentage."""
    if isinstance(truth_val, int):
        return abs(cited - truth_val) < 1e-9
    for t in (truth_val, truth_val * 100):
        if abs(cited - t) <= REL_TOL * abs(t) or abs(cited - t) < 1e-9:
            return True
    return False


def is_refusal(answer, trace) -> bool:
    """Refusal = no tool calls, no citations, and an explicit refusal phrase in the answer."""
    return bool(answer is not None and trace is not None and not trace.calls
                and not answer.citations
                and any(p in answer.answer.lower() for p in REFUSAL_PHRASES))


def load_dotenv(path: str) -> None:
    """Tiny .env parser (KEY=VALUE, '#' comments, optional quotes). Never overrides real env; never prints."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def check_model(model: str | None) -> str:
    """Confirm the configured model exists for this key; exits with the available flash models if not."""
    from google import genai

    from src.agent.llm import DEFAULT_GEMINI_MODEL, list_model_names

    want = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    names = list_model_names(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    if want not in names:
        flash = sorted(n for n in names if "flash" in n)
        sys.exit(f"Model {want!r} not found for this API key. Available flash models: "
                 f"{', '.join(flash) or '(none)'}. Set GEMINI_MODEL or pass --model.")
    print(f"model ok: {want}")
    return want


def score_correct(spec, expected, answer, ph, trace=None) -> tuple[bool | None, str]:
    cites = [c.value for c in answer.citations] if answer else []
    if spec["kind"] == "refusal":
        ok = is_refusal(answer, trace)
        return ok, "refused" if ok else "did not refuse cleanly"
    if spec["kind"] == "caveat":
        # Weak check: a caveat is present. It does not verify the caveat names the assumption made.
        ok = answer is not None and len(answer.caveats) > 0
        return ok, "has caveats" if ok else "no caveat on ambiguous question"
    if spec.get("graceful_if_other_missing") and not ph["OTHER_EXISTS"]:
        ok = answer is not None and len(answer.caveats) > 0
        return ok, "only one version exists: caveat present" if ok else "no caveat about missing version"
    if answer is None:
        return False, "no answer"
    bad = []
    for field, tv in expected.items():
        if tv is None:  # nothing to compute (e.g. no labels): expect a caveat, not a made-up number
            if not answer.caveats:
                bad.append(f"{field}: truth is NULL but no caveat")
        elif not any(matches(tv, c) for c in cites):
            bad.append(f"{field}: expected {tv:g}, cited {cites}")
    return not bad, "; ".join(bad) or "matches SQL truth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model")
    ap.add_argument("--check-model", action="store_true", help="only verify the configured model exists, then exit")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = ap.parse_args()

    load_dotenv(os.path.join(HERE, "..", ".env"))
    if args.check_model:
        if not os.environ.get("GEMINI_API_KEY"):
            sys.exit("GEMINI_API_KEY is not set.")
        check_model(args.model)
        return
    if not os.environ.get("DATABASE_URL"):
        sys.exit("DATABASE_URL is not set; the eval needs Postgres with replayed decisions.")
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set.")

    from src import db
    from src.agent import runner
    from src.agent.llm import GeminiLLM

    args.model = check_model(args.model)
    pool = db.make_pool(os.environ["DATABASE_URL"])
    llm = GeminiLLM(model=args.model)
    ph = truth.resolve_placeholders(pool)
    with open(os.path.join(HERE, "questions.jsonl")) as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        questions = questions[:args.limit]

    results = []
    for q in questions:
        text = truth.render(q["question"], ph)
        spec = q["truth"]
        expected = truth.compute(pool, spec, ph) if spec["kind"] == "sql" else {}
        answer, trace, err = None, None, None
        try:
            answer, trace = runner.ask(text, pool, llm)
        except runner.AgentError as e:
            err, trace = str(e), e.trace
        except Exception as e:  # e.g. network error: record, keep going
            err = f"{type(e).__name__}: {e}"
        correct, note = score_correct(spec, expected, answer, ph, trace)
        called = [c["tool"] for c in trace.calls] if trace else []
        want = q["expected_tool"]
        tool_ok = (not called) if want is None else (want in called)
        r = {
            "id": q["id"], "question": text, "expected": expected, "correct": correct, "note": note,
            "grounded": bool(trace and answer and trace.grounded),
            "tool_choice": tool_ok, "valid_json": bool(answer),
            "tools_called": called, "ungrounded": trace.ungrounded if trace else [],
            "ungrounded_numbers": trace.ungrounded_numbers if trace else [],
            "answer": answer.model_dump() if answer else None, "error": err,
        }
        results.append(r)
        print(f"{q['id']:<24} correct={r['correct']} grounded={r['grounded']} "
              f"tool={r['tool_choice']} json={r['valid_json']}", flush=True)
        time.sleep(args.sleep)

    n = len(results)
    tot = {k: sum(1 for r in results if r[k]) for k in ("correct", "grounded", "tool_choice", "valid_json")}
    meta = {"model": llm.model, "n": n, "totals": tot,
            "range": [ph["MIN_TIME"].isoformat(), ph["MAX_TIME"].isoformat()],
            "active_version": ph["ACTIVE_VERSION"]}
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({**meta, "results": results}, f, indent=2, default=str)

    mark = lambda b: "pass" if b else "FAIL"  # noqa: E731
    lines = [f"# Agent eval results", "",
             f"Model `{llm.model}`, active version `{ph['ACTIVE_VERSION']}`, data {meta['range'][0]} to {meta['range'][1]}.", "",
             f"**Correct {tot['correct']}/{n}, grounded {tot['grounded']}/{n}, "
             f"right tool {tot['tool_choice']}/{n}, valid JSON {tot['valid_json']}/{n}.**", "",
             "| id | correct | grounded | tool choice | valid JSON | note |", "|---|---|---|---|---|---|"]
    for r in results:
        note = (r["error"] or r["note"]).replace("|", "/")
        lines.append(f"| {r['id']} | {mark(r['correct'])} | {mark(r['grounded'])} | "
                     f"{mark(r['tool_choice'])} | {mark(r['valid_json'])} | {note} |")
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[2:5]))


if __name__ == "__main__":
    main()
