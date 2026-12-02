import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, create_model
from xgboost import XGBClassifier

from src import db

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")

FEATURE_FIELDS = {f"V{i}": (float, ...) for i in range(1, 29)}
FEATURE_FIELDS["Amount"] = (float, Field(ge=0))
FEATURE_FIELDS["event_time"] = (datetime | None, None)  # replay supplies it; default is now (UTC)

Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(allow_inf_nan=False, extra="forbid"),
    **FEATURE_FIELDS,
)


class Feedback(BaseModel):
    is_fraud: bool
    source: str = Field(default="replay", max_length=50)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)
    with open(os.path.join(model_dir, "model_meta.json")) as f:
        app.state.meta = json.load(f)
    model = XGBClassifier()
    model.load_model(os.path.join(model_dir, "model.json"))
    app.state.model = model

    url = os.environ.get("DATABASE_URL")
    if url:
        app.state.pool = db.make_pool(url)
        db.init_db(app.state.pool)
        app.state.model_version_id = db.register_model(app.state.pool, app.state.meta)
    else:
        app.state.pool = None
        app.state.model_version_id = None
    yield
    if app.state.pool is not None:
        app.state.pool.close()


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


def require_pool(request: Request):
    pool = request.app.state.pool
    if pool is None:
        raise HTTPException(status_code=503, detail="database not configured")
    return pool


@app.post("/v1/score")
def score(transaction: Transaction, request: Request):
    state = request.app.state
    require_pool(request)
    meta = state.meta
    start = time.perf_counter()
    row = transaction.model_dump()
    event_time = row.pop("event_time") or datetime.now(timezone.utc)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    df = pd.DataFrame([row])[meta["feature_names"]]
    value = float(state.model.predict_proba(df)[0][1])
    latency_ms = round((time.perf_counter() - start) * 1000)
    flagged = value >= meta["threshold"]
    decision_id = uuid4()
    db.insert_decision(
        state.pool, decision_id=decision_id, model_version_id=state.model_version_id,
        event_time=event_time, amount=row["Amount"], features=row, score=value,
        flagged=flagged, latency_ms=latency_ms,
    )
    return {
        "decision_id": decision_id,
        "model_version": meta["model_version"],
        "score": value,
        "flagged": flagged,
        "threshold": meta["threshold"],
    }


@app.post("/v1/decisions/{decision_id}/feedback")
def feedback(decision_id: UUID, body: Feedback, request: Request):
    if not db.insert_feedback(require_pool(request), decision_id, body.is_fraud, body.source):
        raise HTTPException(status_code=404, detail="decision not found")
    return {"decision_id": decision_id, "is_fraud": body.is_fraud}


@app.get("/v1/stats")
def stats(request: Request, model_version: str | None = None,
          since: datetime | None = None, until: datetime | None = None):
    pool = require_pool(request)
    return {
        "hourly": db.hourly_stats(pool, model_version, since, until),
        "by_version": db.version_metrics(pool, model_version, since, until),
    }


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_version": request.app.state.meta["model_version"],
        "db": ("disabled" if request.app.state.pool is None
               else "ok" if db.ping(request.app.state.pool) else "error"),
    }


@app.get("/")
def root():
    return {"status": "API is running"}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.post("/v1/ask")
def ask_endpoint(body: AskRequest, request: Request):
    from src.agent import runner
    from src.agent.llm import GeminiLLM

    pool = require_pool(request)
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(status_code=503, detail="LLM not configured")
    llm = getattr(request.app.state, "llm", None) or GeminiLLM()
    try:
        answer, trace = runner.ask(body.question, pool, llm)
    except runner.AgentError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return {
        "answer": answer.model_dump(),
        "grounded": trace.grounded,
        "ungrounded_numbers": trace.ungrounded_numbers,
        "tool_calls": [{"id": c["id"], "tool": c["tool"], "args": c["args"]} for c in trace.calls],
        "model": llm.model,
    }
