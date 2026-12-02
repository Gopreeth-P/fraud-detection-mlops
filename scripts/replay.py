"""Replay the held-out, later-in-time test slice through the API.

Pass 1 posts every transaction to /v1/score in Time order (event_time = base + Time seconds).
Pass 2 posts the true labels to /feedback for a seeded fraction, so some stay pending.
"""
import argparse
import asyncio
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data import load_data, time_split  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASE_TS = datetime(2013, 9, 1, tzinfo=timezone.utc)  # the dataset covers two days of Sept 2013
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


async def run(args) -> None:
    df = load_data(args.data)
    test = time_split(df)[2]
    if args.limit:
        test = test.iloc[: args.limit]
    labels = test["Class"].tolist()
    payloads = [
        {**{c: float(r[c]) for c in FEATURES},
         "event_time": (BASE_TS + timedelta(seconds=float(r["Time"]))).isoformat()}
        for _, r in test.iterrows()
    ]
    sem = asyncio.Semaphore(args.concurrency)
    ids: list[str | None] = [None] * len(payloads)
    outcomes: Counter = Counter()
    limits = httpx.Limits(max_connections=args.concurrency)

    async with httpx.AsyncClient(base_url=args.base_url, timeout=30, limits=limits) as client:
        async def score(i: int) -> None:
            async with sem:
                r = await client.post("/v1/score", json=payloads[i])
            if r.status_code == 200:
                body = r.json()
                ids[i] = body["decision_id"]
                outcomes["flagged" if body["flagged"] else "not_flagged"] += 1
            else:
                outcomes[f"score_http_{r.status_code}"] += 1

        # chunks keep rows roughly in Time order while still allowing concurrency
        for s in range(0, len(payloads), args.concurrency * 8):
            await asyncio.gather(*(score(i) for i in range(s, min(s + args.concurrency * 8, len(payloads)))))

        rng = random.Random(args.seed)
        to_label = [i for i, d in enumerate(ids) if d and rng.random() < args.label_fraction]

        async def label(i: int) -> None:
            async with sem:
                r = await client.post(f"/v1/decisions/{ids[i]}/feedback",
                                      json={"is_fraud": bool(labels[i]), "source": "replay"})
            outcomes["labeled" if r.status_code == 200 else f"feedback_http_{r.status_code}"] += 1

        await asyncio.gather(*(label(i) for i in to_label))

        scored = sum(1 for d in ids if d)
        print(f"replayed {len(payloads)} rows, scored {scored}, labelled {len(to_label)}, "
              f"pending {scored - len(to_label)}")
        print("outcomes:", dict(outcomes))
        stats = await client.get("/v1/stats")
        print(json.dumps(stats.json(), indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--data", default=os.path.join(ROOT, "data", "creditcard.csv"))
    p.add_argument("--limit", type=int, default=0, help="rows to replay (0 = whole test slice)")
    p.add_argument("--label-fraction", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=16)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
