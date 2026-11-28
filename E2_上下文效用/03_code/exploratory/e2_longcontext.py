#!/usr/bin/env python3
"""E2-long: distance decay at long context, using InfiniteBench kv_retrieval.

Design
------
Each InfiniteBench kv_retrieval sample is a long JSON of ~2,500 key-value pairs
(~125K tokens) with a question asking for the value of one key. We hold the
*content* fixed and move the target key-value pair to a controlled fractional
depth, so the only thing that changes across conditions is the distance between
the target and the question. This isolates distance from content — the confound
the plan warns about.

    depth 0.0  target is the first pair
    depth 0.5  target is in the middle
    depth 0.9  target is the last pair

Accuracy is then read off against depth; a decline is evidence of distance decay,
flatness is evidence against it.

Cost note: each call carries the full context (~125K tokens). With distinct
contexts mostly uncached, budget ~¥0.125 per call at DeepSeek flash idle price.

Usage
-----
    export E2_API_KEY=sk-...
    python3 experiments/e2_longcontext.py --samples 5 --depths 10 \
        --workers 8 --outdir results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "infinitebench_kv.jsonl"

FIELDS = ["sample_id", "condition", "depth", "n_pairs", "input_tokens",
          "cached_tokens", "output_tokens", "latency_ms", "answer",
          "expected", "correct", "error"]


def load_samples(n: int, seed: int) -> list[dict]:
    rows = []
    with DATA.open() as fh:
        for line in fh:
            rows.append(json.loads(line))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def parse_pairs(ctx: str):
    m = re.search(r"JSON data:\s*(\{.*\})", ctx, re.S)
    if not m:
        return None, None
    obj = json.loads(m.group(1))
    return obj, ("JSON data:\n" + m.group(1))


def build_at_depth(sample: dict, depth: float) -> tuple[str, str] | None:
    """Re-serialize the JSON with the target pair moved to `depth` (0..1)."""
    qkey = re.search(r'Key: "([^"]+)"', sample["input"]).group(1)
    obj, _ = parse_pairs(sample["context"])
    if obj is None or qkey not in obj:
        return None
    items = [(k, v) for k, v in obj.items() if k != qkey]
    target = (qkey, obj[qkey])
    pos = int(round(depth * len(items)))
    pos = max(0, min(pos, len(items)))
    items.insert(pos, target)
    payload = "{" + ", ".join(f'"{k}": "{v}"' for k, v in items) + "}"
    context = "JSON data:\n" + payload
    prompt = (context + "\n" + sample["input"] +
              "\nAnswer with ONLY the value string, nothing else.")
    return prompt, target[1]


def call(client, model, provider, prompt, max_tokens):
    t0 = time.time()
    kw = dict(model=model, messages=[{"role": "user", "content": prompt}],
              temperature=0.0, max_tokens=max_tokens)
    p = (provider or "").lower()
    if "deepseek" in p:
        kw["extra_body"] = {"thinking": {"type": "disabled"}}
    elif "qwen" in p or "dashscope" in p:
        kw["extra_body"] = {"enable_thinking": False}
    try:
        r = client.chat.completions.create(**kw)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc), "latency_ms": (time.time() - t0) * 1000}
    u = getattr(r, "usage", None)
    return {"ok": True, "answer": (r.choices[0].message.content or "").strip(),
            "input_tokens": getattr(u, "prompt_tokens", None),
            "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None),
            "output_tokens": getattr(u, "completion_tokens", None),
            "latency_ms": (time.time() - t0) * 1000}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--depths", type=int, default=10, help="number of depth levels")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--base-url", default=os.environ.get("E2_BASE_URL", "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("E2_MODEL", "deepseek-flash"))
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--api-key", default=os.environ.get("E2_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--outfile", default="e2_long_raw.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    samples = load_samples(args.samples, args.seed)
    print(f"Loaded {len(samples)} kv_retrieval samples")
    depths = [round(i / max(1, args.depths - 1), 3) for i in range(args.depths)]

    client = None
    if not args.dry_run:
        if not args.api_key:
            print("ERROR: set E2_API_KEY or --dry-run", flush=True)
            return 2
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=180)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / args.outfile
    fh = out.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()

    jobs = []
    for si, s in enumerate(samples):
        for d in depths:
            b = build_at_depth(s, d)
            if b:
                jobs.append((si, d, b[0], b[1]))

    total, done = len(jobs), 0
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def work(job):
        si, d, prompt, expected = job
        if args.dry_run:
            return {"sample_id": si, "condition": f"depth_{d}", "depth": d,
                    "n_pairs": 2500, "answer": "", "expected": expected,
                    "correct": None, "error": "DRY_RUN"}
        res = call(client, args.model, args.provider, prompt, args.max_tokens)
        row = {"sample_id": si, "condition": f"depth_{d}", "depth": d,
               "n_pairs": 2500, "error": ""}
        if res["ok"]:
            row.update({"input_tokens": res["input_tokens"], "cached_tokens": res["cached_tokens"],
                        "output_tokens": res["output_tokens"], "latency_ms": res["latency_ms"],
                        "answer": res["answer"], "expected": expected,
                        "correct": int(expected in res["answer"])})
        else:
            row.update({"error": res["error"], "latency_ms": res["latency_ms"]})
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            row = fut.result()
            w.writerow(row); fh.flush(); done += 1
            if done % 10 == 0 or done == total:
                print(f"[{done}/{total}] depth={row['depth']} correct={row.get('correct')}", flush=True)
    fh.close()
    print(f"\nWrote {done} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
