#!/usr/bin/env python3
"""E2-long, multi-needle variant: does recall degrade with depth and length?

Design
------
Take InfiniteBench kv_retrieval samples (each ~2,500 UUID pairs, ~125K tokens),
merge `scale` of them into one JSON context, and place K target keys at K
different fractional depths. The question asks for all K values at once, so a
single call yields K per-depth observations.

Two manipulations, crossed:
  * depth  -- within a call, where each needle sits (0.1 .. 0.9)
  * scale  -- how long the context is (1x ~125K, 2x ~250K, 4x ~500K tokens)

A decline in per-needle accuracy with depth (or an amplified decline at larger
scale) is evidence of distance decay; flatness is evidence against it.

Usage
-----
    export E2_API_KEY=sk-...
    python3 experiments/e2_multineedle.py --scales 1 2 4 --groups 5 \
        --needles 4 --workers 4 --outdir results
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
FIELDS = ["group", "scale", "n_pairs", "needle_idx", "depth", "key", "expected",
          "answer", "correct", "input_tokens", "cached_tokens", "output_tokens",
          "latency_ms", "error"]


def load_all() -> list[dict]:
    return [json.loads(l) for l in DATA.open()]


def parse_pairs(ctx: str):
    m = re.search(r"JSON data:\s*(\{.*\})", ctx, re.S)
    return json.loads(m.group(1)) if m else None


def build(samples: list[dict], scale: int, needles: int, depth_lo: float,
          depth_hi: float, rng: random.Random):
    merged: dict[str, str] = {}
    for s in samples[:scale]:
        obj = parse_pairs(s["context"])
        if obj:
            merged.update(obj)
    keys = list(merged.keys())
    targets = rng.sample(keys, needles)
    tset = set(targets)
    rest = [(k, v) for k, v in merged.items() if k not in tset]

    depths = [depth_lo + (depth_hi - depth_lo) * i / (needles - 1) for i in range(needles)]
    # insert from the deepest position first so earlier indices stay valid
    order = sorted(zip(depths, targets), key=lambda x: -x[0])
    for d, k in order:
        pos = min(len(rest), int(round(d * len(rest))))
        rest.insert(pos, (k, merged[k]))

    payload = "{" + ", ".join(f'"{k}": "{v}"' for k, v in rest) + "}"
    context = "JSON data:\n" + payload
    keylist = ", ".join(f'"{t}"' for t in targets)
    question = (f"\nFind the values for these keys: {keylist}. "
                f"Answer with the {needles} values separated by commas, in the "
                f"same order as the keys, and nothing else.")
    prompt = context + "\n" + question
    expected = [merged[t] for t in targets]
    return prompt, list(zip(depths, targets, expected)), len(rest)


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
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--groups", type=int, default=5, help="groups (calls) per scale")
    ap.add_argument("--needles", type=int, default=4)
    ap.add_argument("--depth-lo", type=float, default=0.1)
    ap.add_argument("--depth-hi", type=float, default=0.9)
    ap.add_argument("--base-url", default=os.environ.get("E2_BASE_URL", "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("E2_MODEL", "deepseek-flash"))
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--api-key", default=os.environ.get("E2_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--outfile", default="e2_multineedle_raw.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pool = load_all()
    rng.shuffle(pool)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / args.outfile

    # build jobs (each job = one call, produces `needles` rows)
    jobs = []
    for scale in args.scales:
        for g in range(args.groups):
            start = (g * scale) % max(1, len(pool) - scale)
            samples = pool[start:start + scale]
            if len(samples) < scale:
                continue
            prompt, placements, n_pairs = build(samples, scale, args.needles,
                                                args.depth_lo, args.depth_hi, rng)
            jobs.append((g, scale, prompt, placements, n_pairs))

    print(f"Jobs (calls): {len(jobs)}  across scales {args.scales}")
    est = sum((s * 125_000) for s in args.scales for _ in range(args.groups)) / 1e6 * 1.0
    print(f"Rough input-token estimate: ~{est:.1f}M -> ~¥{est:.1f} at flash idle price")

    client = None
    if not args.dry_run:
        if not args.api_key:
            print("ERROR: set E2_API_KEY or --dry-run")
            return 2
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=300)

    fh = out.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def work(job):
        g, scale, prompt, placements, n_pairs = job
        if args.dry_run:
            rows = []
            for idx, (d, k, exp) in enumerate(placements):
                rows.append({"group": g, "scale": scale, "n_pairs": n_pairs,
                             "needle_idx": idx, "depth": round(d, 3), "key": k,
                             "expected": exp, "answer": "", "correct": None,
                             "error": "DRY_RUN"})
            return rows
        res = call(client, args.model, args.provider, prompt, args.max_tokens)
        rows = []
        for idx, (d, k, exp) in enumerate(placements):
            row = {"group": g, "scale": scale, "n_pairs": n_pairs, "needle_idx": idx,
                   "depth": round(d, 3), "key": k, "expected": exp, "error": ""}
            if res["ok"]:
                row.update({"answer": res["answer"], "input_tokens": res["input_tokens"],
                            "cached_tokens": res["cached_tokens"],
                            "output_tokens": res["output_tokens"],
                            "latency_ms": res["latency_ms"],
                            "correct": int(exp in res["answer"])})
            else:
                row.update({"error": res["error"], "latency_ms": res["latency_ms"]})
            rows.append(row)
        return rows

    total = len(jobs); done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            for row in fut.result():
                w.writerow(row)
            fh.flush(); done += 1
            print(f"[{done}/{total}] scale={row['scale']} done", flush=True)
    fh.close()
    print(f"\nWrote rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
