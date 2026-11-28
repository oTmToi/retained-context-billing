#!/usr/bin/env python3
"""E2 agent runner: tool-loop tasks with observation ablation + constraint.

Produces one CSV row per run with the plan's agent metrics:
  success   -- all observed values written correctly (success-rate channel)
  violation -- the early constraint was broken (violation channel)
  steps     -- number of tool calls

Distance channel: each observation is stated at its own position; removing
observation j (drop_obs=j) is the ablation, and its distance is measured from
that turn to the question. `drop_constraint` removes the constraint to measure
its contribution to the violation channel.

Usage
-----
    export DASH_API_KEY=sk-...
    python3 agent_runner.py --n 30 --reps 1 --outdir results
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_env as A

FIELDS = ["task_id", "constraint_kw", "variant", "obs_dropped", "n_obs",
          "success", "violation", "steps", "input_tokens", "output_tokens",
          "latency_ms", "error", "timestamp"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="number of tasks")
    ap.add_argument("--n-obs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--model", default="qwen-turbo")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--provider", default="dashscope")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--outfile", default="e2_agent_raw.csv")
    ap.add_argument("--variants", default="full,drop0,drop1,drop2,drop3,dropc",
                    help="full | dropK (K-th observation) | dropc (constraint)")
    args = ap.parse_args()

    key = os.environ.get("DASH_API_KEY") or os.environ.get("E2_API_KEY")
    if not key:
        print("ERROR: set DASH_API_KEY", file=sys.stderr); return 2
    from openai import OpenAI

    tasks = A.load_agent_tasks(n=args.n, n_obs=args.n_obs, seed=args.seed)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / args.outfile

    jobs = [(t, v, rep) for t in tasks for v in variants for rep in range(args.reps)]
    print(f"Tasks: {len(tasks)}  variants: {len(variants)}  jobs: {len(jobs)}")

    def work(job):
        t, v, rep = job
        client = OpenAI(api_key=key, base_url=args.base_url, timeout=180)
        drop_obs, drop_c = -1, False
        if v.startswith("drop") and v[4:].isdigit():
            drop_obs = int(v[4:])
        elif v == "dropc":
            drop_c = True
        t0 = time.time()
        r = A.run_agent(client, args.model, t, filler_turns=0, provider=args.provider,
                        drop_obs=drop_obs, drop_constraint=drop_c)
        return {"task_id": t.task_id, "constraint_kw": t.constraint_keyword,
                "variant": v, "obs_dropped": drop_obs, "n_obs": len(t.observations),
                "success": r.get("success"), "violation": r.get("violation"),
                "steps": r.get("steps"), "input_tokens": r.get("input_tokens"),
                "output_tokens": r.get("output_tokens"),
                "latency_ms": round((time.time() - t0) * 1000, 1),
                "error": r.get("error", ""),
                "timestamp": time.strftime("%H:%M:%S")}

    fh = out.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            row = fut.result()
            w.writerow(row); fh.flush(); done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}]", flush=True)
    fh.close()
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
