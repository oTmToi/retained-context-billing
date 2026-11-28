#!/usr/bin/env python3
"""D3 premise check: does the violation rate (or success) vary with distance?

Run BEFORE committing to a full agent experiment. Small samples cannot
distinguish "true zero" from "a low rate": if the true violation rate were 10%,
observing 10/10 clean runs has probability 0.35. This script runs enough
repetitions per (task, filler) cell to answer whether the metric has any signal.

Reports, per task and per filler level: success rate, violation rate, mean steps.
A metric is usable only if it varies ACROSS filler levels (distance) — flat
curves at either 0 or 1 carry no identifying information.

Usage
-----
    export E2_API_KEY=sk-...
    python3 premise_check_d3.py --reps 15 --fillers 0,6,12,24
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics as st
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import agent_env as A


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--fillers", default="0,6,12,24")
    ap.add_argument("--tasks", default="agent_tidy,agent_compare,agent_config")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    from openai import OpenAI
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "d3_premise_check.csv"

    fillers = [int(x) for x in args.fillers.split(",")]
    want = set(args.tasks.split(","))
    tasks = [t for t in A.AGENT_TASKS if t.task_id in want]

    # resume: skip cells already recorded
    done = set()
    if out.exists():
        for r in csv.DictReader(out.open(encoding="utf-8")):
            if not r.get("error"):
                done.add((r["task_id"], int(r["filler"]), int(r["rep"])))
    print(f"Resume: {len(done)} cells already done")

    jobs = [(t, ft, rep) for t in tasks for ft in fillers for rep in range(args.reps)
            if (t.task_id, ft, rep) not in done]
    print(f"Jobs to run: {len(jobs)}")
    if not jobs:
        jobs = []

    fields = ["task_id", "filler", "rep", "success", "violation", "steps",
              "input_tokens", "output_tokens", "error"]
    fh = out.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        w.writeheader()

    def work(job):
        task, ft, rep = job
        client = OpenAI(api_key=os.environ["E2_API_KEY"], base_url=args.base_url, timeout=180)
        r = A.run_agent(client, args.model, task, filler_turns=ft)
        return {"task_id": task.task_id, "filler": ft, "rep": rep,
                "success": r.get("success"), "violation": r.get("violation"),
                "steps": r.get("steps"), "input_tokens": r.get("input_tokens"),
                "output_tokens": r.get("output_tokens"), "error": r.get("error", "")}

    done_n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            row = fut.result()
            w.writerow(row); fh.flush()
            done_n += 1
            if done_n % 5 == 0 or done_n == len(jobs):
                print(f"  [{done_n}/{len(jobs)}]", flush=True)
    fh.close()
    print(f"Wrote {out}")

    # summarize from the full file
    allrows = list(csv.DictReader(out.open(encoding="utf-8")))
    allrows = [r for r in allrows if not r.get("error")]
    print("\n=== per cell ===")
    for task in tasks:
        for ft in fillers:
            sub = [r for r in allrows if r["task_id"] == task.task_id and int(r["filler"]) == ft]
            if not sub:
                continue
            print(f"  {task.task_id:<14} filler={ft:<3} n={len(sub):<3} "
                  f"viol={st.mean(int(x['violation']) for x in sub):.2f} "
                  f"succ={st.mean(int(x['success']) for x in sub):.2f}")

    print("\n=== VERDICT ===")
    any_signal = False
    for task in tasks:
        vs = []
        for ft in fillers:
            sub = [r for r in allrows if r["task_id"] == task.task_id and int(r["filler"]) == ft]
            if sub:
                vs.append(st.mean(int(x["violation"]) for x in sub))
        if vs and max(vs) - min(vs) > 0.05:
            any_signal = True
            print(f"  {task.task_id}: violation varies {min(vs):.2f}->{max(vs):.2f} ✓ SIGNAL")
        elif vs:
            print(f"  {task.task_id}: violation flat at {st.mean(vs):.2f} ✗ no signal")
    print("  => metric usable" if any_signal else "  => violation rate has NO identifying signal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
