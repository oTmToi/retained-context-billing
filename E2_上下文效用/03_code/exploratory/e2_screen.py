#!/usr/bin/env python3
"""E2 screening: keep only tasks whose answer genuinely depends on the target block.

Motivation
----------
A pilot run showed that on some datasets the model answers correctly even after
the target block is removed (it uses parametric knowledge), and on others it
fails even with the full context. Both give zero contrast and waste the
expensive 6-condition x 3-repeat formal run. Screening runs the cheap
`full` + `remove` pair first and keeps tasks where:

    quality(full) >= POINT  and  quality(remove) < POINT   (default POINT=0.5)

Outputs
-------
e2_screen_raw.csv        every screening call (resumable append)
e2_screened_tasks.json   surviving task ids and construction params
e2_screen_summary.json   dependency rate per dataset

Usage
-----
    export E2_API_KEY=sk-...
    python3 experiments/e2_screen.py --per-task 200 --niah-n 100 --outdir results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from e2_datasets import Task, load_longbench, load_niah
from e2_runner import FIELDS, call_model, quality

SCREEN_FIELDS = ["model_snapshot", "task_id", "dataset", "condition",
                 "input_tokens", "cached_tokens", "output_tokens",
                 "quality_score", "answer", "error", "timestamp"]


def load_done(path: Path) -> set[tuple[str, str]]:
    done = set()
    if path.exists():
        for r in csv.DictReader(path.open(encoding="utf-8")):
            if r.get("error") and r["error"] != "":
                continue  # retry errored calls
            done.add((r["task_id"], r["condition"]))
    return done


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 screening")
    ap.add_argument("--per-task", type=int, default=200)
    ap.add_argument("--niah-n", type=int, default=100)
    ap.add_argument("--point", type=float, default=0.5)
    ap.add_argument("--base-url", default=os.environ.get("E2_BASE_URL", "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("E2_MODEL", "deepseek-flash"))
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--api-key", default=os.environ.get("E2_API_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / "e2_screen_raw.csv"

    tasks: list[Task] = []
    tasks += load_longbench(max_per_task=args.per_task, seed=args.seed)
    tasks += load_niah(n=args.niah_n, seed=args.seed)
    print(f"Loaded {len(tasks)} tasks for screening")

    if not args.api_key and not args.dry_run:
        print("ERROR: set E2_API_KEY or use --dry-run.", file=sys.stderr)
        return 2

    client = None
    if not args.dry_run:
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=120)

    done = load_done(raw_path)
    if done:
        print(f"Resuming: {len(done)} calls already recorded")

    system = "You are a precise assistant. Answer with only the requested value."
    new_file = not raw_path.exists()
    fh = raw_path.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=SCREEN_FIELDS)
    if new_file:
        w.writeheader()

    per_task: dict[str, dict[str, float]] = {}
    total = len(tasks) * 2
    n = 0
    for task in tasks:
        ctx = task.full_context
        rest = "\n\n".join(b.text for b in task.blocks if b.block_id != task.target_block_id)
        for cond, context in (("full", ctx), ("remove", rest)):
            n += 1
            if (task.task_id, cond) in done:
                continue
            prompt = f"{context}\n\nQuestion: {task.question}"
            if args.dry_run:
                row = {k: None for k in SCREEN_FIELDS}
                row.update({"model_snapshot": args.model, "task_id": task.task_id,
                            "dataset": task.meta.get("dataset", task.task_type),
                            "condition": cond, "error": "DRY_RUN"})
            else:
                res = call_model(client, args.model, args.provider, system, prompt,
                                 0.0, args.max_tokens)
                if res["ok"]:
                    q = quality(res["answer"], task.reference)
                    row = {"model_snapshot": args.model, "task_id": task.task_id,
                           "dataset": task.meta.get("dataset", task.task_type),
                           "condition": cond, "input_tokens": res["input_tokens"],
                           "cached_tokens": res["cached_tokens"],
                           "output_tokens": res["output_tokens"],
                           "quality_score": q, "answer": res["answer"], "error": "",
                           "timestamp": time.strftime("%H:%M:%S")}
                else:
                    row = {"model_snapshot": args.model, "task_id": task.task_id,
                           "dataset": task.meta.get("dataset", task.task_type),
                           "condition": cond, "error": res["error"],
                           "timestamp": time.strftime("%H:%M:%S")}
            w.writerow(row)
            fh.flush()
            if row.get("quality_score") is not None:
                per_task.setdefault(task.task_id, {})[cond] = row["quality_score"]
            print(f"[{n}/{total}] {task.task_id} {cond} q={row.get('quality_score')}", flush=True)

    fh.close()

    # ---- build survivor set from the full raw file (resume-safe) ----
    per_task = {}
    for r in csv.DictReader(raw_path.open(encoding="utf-8")):
        if r.get("quality_score") in ("", None):
            continue
        per_task.setdefault(r["task_id"], {})[r["condition"]] = float(r["quality_score"])

    survivors, by_ds = [], {}
    for task in tasks:
        qt = per_task.get(task.task_id, {})
        if "full" not in qt or "remove" not in qt:
            continue
        ds = task.meta.get("dataset", task.task_type)
        by_ds.setdefault(ds, {"n": 0, "kept": 0})
        by_ds[ds]["n"] += 1
        if qt["full"] >= args.point and qt["remove"] < args.point:
            by_ds[ds]["kept"] += 1
            survivors.append({"task_id": task.task_id, "dataset": ds,
                              "task_type": task.task_type,
                              "meta": task.meta})

    (outdir / "e2_screened_tasks.json").write_text(
        json.dumps({"tasks": survivors, "point": args.point}, indent=2), encoding="utf-8")
    summary = {"point": args.point, "total_screened": len(tasks),
               "total_kept": len(survivors), "by_dataset": by_ds,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (outdir / "e2_screen_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Screen summary (threshold={args.point}) ===")
    for ds, v in by_ds.items():
        rate = v["kept"] / v["n"] * 100 if v["n"] else 0
        print(f"  {ds:<14} {v['kept']:>4} / {v['n']:<4} kept  ({rate:.0f}% dependency)")
    print(f"  TOTAL         {len(survivors)} / {len(tasks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
