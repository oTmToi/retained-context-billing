#!/usr/bin/env python3
"""E2 runner: context-ablation experiment over LongBench and/or NIAH.

Builds six context conditions per task, randomizes the position of the target
block independently of its relevance, calls an OpenAI-compatible chat API, and
writes one CSV row per call. Analysis is handled by `e2_analyze.py`.

Conditions
----------
full        all blocks, target at its natural position
remove      target block deleted
move_near   target moved to just before the question
move_far    target moved to the very start
summary     target replaced by a one-line summary containing its value
distractor  target replaced, at the same position, by an unrelated block

Position randomization: `move_near`/`move_far` are the distance manipulation;
`distractor` controls for "any content at that position". The target's original
position is random across tasks by construction, so distance is not confounded
with document order.

Thinking mode is disabled (DeepSeek `thinking:disabled`, Qwen
`enable_thinking:false`) because both models otherwise spend the whole token
budget on reasoning and return an empty answer.

Example
-------
    export E2_API_KEY=sk-...
    python3 experiments/e2_runner.py --dataset longbench --per-task 5 \
        --conditions full,remove,move_near,move_far --repeats 1 --outdir results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from e2_datasets import Block, Task, load_longbench, load_niah

FIELDS = [
    "experiment_id", "dataset", "task_id", "task_type", "model_provider",
    "model_snapshot", "condition", "target_block_id", "n_blocks",
    "target_position", "distance_blocks", "relevance_label", "input_tokens",
    "cached_tokens", "output_tokens", "reasoning_tokens", "latency_ms",
    "answer", "quality_score", "exact_match", "token_f1", "run_seed", "temperature", "run_index", "error",
]

CONDITIONS = ["full", "remove", "move_near", "move_far", "summary", "distractor"]


def build_variant(task: Task, condition: str, rng: random.Random) -> tuple[list[Block], int]:
    """Return (ordered blocks, distance_blocks for the target)."""
    blocks = list(task.blocks)
    tgt = task.target_block_id
    target = blocks[tgt]

    if condition == "full":
        order = blocks
    elif condition == "remove":
        order = [b for b in blocks if b.block_id != tgt]
    elif condition == "move_near":
        rest = [b for b in blocks if b.block_id != tgt]
        order = rest[:-1] + [target] if len(rest) >= 1 else [target]
    elif condition == "move_far":
        rest = [b for b in blocks if b.block_id != tgt]
        order = [target] + rest
    elif condition == "summary":
        summary = Block(tgt, f"Summary of an earlier section: {target.plant}.",
                        True, target.plant)
        order = [summary if b.block_id == tgt else b for b in blocks]
    elif condition == "distractor":
        dis = Block(tgt, "Unrelated passage: " + ("general background material. " * 8),
                    False, "")
        order = [dis if b.block_id == tgt else b for b in blocks]
    else:
        raise ValueError(condition)

    ids = [b.block_id for b in order]
    distance = len(order) - 1 - ids.index(tgt) if tgt in ids else -1
    return order, distance


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if normalize(ref) in normalize(pred) else 0.0


def token_f1(pred: str, ref: str) -> float:
    p = re.findall(r"[a-z0-9]+", pred.lower())
    r = re.findall(r"[a-z0-9]+", ref.lower())
    if not p or not r:
        return 0.0
    common, rr = 0, list(r)
    for t in p:
        if t in rr:
            common += 1
            rr.remove(t)
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def quality(pred: str, ref: str) -> float:
    return 1.0 if exact_match(pred, ref) else token_f1(pred, ref)


def call_model(client, model, provider, system, user, temperature, max_tokens):
    t0 = time.time()
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature, max_tokens=max_tokens,
    )
    p = (provider or "").lower()
    if "deepseek" in p or model.startswith("deepseek"):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    elif "qwen" in p or "dashscope" in p or model.startswith("qwen"):
        kwargs["extra_body"] = {"enable_thinking": False}
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc), "latency_ms": (time.time() - t0) * 1000}
    u = getattr(resp, "usage", None)
    return {
        "ok": True,
        "answer": (resp.choices[0].message.content or "").replace("\n", " "),
        "input_tokens": getattr(u, "prompt_tokens", None),
        "cached_tokens": getattr(getattr(u, "prompt_tokens_details", None),
                                 "cached_tokens", None),
        "output_tokens": getattr(u, "completion_tokens", None),
        "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None),
                                    "reasoning_tokens", None),
        "latency_ms": (time.time() - t0) * 1000,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 context-ablation runner")
    ap.add_argument("--dataset", choices=["longbench", "niah", "both"], default="longbench")
    ap.add_argument("--per-task", type=int, default=5,
                    help="max tasks per underlying dataset")
    ap.add_argument("--niah-n", type=int, default=20, help="NIAH task count")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--base-url", default=os.environ.get("E2_BASE_URL", "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("E2_MODEL", "deepseek-flash"))
    ap.add_argument("--provider", default="deepseek")
    ap.add_argument("--api-key", default=os.environ.get("E2_API_KEY", ""))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--screened", default="",
                    help="path to e2_screened_tasks.json; run only surviving tasks")
    ap.add_argument("--workers", type=int, default=8, help="parallel requests")
    ap.add_argument("--outfile", default="e2_context_utility_raw.csv",
                    help="output CSV name inside outdir")
    ap.add_argument("--resume", action="store_true",
                    help="skip (task,condition,repeat) already in the output CSV")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    tasks: list[Task] = []
    if args.dataset in ("longbench", "both"):
        lbs = load_longbench(max_per_task=args.per_task, seed=args.seed)
        print(f"LongBench: {len(lbs)} tasks")
        tasks += lbs
    if args.dataset in ("niah", "both"):
        nh = load_niah(n=args.niah_n, seed=args.seed)
        print(f"NIAH: {len(nh)} tasks")
        tasks += nh
    if not tasks:
        print("No tasks loaded.", file=sys.stderr)
        return 1

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = None
    if not args.dry_run:
        if not args.api_key:
            print("ERROR: set E2_API_KEY or use --dry-run.", file=sys.stderr)
            return 2
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=120)

    # ---- optional: restrict to screened survivor tasks ----
    if args.screened:
        surv = json.loads(Path(args.screened).read_text())["tasks"]
        keep = {s["task_id"] for s in surv}
        tasks = [t for t in tasks if t.task_id in keep]
        print(f"Restricted to screened survivors: {len(tasks)} tasks")

    # ---- resume: skip work already recorded ----
    out = outdir / args.outfile
    done_keys: set[tuple[str, str, int]] = set()
    if args.resume and out.exists():
        for r in csv.DictReader(out.open(encoding="utf-8")):
            if r.get("error"):
                continue
            done_keys.add((r["task_id"], r["condition"], int(r["run_index"] or 0)))
        print(f"Resume: {len(done_keys)} calls already done")

    # ---- build the full work list ----
    system = "You are a precise assistant. Answer with only the requested value."
    jobs = []  # (task, cond, rep, prompt, distance, pos)
    for task in tasks:
        for cond in conditions:
            order, distance = build_variant(task, cond, rng)
            context = "\n\n".join(b.text for b in order)
            prompt = f"{context}\n\nQuestion: {task.question}"
            ids = [b.block_id for b in order]
            pos = ids.index(task.target_block_id) if task.target_block_id in ids else -1
            for rep in range(args.repeats):
                if (task.task_id, cond, rep) in done_keys:
                    continue
                jobs.append((task, cond, rep, prompt, distance, pos))

    total = len(jobs)
    print(f"Jobs to run: {total}")

    def make_row(task, cond, rep, distance, pos):
        return {
            "experiment_id": "E2", "dataset": task.meta.get("dataset", task.task_type),
            "task_id": task.task_id, "task_type": task.task_type,
            "model_provider": args.provider, "model_snapshot": args.model,
            "condition": cond, "target_block_id": task.target_block_id,
            "n_blocks": len(task.blocks), "target_position": pos,
            "distance_blocks": distance, "relevance_label": int(cond not in ("remove", "distractor")),
            "input_tokens": None, "cached_tokens": None, "output_tokens": None,
            "reasoning_tokens": None, "latency_ms": None, "answer": "",
            "quality_score": None, "exact_match": None, "token_f1": None,
            "run_seed": args.seed, "temperature": args.temperature,
            "run_index": rep, "error": "",
        }

    # ---- execute (append + flush so the run is resumable) ----
    new_file = not out.exists()
    fh = out.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    if args.dry_run:
        for job in jobs:
            task, cond, rep, prompt, distance, pos = job
            row = make_row(task, cond, rep, distance, pos)
            row["answer"] = (prompt[:150] + " ...").replace("\n", " ")
            row["error"] = "DRY_RUN"
            w.writerow(row)
        fh.close()
        print(f"Dry-run wrote {len(jobs)} rows to {out}")
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed
    done = 0

    def work(job):
        task, cond, rep, prompt, distance, pos = job
        res = call_model(client, args.model, args.provider, system, prompt,
                         args.temperature, args.max_tokens)
        row = make_row(task, cond, rep, distance, pos)
        if res["ok"]:
            row.update({k: res[k] for k in ("input_tokens", "cached_tokens",
                        "output_tokens", "reasoning_tokens", "latency_ms", "answer")})
            row["exact_match"] = exact_match(res["answer"], task.reference)
            row["token_f1"] = round(token_f1(res["answer"], task.reference), 4)
            row["quality_score"] = quality(res["answer"], task.reference)
        else:
            row["error"] = res["error"]
            row["latency_ms"] = res["latency_ms"]
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            row = fut.result()
            w.writerow(row)
            fh.flush()
            done += 1
            if done % 25 == 0 or done == total:
                print(f"[{done}/{total}] {row['task_id']} {row['condition']} "
                      f"q={row['quality_score']}", flush=True)
    fh.close()

    print(f"\nAppended {done} rows to {out}")
    meta = {"dataset": args.dataset, "per_task": args.per_task, "niah_n": args.niah_n,
            "model": args.model, "provider": args.provider, "conditions": conditions,
            "repeats": args.repeats, "seed": args.seed, "workers": args.workers,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (outdir / "e2_run_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
