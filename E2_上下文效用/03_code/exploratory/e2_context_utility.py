#!/usr/bin/env python3
"""E2: Context marginal-utility data collection.

Runs the context-ablation experiment specified in
`experiment-plan/实验执行清单.md` (section 四). For each task it builds several
context variants, calls an OpenAI-compatible chat API, and writes one CSV row
per call with every field the plan requires.

Design notes
------------
* No API key is hard-coded. Provide it via --api-key, the E2_API_KEY
  environment variable, or a .env-style file (see --key-file).
* Because not every provider returns a quality score, the script records the
  raw answer plus, when a reference answer exists, exact-match / token-F1.
  Subjective scoring is left to a separate scorer so the raw data stays clean.
* The default dataset is a small *synthetic* long-document QA set so the script
  runs end to end with no downloads. Replace it with LongBench / NIAH / your own
  corpus before you report results (see --dataset).

Usage
-----
    export E2_API_KEY=sk-...
    python3 experiments/e2_context_utility.py \
        --base-url https://api.siliconflow.cn/v1 \
        --model deepseek-ai/DeepSeek-V3 \
        --outdir results \
        --tasks-per-type 5 --conditions 6 --repeats 1

Start with a small run (--tasks-per-type 2) to confirm the API works, then scale
up. The full plan wants ~300 tasks x 6 conditions x 3 repeats = 5,400 calls.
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
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Task generation
# --------------------------------------------------------------------------- #

@dataclass
class Block:
    block_id: int
    text: str
    relevant: bool          # ground-truth relevance to the question
    plant: str = ""         # the needle planted in this block (for scoring)


@dataclass
class Task:
    task_id: str
    task_type: str          # document / code / agent
    question: str
    reference: str
    blocks: list[Block]     # ordered oldest -> newest
    target_block_id: int    # the block whose removal/relocation we test

    @property
    def full_context(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


FILLER_DOC = (
    "The quarterly operations review covered staffing levels, procurement "
    "schedules, and vendor compliance. Regional offices reported minor "
    "variances in throughput. No material exceptions were noted. "
)
FILLER_CODE = (
    "def helper_{i}(x):\n    # utility routine, no side effects\n"
    "    return x if x > 0 else -x\n"
)


def _filler(n: int, kind: str) -> str:
    if kind == "code":
        return "\n".join(FILLER_CODE.format(i=i) for i in range(n))
    return FILLER_DOC * n


def make_document_task(i: int, n_blocks: int = 12) -> Task:
    """A long-document QA task with one needle and one distractor."""
    facts = [
        ("The audit deadline for the Northwind account was moved to 17 March.", "17 March"),
        ("The peak load the system must handle is 4,200 requests per second.", "4,200"),
        ("The retention policy requires logs be kept for 400 days.", "400 days"),
        ("The approved budget ceiling for the pilot is 250,000 yuan.", "250,000"),
    ]
    fact, answer = facts[i % len(facts)]
    target = random.randint(n_blocks // 3, (2 * n_blocks) // 3)  # middle region
    blocks = []
    for j in range(n_blocks):
        if j == target:
            text = "KEY FACT: " + fact
            blocks.append(Block(j, text, relevant=True, plant=answer))
        else:
            blocks.append(Block(j, _filler(6, "doc"), relevant=False))
    question = (
        "Based on the document, what is the specific value or date stated in the "
        "key fact? Answer with only that value."
    )
    return Task(f"doc_{i:03d}", "document", question, answer, blocks, target)


def make_code_task(i: int, n_blocks: int = 12) -> Task:
    """A repository-style task: locate a function across files."""
    funcs = [
        ("compute_retry_budget", "def compute_retry_budget(n):\n    return min(3, n // 2)"),
        ("parse_region_code", "def parse_region_code(s):\n    return s.split('-')[0].upper()"),
        ("validate_schema_v2", "def validate_schema_v2(o):\n    return 'id' in o and 'ts' in o"),
        ("merge_shard_stats", "def merge_shard_stats(a, b):\n    return {k: a.get(k,0)+b.get(k,0) for k in set(a)|set(b)}"),
    ]
    name, snippet = funcs[i % len(funcs)]
    target = random.randint(n_blocks // 3, (2 * n_blocks) // 3)
    blocks = []
    for j in range(n_blocks):
        if j == target:
            blocks.append(Block(j, f"# file mod_{j}.py\n{snippet}", relevant=True, plant=name))
        else:
            blocks.append(Block(j, _filler(4, "code"), relevant=False))
    question = (
        "Which function name implements the behaviour: returns the smaller of 3 and "
        "half the input? Answer with only the function name."
    )
    return Task(f"code_{i:03d}", "code", question, name, blocks, target)


def make_agent_task(i: int, n_blocks: int = 12) -> Task:
    """A multi-turn agent task: an early constraint must be recalled."""
    constraints = [
        ("the deployment must not touch the production database", "production"),
        ("the output must stay under 500 tokens", "500"),
        ("the tool call budget is limited to 6 calls", "6"),
        ("credentials may not be written to disk", "disk"),
    ]
    text, answer = constraints[i % len(constraints)]
    target = random.randint(0, 2)  # early constraint, near the start
    blocks = []
    for j in range(n_blocks):
        if j == target:
            blocks.append(Block(j, f"CONSTRAINT: {text}.", relevant=True, plant=answer))
        else:
            blocks.append(Block(j, _filler(4, "doc"), relevant=False))
    question = (
        "Recall the single hard constraint given at the start of this session. "
        "Answer with only the key word."
    )
    return Task(f"agent_{i:03d}", "agent", question, answer, blocks, target)


TASK_MAKERS = {
    "document": make_document_task,
    "code": make_code_task,
    "agent": make_agent_task,
}


# --------------------------------------------------------------------------- #
# Condition construction
# --------------------------------------------------------------------------- #

CONDITIONS = ["full", "remove", "move_near", "move_far", "summary", "distractor"]


def build_variant(task: Task, condition: str) -> tuple[str, int]:
    """Return (context_text, distance_blocks) for a condition."""
    blocks = task.blocks
    tgt = task.target_block_id
    if condition == "full":
        order = blocks
    elif condition == "remove":
        order = [b for b in blocks if b.block_id != tgt]
    elif condition == "move_near":
        tgt_b = blocks[tgt]
        order = [b for b in blocks if b.block_id != tgt][:-1] + [tgt_b]
    elif condition == "move_far":
        tgt_b = blocks[tgt]
        order = [tgt_b] + [b for b in blocks if b.block_id != tgt]
    elif condition == "summary":
        tgt_b = blocks[tgt]
        summary = "Summary of an earlier section (contents condensed): " + tgt_b.plant
        order = [
            (Block(b.block_id, summary, b.relevant, b.plant)
             if b.block_id == tgt else b)
            for b in blocks
        ]
    elif condition == "distractor":
        tgt_b = blocks[tgt]
        # same position, similar length, unrelated content: drop the needle
        repl = Block(tgt_b.block_id, _filler(6, "doc"), relevant=False)
        order = [repl if b.block_id == tgt else b for b in blocks]
    else:
        raise ValueError(condition)

    context = "\n\n".join(b.text for b in order)
    # distance = how many blocks separate the target from the final question
    try:
        pos = [b.block_id for b in order].index(tgt)
        distance = len(order) - 1 - pos
    except ValueError:
        distance = -1  # removed
    return context, distance


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if normalize(ref) in normalize(pred) else 0.0


def token_f1(pred: str, ref: str) -> float:
    p = re.findall(r"[a-z0-9]+", pred.lower())
    r = re.findall(r"[a-z0-9]+", ref.lower())
    if not p or not r:
        return 0.0
    common = 0
    rr = list(r)
    for t in p:
        if t in rr:
            common += 1
            rr.remove(t)
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def quality_score(pred: str, ref: str) -> float:
    """A task-agnostic proxy: 1.0 if the reference value appears, else F1."""
    if exact_match(pred, ref) > 0:
        return 1.0
    return token_f1(pred, ref)


# --------------------------------------------------------------------------- #
# API client (OpenAI-compatible)
# --------------------------------------------------------------------------- #

def call_model(client, model: str, system: str, user: str,
               temperature: float, max_tokens: int,
               provider: str = "", disable_thinking: bool = True) -> dict[str, Any]:
    t0 = time.time()
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # Both DeepSeek and Qwen default to a thinking mode that consumes the whole
    # token budget before emitting an answer. Turn it off so the response is a
    # deterministic short answer, which is what the ablation design needs.
    if disable_thinking:
        p = (provider or "").lower()
        if "deepseek" in p or model.startswith("deepseek"):
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        elif "qwen" in p or "dashscope" in p or model.startswith("qwen"):
            kwargs["extra_body"] = {"enable_thinking": False}
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc), "latency_ms": (time.time() - t0) * 1000}
    usage = getattr(resp, "usage", None)
    text = resp.choices[0].message.content or ""
    return {
        "ok": True,
        "answer": text,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "cached_tokens": getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
        "reasoning_tokens": getattr(
            getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
        "latency_ms": (time.time() - t0) * 1000,
    }


FIELDS = [
    "experiment_id", "task_id", "task_type", "model_provider", "model_snapshot",
    "condition", "block_id", "distance_tokens", "distance_blocks", "block_tokens",
    "relevance_label", "input_tokens", "cached_tokens", "output_tokens",
    "reasoning_tokens", "latency_ms", "answer", "quality_score",
    "exact_match", "token_f1", "run_seed", "run_index", "error",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="E2 context-utility collection")
    ap.add_argument("--base-url", default=os.environ.get("E2_BASE_URL",
                    "https://api.deepseek.com"))
    ap.add_argument("--model", default=os.environ.get("E2_MODEL", "deepseek-flash"))
    ap.add_argument("--api-key", default=os.environ.get("E2_API_KEY", ""))
    ap.add_argument("--provider", default="deepseek",
                    help="deepseek (api.deepseek.com) or dashscope (qwen)")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--tasks-per-type", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260913)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--dry-run", action="store_true",
                    help="build variants and write prompts without calling the API")
    args = ap.parse_args()

    random.seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    tasks: list[Task] = []
    for i in range(args.tasks_per_type):
        for maker in TASK_MAKERS.values():
            tasks.append(maker(i))

    client = None
    if not args.dry_run:
        if not args.api_key:
            print("ERROR: no API key. Set E2_API_KEY or pass --api-key, "
                  "or use --dry-run to preview prompts.", file=sys.stderr)
            return 2
        try:
            from openai import OpenAI
        except ImportError:
            print("ERROR: pip install openai", file=sys.stderr)
            return 2
        client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    rows: list[dict[str, Any]] = []
    system = ("You are a precise assistant. Follow the instruction exactly and "
              "answer concisely.")
    total = len(tasks) * len(conditions) * args.repeats
    done = 0
    for task in tasks:
        for cond in conditions:
            context, dist_blocks = build_variant(task, cond)
            prompt = f"{context}\n\nQuestion: {task.question}"
            ref = task.blocks[task.target_block_id].plant
            for rep in range(args.repeats):
                row = {
                    "experiment_id": "E2",
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "model_provider": args.provider,
                    "model_snapshot": args.model,
                    "condition": cond,
                    "block_id": task.target_block_id,
                    "distance_tokens": None,   # fill from usage/estimates if needed
                    "distance_blocks": dist_blocks,
                    "block_tokens": None,
                    "relevance_label": int(task.blocks[task.target_block_id].relevant),
                    "input_tokens": None, "cached_tokens": None,
                    "output_tokens": None, "reasoning_tokens": None,
                    "latency_ms": None, "answer": "",
                    "quality_score": None, "exact_match": None, "token_f1": None,
                    "run_seed": args.seed, "run_index": rep, "error": "",
                }
                if args.dry_run:
                    row["answer"] = (prompt[:200] + " ...").replace("\n", " ")
                    row["error"] = "DRY_RUN"
                else:
                    res = call_model(client, args.model, system, prompt,
                                     args.temperature, args.max_tokens,
                                     provider=args.provider)
                    if res["ok"]:
                        row.update({k: res[k] for k in
                                    ("input_tokens", "cached_tokens", "output_tokens",
                                     "reasoning_tokens", "latency_ms", "answer")})
                        row["exact_match"] = exact_match(res["answer"], ref)
                        row["token_f1"] = round(token_f1(res["answer"], ref), 4)
                        row["quality_score"] = quality_score(res["answer"], ref)
                    else:
                        row["error"] = res["error"]
                        row["latency_ms"] = res["latency_ms"]
                rows.append(row)
                done += 1
                if not args.dry_run:
                    print(f"[{done}/{total}] {task.task_id} {cond} "
                          f"q={row['quality_score']}", flush=True)

    out_csv = outdir / "e2_context_utility_raw.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {out_csv}")

    meta = {
        "base_url": args.base_url, "model": args.model, "provider": args.provider,
        "tasks_per_type": args.tasks_per_type, "conditions": conditions,
        "repeats": args.repeats, "temperature": args.temperature,
        "seed": args.seed, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "Default dataset is SYNTHETIC. Replace with LongBench/NIAH before paper use.",
    }
    (outdir / "e2_run_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
