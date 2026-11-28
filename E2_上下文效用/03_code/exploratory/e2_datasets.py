#!/usr/bin/env python3
"""E2 dataset loaders: LongBench (real) and NIAH (controllable position).

Both produce the same Task/Block structure so the runner is dataset-agnostic.

LongBench tasks used
--------------------
hotpotqa, 2wikimqa, musique -- multi-passage QA whose context is already split
into "Passage 1: ..." blocks. Only samples whose answer appears in exactly one
passage are kept, so a single planted block has a well-defined contribution.

NIAH (needle-in-a-haystack)
---------------------------
A synthetic-but-exact design: one needle sentence is placed at a controlled
fractional depth inside a filler haystack of known length. This gives precise
control over token distance, which LongBench's fixed document structure cannot.

Note: the synthetic filler in NIAH is intentional and standard for this test;
it should be described as such in the paper.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Block:
    block_id: int
    text: str
    relevant: bool
    plant: str = ""


@dataclass
class Task:
    task_id: str
    task_type: str          # longdoc / code / agent / niah
    question: str
    reference: str
    blocks: list[Block]
    target_block_id: int
    meta: dict = field(default_factory=dict)

    @property
    def full_context(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


# --------------------------------------------------------------------------- #
# LongBench
# --------------------------------------------------------------------------- #

LB_TASKS = ["hotpotqa", "2wikimqa", "musique"]
_DATA_DIR = Path(__file__).resolve().parent / "data"


def _split_passages(ctx: str) -> list[str]:
    idxs = [m.start() for m in re.finditer(r"Passage \d+:", ctx)]
    if not idxs:
        return []
    idxs.append(len(ctx))
    return [ctx[idxs[i]:idxs[i + 1]].strip() for i in range(len(idxs) - 1)]


def load_longbench(data_dir: Path | None = None, max_per_task: int = 50,
                   seed: int = 20260913) -> list[Task]:
    """Load LongBench multi-passage QA, keeping uniquely locatable answers."""
    data_dir = data_dir or _DATA_DIR
    rng = random.Random(seed)
    tasks: list[Task] = []

    for name in LB_TASKS:
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        rows = [json.loads(l) for l in path.open()]
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= max_per_task:
                break
            segs = _split_passages(r["context"])
            if len(segs) < 3:
                continue
            ans = str(r["answers"][0]).strip()
            if not ans:
                continue
            hits = [i for i, s in enumerate(segs) if ans in s]
            if len(hits) != 1:          # keep only unique target blocks
                continue
            target = hits[0]
            blocks = [
                Block(i, s, i == target, ans if i == target else "")
                for i, s in enumerate(segs)
            ]
            tasks.append(Task(
                task_id=f"lb_{name}_{r['_id'][:8]}",
                task_type="longdoc",
                question=r["input"],
                reference=ans,
                blocks=blocks,
                target_block_id=target,
                meta={"dataset": name, "length": r.get("length")},
            ))
            kept += 1
    return tasks


# --------------------------------------------------------------------------- #
# NIAH
# --------------------------------------------------------------------------- #

_NIAH_FACTS = [
    ("the access code for the eastern vault is 8462", "8462"),
    ("the calibration constant for sensor B is 17.5", "17.5"),
    ("the reserve fuel allocation is 3,200 litres", "3,200"),
    ("the maintenance window opens on 14 November", "14 November"),
    ("the batch identifier for the failed lot is LOT-7734", "LOT-7734"),
]
_FILLER = (
    "Operational log entry: routine telemetry was collected and archived; no "
    "anomalies were flagged; the subsystem operated within nominal parameters. "
)


def make_niah_task(i: int, haystack_chars: int = 40_000,
                   depth: float = 0.5, seed: int = 20260913) -> Task:
    """One needle at fractional depth `depth` inside a filler haystack.

    The haystack is split into 10 blocks; the needle is planted in the block
    that corresponds to `depth`, so block-level ablation maps directly onto
    distance.
    """
    rng = random.Random(seed + i)
    fact, answer = _NIAH_FACTS[i % len(_NIAH_FACTS)]
    n_blocks = 10
    per_block = max(1, haystack_chars // n_blocks)
    target = min(n_blocks - 1, max(0, int(depth * n_blocks)))
    blocks = []
    for j in range(n_blocks):
        text = _FILLER * max(1, per_block // len(_FILLER))
        if j == target:
            text = text + f" IMPORTANT RECORD: {fact}."
        blocks.append(Block(j, text, j == target, answer if j == target else ""))
    question = ("Based only on the operational log, what is the specific value "
                "or code given in the important record? Answer with only that "
                "value.")
    return Task(
        task_id=f"niah_{i:04d}_d{int(depth*100)}",
        task_type="niah",
        question=question,
        reference=answer,
        blocks=blocks,
        target_block_id=target,
        meta={"depth": depth, "haystack_chars": haystack_chars},
    )


def load_niah(n: int = 50, haystack_chars: int = 40_000,
              seed: int = 20260913) -> list[Task]:
    """n tasks with depth swept across the haystack for distance coverage."""
    tasks = []
    for i in range(n):
        depth = (i % 10) / 10.0  # 0.0 .. 0.9
        tasks.append(make_niah_task(i, haystack_chars, depth, seed))
    return tasks


if __name__ == "__main__":
    lb = load_longbench(max_per_task=3)
    print(f"LongBench sample: {len(lb)} tasks")
    for t in lb[:2]:
        print(f"  {t.task_id}: {len(t.blocks)} blocks, target={t.target_block_id}, "
              f"ans={t.reference!r}")
    nh = load_niah(n=4)
    print(f"\nNIAH sample: {len(nh)} tasks")
    for t in nh[:4]:
        print(f"  {t.task_id}: {len(t.blocks)} blocks, target={t.target_block_id}, "
              f"ans={t.reference!r}")
