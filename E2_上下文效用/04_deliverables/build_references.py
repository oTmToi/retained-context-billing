#!/usr/bin/env python3
"""Rebuild the reference-answer table for the E2 strict run.

The strict runner stores only `answer` in its result CSV, not the reference.
Because task construction is deterministic (fixed seed), the reference answers
can be regenerated exactly from the loaders, keyed by `task_id`.

Output: a CSV with columns `task_id,task_type,dataset,reference` that can be
joined with any result CSV to enable re-scoring via `score.py`.

Usage
-----
    python3 build_references.py --out references.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from datasets import load_agent, load_code, load_longdoc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="references.csv")
    ap.add_argument("--per-type", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260913)
    args = ap.parse_args()

    tasks = (load_longdoc(max_per_dataset=args.per_type, seed=args.seed)
             + load_code(max_per_dataset=args.per_type, seed=args.seed)
             + load_agent(n=args.per_type, seed=args.seed))

    # match the runner's per-type cap (first N of each type)
    capped = []
    for ttype in ("longdoc", "code", "agent"):
        capped += [t for t in tasks if t.task_type == ttype][:args.per_type]

    with Path(args.out).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["task_id", "task_type", "dataset", "reference"])
        w.writeheader()
        for t in capped:
            w.writerow({"task_id": t.task_id, "task_type": t.task_type,
                        "dataset": t.meta.get("dataset", ""), "reference": t.reference})
    print(f"Wrote {len(capped)} references to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
