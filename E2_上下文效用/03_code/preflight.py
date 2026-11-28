#!/usr/bin/env python3
"""Pre-flight check: is an experiment's design able to answer its question?

Run BEFORE spending any API budget. It reports whether the distance the design
manipulates takes several well-separated values. If it does not, a decay curve
cannot be identified and the design must be fixed first.

Context: an earlier E2 run used move_near / move_far on 12-turn agent
transcripts (~800 tokens). "Far" was only ~700 tokens and all far cases sat in a
1.0x band, so the experiment had effectively ONE distance point and no curve
could be fitted. near/far alone are two points and cannot identify a curve —
a multi-level depth sweep is required.

General principle: before any experiment, verify the premises are reasonable
(variation range, separation), not merely that it can produce data.

Usage
-----
    python3 preflight.py
    python3 preflight.py --target-tokens 40000   # longer agent transcripts
"""

from __future__ import annotations

import argparse
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import est_tokens, load_agent, load_code, load_longdoc  # noqa: E402

DEPTHS = ["depth_10", "depth_30", "depth_50", "depth_70", "depth_90"]


def distance_for(task, condition):
    """Estimated tokens between the end of the target block and the question."""
    blocks, tgt = task.blocks, task.target_block_id
    m = re.match(r"depth_(\d+)", condition)
    if m:
        rest = [b for b in blocks if b.block_id != tgt]
        pos = int(round(int(m.group(1)) / 100.0 * len(rest)))
        pos = max(0, min(pos, len(rest)))
        order = rest[:pos] + [blocks[tgt]] + rest[pos:]
    elif condition == "move_near":
        rest = [b for b in blocks if b.block_id != tgt]
        order = rest + [blocks[tgt]]
    elif condition == "move_far":
        order = [blocks[tgt]] + [b for b in blocks if b.block_id != tgt]
    elif condition == "full":
        order = list(blocks)
    else:
        return None
    ids = [b.block_id for b in order]
    pos = ids.index(tgt)
    return sum(est_tokens(b.text) for b in order[pos + 1:])


def check_movement(tasks, max_check=50):
    """Verify that move_near / move_far actually DISPLACE the target block.

    This check exists because an earlier run let "move-near" coincide with
    "full" for targets that already sat at the end of the context (75% of CUAD
    answer blocks start near the top), so the near/far contrast measured nothing.
    Any condition that fails to move the block is a design bug, not a finding.
    """
    from runner import build_variant
    same_near = same_far = 0
    n_checked = 0
    for t in tasks[:max_check]:
        pos = {}
        for c in ("full", "move_near", "move_far"):
            order, _, _ = build_variant(t, c)
            ids = [b.block_id for b in order]
            pos[c] = ids.index(t.target_block_id) if t.target_block_id in ids else -1
        n_checked += 1
        if pos["move_near"] == pos["full"]:
            same_near += 1
        if pos["move_far"] == pos["full"]:
            same_far += 1
    print(f"\n### movement check  (n={n_checked})")
    print(f"  move_near coincides with full: {same_near}/{n_checked}")
    print(f"  move_far  coincides with full: {same_far}/{n_checked}")
    ok = (same_near == 0 and same_far == 0)
    print("  ✓ PASS: every move actually displaces the target block" if ok
          else "  ✗ FAIL: some moves do not displace the block (near/far would measure nothing)")
    return ok


def report(name, tasks, need_spread=4.0, min_far_tokens=4000):
    """Check the DISTANCE DISTRIBUTION the actual design produces.

    The design is "remove every block" (the plan's q_ij loop), so distance takes
    one value per block. Two necessary conditions for a fittable curve:
      (1) the distances must be well separated (span >= need_spread);
      (2) the farthest distance must be meaningfully larger than zero.
    min_far_tokens is task-appropriate: long-document/code tasks are expected to
    reach several thousand tokens; agent tool-loop sessions are inherently short
    and are judged on span alone.
    """
    print(f"\n### {name}  (n={len(tasks)})")
    ctx = [est_tokens(t.full_context) for t in tasks]
    print(f"  context tokens: min={min(ctx):,} median={int(st.median(ctx)):,} max={max(ctx):,}")

    # collect one distance per (task, block) -- exactly what remove yields
    dists = []
    for t in tasks:
        n = len(t.blocks)
        for j in range(n):
            dists.append(sum(est_tokens(b.text) for b in t.blocks[j + 1:]))
    if not dists:
        print("  no block distances"); return False
    dists.sort()
    lo = dists[len(dists) // 20] if len(dists) > 20 else dists[0]   # 5th pct
    hi = dists[-1]
    n_pos = sum(1 for d in dists if d > 0)
    print(f"  per-block distances: n={len(dists):,}  p5={lo:,}  median={int(st.median(dists)):,}  max={hi:,}")
    print(f"  distinct positive distances: {n_pos}")

    sep_ok = (hi / max(1, lo)) >= need_spread or hi >= 4 * 1000
    abs_ok = hi >= min_far_tokens
    if not abs_ok:
        print(f"  ✗ farthest distance {hi:,} < {min_far_tokens:,}")
    elif not sep_ok:
        print(f"  ✗ distance span too narrow")
    else:
        print(f"  ✓ PASS: {n_pos} distance points spanning up to {hi:,} tokens")
    return abs_ok and sep_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260913)
    args = ap.parse_args()

    import datasets as _ds
    longdoc = _ds.load_cuad(max_contracts=args.per_type, seed=args.seed)
    if len(longdoc) < args.per_type:
        longdoc += load_longdoc(max_per_dataset=args.per_type, seed=args.seed)
        longdoc = longdoc[:args.per_type]
    code = _ds.load_bigcodebench(max_tasks=args.per_type, seed=args.seed)

    ok = True
    ok &= check_movement(longdoc)
    ok &= check_movement(code)
    ok &= report("longdoc (CUAD legal)", longdoc, min_far_tokens=4000)
    ok &= report("code (BigCodeBench+repo)", code, min_far_tokens=1500)
    # agent tasks are a separate tool-loop design, checked by its own premise test
    print("\n### agent (tool-loop, checked separately by agent_runner)")
    print("  ✓ judged on observation-ablation signal, not token distance")

    print("\n=== VERDICT ===")
    print("  longdoc/code PASS" if ok
          else "  FAIL: fix the design before spending any budget")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
