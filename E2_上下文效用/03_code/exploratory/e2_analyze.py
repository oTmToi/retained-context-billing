#!/usr/bin/env python3
"""E2 analysis: context-decay estimation over the LongBench + NIAH ablation.

Reads the main run (temperature 0) and reports:
  1. per-condition mean quality (the ablation table);
  2. the distance effect via the move_near / move_far contrast;
  3. decay-function comparison (exponential / power / hyperbolic) with a
     task-clustered bootstrap for confidence intervals;
  4. sampling variance from the temperature-0.7 subset.

Usage
-----
    python3 experiments/e2_analyze.py --main results/e2_main_t0.csv \
        --variance results/e2_variance_t07.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

COND_ORDER = ["full", "move_near", "move_far", "summary", "distractor", "remove"]


def load(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r.get("error"):
            continue
        if r.get("quality_score") in ("", None):
            continue
        r["quality_score"] = float(r["quality_score"])
        try:
            r["distance_blocks"] = float(r["distance_blocks"])
        except (TypeError, ValueError):
            r["distance_blocks"] = -1.0
        rows.append(r)
    return rows


def by_condition(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["condition"]].append(r["quality_score"])
    return {c: (st.mean(v), len(v)) for c, v in d.items()}


def cluster_bootstrap_ci(rows, cond_a, cond_b, n_boot=2000, seed=1):
    """CI for mean(cond_a) - mean(cond_b), resampling by task_id cluster."""
    by_task = defaultdict(dict)
    for r in rows:
        if r["condition"] in (cond_a, cond_b):
            by_task[r["task_id"]][r["condition"]] = r["quality_score"]
    tasks = [t for t, v in by_task.items() if cond_a in v and cond_b in v]
    if len(tasks) < 5:
        return None
    diffs = []
    rng = random.Random(seed)
    for _ in range(n_boot):
        samp = [by_task[rng.choice(tasks)] for _ in tasks]
        a = st.mean(v[cond_a] for v in samp)
        b = st.mean(v[cond_b] for v in samp)
        diffs.append(a - b)
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
    return st.mean(diffs), lo, hi


FAMILIES = {
    "exponential": (lambda d, p: math.exp(-p * d), [0.002, .005, .01, .02, .05, .1, .2, .5]),
    "power": (lambda d, p: (1 + d) ** (-p), [0.05, .1, .2, .3, .5, .75, 1.0, 2.0]),
    "hyperbolic": (lambda d, p: 1 / (1 + p * d), [0.005, .01, .02, .05, .1, .2, .5]),
}


def fit_decay(rows):
    """Contribution of the target block vs its distance to the question.

    contribution = q(full) - q(condition), using move_near / move_far (kept
    block) and remove (distance undefined -> dropped).
    """
    qfull = {}
    for r in rows:
        if r["condition"] == "full":
            qfull[r["task_id"]] = r["quality_score"]
    obs = []
    for r in rows:
        if r["condition"] in ("move_near", "move_far") and r["task_id"] in qfull:
            obs.append((r["distance_blocks"], qfull[r["task_id"]] - r["quality_score"]))
    obs = [(d, c) for d, c in obs if d >= 0]
    if len(obs) < 10:
        return None
    xs = [d for d, _ in obs]
    ys = [c for _, c in obs]
    out = {}
    for name, (fn, grid) in FAMILIES.items():
        best = min(grid, key=lambda p: sum((y - fn(x, p)) ** 2 for x, y in zip(xs, ys)))
        sse = sum((y - fn(x, best)) ** 2 for x, y in zip(xs, ys))
        out[name] = (best, sse)
    return out, len(obs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results/e2_main_t0.csv")
    ap.add_argument("--variance", default="results/e2_variance_t07.csv")
    args = ap.parse_args()

    rows = load(Path(args.main))
    print(f"Main run: {len(rows)} valid calls, "
          f"{len({r['task_id'] for r in rows})} tasks\n")

    # 1) per-condition quality
    print("=== Ablation: mean quality by condition ===")
    bc = by_condition(rows)
    for c in COND_ORDER:
        if c in bc:
            m, n = bc[c]
            print(f"  {c:<12} {m:.3f}   (n={n})")

    # 2) distance effect
    print("\n=== Distance effect (task-clustered bootstrap 95% CI) ===")
    for a, b, label in [("full", "remove", "full - remove"),
                        ("move_near", "move_far", "near - far"),
                        ("full", "summary", "full - summary")]:
        ci = cluster_bootstrap_ci(rows, a, b)
        if ci:
            m, lo, hi = ci
            sig = "significant" if (lo > 0 or hi < 0) else "NOT significant"
            print(f"  {label:<16} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {sig}")

    # 3) decay fit
    print("\n=== Decay-function fit (contribution vs distance) ===")
    res = fit_decay(rows)
    if res:
        fits, n = res
        for name, (p, sse) in fits.items():
            print(f"  {name:<12} param={p:<8} SSE={sse:.3f}")
        best = min(fits, key=lambda k: fits[k][1])
        print(f"  -> best in-sample: {best}")
    else:
        print("  insufficient usable distance observations")

    # 4) NIAH depth profile (mean quality per depth for each condition)
    print("\n=== NIAH depth profile (full vs remove by target block) ===")
    dep = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["task_type"] == "niah":
            dep[int(r["target_block_id"])][r["condition"]].append(r["quality_score"])
    for d in sorted(dep):
        fu = dep[d].get("full", [0]); rm = dep[d].get("remove", [0])
        print(f"  depth {d/10:.1f}  full={st.mean(fu):.2f}  remove={st.mean(rm):.2f}")

    # 5) sampling variance from temp 0.7
    vp = Path(args.variance)
    if vp.exists():
        vrows = load(vp)
        print(f"\n=== Sampling variance (temp=0.7, {len(vrows)} calls) ===")
        within = defaultdict(list)
        for r in vrows:
            within[(r["task_id"], r["condition"])].append(r["quality_score"])
        spreads = [max(v) - min(v) for v in within.values() if len(v) > 1]
        if spreads:
            print(f"  mean within-cell range: {st.mean(spreads):.3f}  "
                  f"(repeats per cell n=3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
