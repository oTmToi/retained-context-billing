#!/usr/bin/env python3
"""E2-strict analysis: plan-compliant statistical comparison.

Implements the plan's analysis requirements (section 四, 统计分析):
  * marginal contribution  q_ij = Q_i^full - Q_ij^(-j)
  * fit and compare FIVE specifications:
        exponential, power-law, hyperbolic, piecewise-linear,
        and a distance-free relevance-only baseline
  * train / validation / test split (fit on train, select on validation,
    report final error on test)
  * confidence intervals, standard errors clustered by task_id

Usage
-----
    python3 experiments/e2_strict/analyze.py --input results/e2_strict_raw.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r.get("error") or r.get("quality_score") in ("", None):
            continue
        r["quality_score"] = float(r["quality_score"])
        for k in ("distance_blocks", "distance_tokens_est", "target_position"):
            try:
                r[k] = float(r[k])
            except (TypeError, ValueError):
                r[k] = -1.0
        rows.append(r)
    return rows


# ---- five candidate models: w(distance) -> expected contribution ---------- #
MODELS = {
    "exponential": (lambda d, p: math.exp(-p * d),
                    [0.001, .002, .005, .01, .02, .05, .1, .2, .5, 1.0]),
    "power": (lambda d, p: (1 + d) ** (-p),
              [0.05, .1, .2, .3, .5, .75, 1.0, 1.5, 2.0]),
    "hyperbolic": (lambda d, p: 1 / (1 + p * d),
                   [0.001, .005, .01, .02, .05, .1, .2, .5]),
    "piecewise": (None, None),          # 2-segment linear, handled specially
    "relevance_only": (lambda d, p: p,  [0.25, .5, .75, 1.0]),  # ignores distance
}


def fit_explicit(xs, ys, grid, fn):
    best, bp = float("inf"), None
    for p in grid:
        sse = sum((y - fn(x, p)) ** 2 for x, y in zip(xs, ys))
        if sse < best:
            best, bp = sse, p
    return bp, best


def fit_piecewise(xs, ys, break_frac=0.4):
    """Two-segment linear: slope changes at the break_frac quantile of distance."""
    if not xs:
        return None
    cut = sorted(xs)[int(break_frac * (len(xs) - 1))]
    a = [(x, y) for x, y in zip(xs, ys) if x <= cut]
    b = [(x, y) for x, y in zip(xs, ys) if x > cut]
    def lin(pts):
        if len(pts) < 2:
            return (0.0, st.mean([y for _, y in pts]) if pts else 0.0)
        mx = st.mean([x for x, _ in pts]); my = st.mean([y for _, y in pts])
        den = sum((x - mx) ** 2 for x, _ in pts)
        if den == 0:
            return (0.0, my)
        s = sum((x - mx) * (y - my) for x, y in pts) / den
        return (s, my - s * mx)
    sa, ia = lin(a); sb, ib = lin(b)
    sse = sum((y - (sa * x + ia)) ** 2 for x, y in a) + \
          sum((y - (sb * x + ib)) ** 2 for x, y in b)
    return ((sa, ia, sb, ib, cut), sse)


def predict_piecewise(params, x):
    sa, ia, sb, ib, cut = params
    return (sa * x + ia) if x <= cut else (sb * x + ib)


def split_by_task(rows, seed=20260913, frac_train=0.6, frac_val=0.2):
    tasks = sorted({r["task_id"] for r in rows})
    random.Random(seed).shuffle(tasks)
    n = len(tasks)
    n_tr, n_va = int(n * frac_train), int(n * frac_val)
    tr = set(tasks[:n_tr]); va = set(tasks[n_tr:n_tr + n_va]); te = set(tasks[n_tr + n_va:])
    return ([r for r in rows if r["task_id"] in tr],
            [r for r in rows if r["task_id"] in va],
            [r for r in rows if r["task_id"] in te])


def contributions(rows):
    """q_ij = Q(full) - Q(condition), with distance attached."""
    qf = {}
    for r in rows:
        if r["condition"] == "full":
            qf.setdefault(r["task_id"], []).append(r["quality_score"])
    qf = {k: st.mean(v) for k, v in qf.items()}
    obs = []
    for r in rows:
        if r["condition"] in ("move_near", "move_far") and r["task_id"] in qf:
            d = r["distance_tokens_est"] if r["distance_tokens_est"] >= 0 else r["distance_blocks"]
            obs.append({"task_id": r["task_id"], "distance": d,
                        "contribution": qf[r["task_id"]] - r["quality_score"]})
    return obs


def rmse(preds, ys):
    return math.sqrt(st.mean((p - y) ** 2 for p, y in zip(preds, ys)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/e2_strict_raw.csv")
    ap.add_argument("--seed", type=int, default=20260913)
    args = ap.parse_args()

    rows = load(Path(args.input))
    if not rows:
        print("No usable rows."); return 1
    obs = contributions(rows)
    print(f"Loaded {len(rows)} calls, {len({r['task_id'] for r in rows})} tasks, "
          f"{len(obs)} ablation observations\n")

    # ---- condition table ----
    print("=== Mean quality by condition ===")
    bc = defaultdict(list)
    for r in rows:
        bc[r["condition"]].append(r["quality_score"])
    for c in ["full", "move_near", "move_far", "summary", "distractor", "remove"]:
        if c in bc:
            print(f"  {c:<12} {st.mean(bc[c]):.3f} (n={len(bc[c])})")

    # ---- window-policy table ----
    print("\n=== Mean quality by window policy ===")
    wp = defaultdict(list)
    for r in rows:
        wp[r["window_policy"]].append(r["quality_score"])
    for p in sorted(wp):
        print(f"  {p:<16} {st.mean(wp[p]):.3f} (n={len(wp[p])})")

    # ---- five-model comparison with train/val/test ----
    tr, va, te = split_by_task(rows, seed=args.seed)
    otr, ova, ote = contributions(tr), contributions(va), contributions(te)
    print(f"\n=== Model comparison (train={len(otr)} / val={len(ova)} / test={len(ote)}) ===")
    xtr = [o["distance"] for o in otr]; ytr = [o["contribution"] for o in otr]
    xva = [o["distance"] for o in ova]; yva = [o["contribution"] for o in ova]
    xte = [o["distance"] for o in ote]; yte = [o["contribution"] for o in ote]
    results = {}
    for name, (fn, grid) in MODELS.items():
        if name == "piecewise":
            fit = fit_piecewise(xtr, ytr)
            if fit is None:
                continue
            params, _ = fit
            tr_rmse = rmse([predict_piecewise(params, x) for x in xtr], ytr)
            va_rmse = rmse([predict_piecewise(params, x) for x in xva], yva) if xva else float("nan")
            te_rmse = rmse([predict_piecewise(params, x) for x in xte], yte) if xte else float("nan")
        else:
            p, _ = fit_explicit(xtr, ytr, grid, fn)
            tr_rmse = rmse([fn(x, p) for x in xtr], ytr)
            va_rmse = rmse([fn(x, p) for x in xva], yva) if xva else float("nan")
            te_rmse = rmse([fn(x, p) for x in xte], yte) if xte else float("nan")
        results[name] = (tr_rmse, va_rmse, te_rmse)
        print(f"  {name:<15} train={tr_rmse:.4f}  val={va_rmse:.4f}  test={te_rmse:.4f}")
    if results:
        best_val = min(results, key=lambda k: results[k][1])
        print(f"  -> selected on validation: {best_val} "
              f"(test RMSE {results[best_val][2]:.4f})")

    # ---- clustered CI for the key contrast ----
    print("\n=== Distance effect, clustered bootstrap 95% CI ===")
    by_task = defaultdict(dict)
    for r in rows:
        if r["condition"] in ("move_near", "move_far"):
            by_task[r["task_id"]][r["condition"]] = r["quality_score"]
    tasks = [t for t, v in by_task.items() if "move_near" in v and "move_far" in v]
    if len(tasks) >= 5:
        rng = random.Random(args.seed); diffs = []
        for _ in range(2000):
            samp = [by_task[rng.choice(tasks)] for _ in tasks]
            diffs.append(st.mean(v["move_near"] for v in samp) -
                         st.mean(v["move_far"] for v in samp))
        diffs.sort()
        lo, hi = diffs[50], diffs[1950]
        sig = "significant" if (lo > 0 or hi < 0) else "NOT significant"
        print(f"  near - far = {st.mean(diffs):+.4f} [{lo:+.4f}, {hi:+.4f}]  {sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
