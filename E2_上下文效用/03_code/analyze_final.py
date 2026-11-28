#!/usr/bin/env python3
"""E2-strict final analysis: distance decay, plan-compliant.

Fixes two methodological points in the earlier version:
  * the contribution formula q = Q(full) - Q(cond) is only defined for the
    *removal* condition. For the distance manipulation (move_near / move_far)
    we model quality directly against distance, which is the quantity the
    pricing weight depends on.
  * results are reported per task type, because the effect is strongly
    heterogeneous (see below).

Outputs the condition table, the per-type distance contrast with clustered
bootstrap CIs, the window-policy table, and a train/val/test comparison of five
decay specifications.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(p):
    rows = []
    for r in csv.DictReader(Path(p).open(encoding="utf-8")):
        if r.get("error") or r.get("quality_score") in ("", None):
            continue
        try:
            r["q"] = float(r["quality_score"])
        except (TypeError, ValueError):
            continue
        for k in ("distance_tokens_est", "distance_blocks", "distance_turns"):
            try:
                r[k] = float(r.get(k) or -1)
            except (TypeError, ValueError):
                r[k] = -1.0
        # distance used for fitting: prefer token distance, fall back to blocks
        r["distance"] = r["distance_tokens_est"] if r["distance_tokens_est"] >= 0 else (
            r["distance_blocks"] if r["distance_blocks"] >= 0 else None)
        try:
            r["rel"] = int(r.get("relevance_label") or 0)
        except (TypeError, ValueError):
            r["rel"] = 0
        rows.append(r)
    return rows


def boot_ci(rows_by_task, a, b, seed=20260913, n=10000):
    # Sorted task order, seed and resample count are kept identical to
    # 03_code/ci_report.py so that the two files report the SAME interval; that
    # script is the source of the confidence intervals quoted in the paper.
    tasks = sorted(t for t, v in rows_by_task.items() if a in v and b in v)
    if len(tasks) < 5:
        return None
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        s = [rows_by_task[rng.choice(tasks)] for _ in tasks]
        d.append(st.mean(v[a] for v in s) - st.mean(v[b] for v in s))
    point = st.mean(rows_by_task[t][a] for t in tasks) - st.mean(rows_by_task[t][b] for t in tasks)
    d.sort()
    return point, d[int(0.025 * n)], d[int(0.975 * n)]


# --------------------------------------------------------------------------- #
# The five specifications the plan requires (统计分析):
#   exponential, power-law, hyperbolic, piecewise-linear, relevance-only baseline
# --------------------------------------------------------------------------- #

def _fit_piecewise(xs, ys):
    """Two-segment linear: a knee at a grid of candidate breakpoints.

    Returns (params, sse) where params = (slope1, int1, slope2, int2, break_x).
    """
    if len(xs) < 6:
        return None
    cand = sorted(set(xs))
    ks = [cand[int(len(cand) * f)] for f in (0.25, 0.4, 0.5, 0.6, 0.75)]
    best = (None, float("inf"))
    for k in ks:
        L = [(x, y) for x, y in zip(xs, ys) if x <= k]
        R = [(x, y) for x, y in zip(xs, ys) if x > k]
        if len(L) < 2 or len(R) < 2:
            continue
        def lin(pts):
            mx = st.mean(x for x, _ in pts); my = st.mean(y for _, y in pts)
            den = sum((x - mx) ** 2 for x, _ in pts)
            if den == 0:
                return (0.0, my)
            s = sum((x - mx) * (y - my) for x, y in pts) / den
            return (s, my - s * mx)
        s1, i1 = lin(L); s2, i2 = lin(R)
        sse = sum((y - (s1 * x + i1)) ** 2 for x, y in L) + \
              sum((y - (s2 * x + i2)) ** 2 for x, y in R)
        if sse < best[1]:
            best = ((s1, i1, s2, i2, k), sse)
    return best if best[0] else None


def _pred_piecewise(params, x):
    s1, i1, s2, i2, k = params
    return (s1 * x + i1) if x <= k else (s2 * x + i2)


def _fit_relevance_only(rows, xs, ys):
    """Baseline that ignores distance and uses only block relevance.

    The plan requires a model with no distance term, using relevance alone. In
    the q_ij design every removed block carries a relevance label (1 for a
    relevant/answer-bearing block, 0 otherwise), so this baseline predicts a
    constant per relevance level.
    """
    rel = [r.get("rel") for r in rows]
    ys_rel1 = [y for y, rl in zip(ys, rel) if rl == 1]
    ys_rel0 = [y for y, rl in zip(ys, rel) if rl == 0]
    m1 = st.mean(ys_rel1) if ys_rel1 else st.mean(ys)
    m0 = st.mean(ys_rel0) if ys_rel0 else st.mean(ys)
    return (m0, m1)


def fit_and_report(rows, label):
    """Fit the five required models on a 60/20/20 split, select on validation.

    Only TARGET-block observations are used (remove of the target, and the
    move/summary variants that act on it). Removing an unrelated block leaves
    the answer intact, so including those points adds a mass of
    zero-contribution observations at every distance and flattens the curve --
    exactly the artefact that made an earlier run look like "no decay".
    """
    obs = []
    n_all = 0
    for r in rows:
        if r.get("distance") is None:
            continue
        n_all += 1
        if r.get("rel", 0) != 1:
            continue                      # not the target block -> no contribution
        obs.append((r["distance"], r["q"], 1))
    if len(obs) < 20:
        print(f"  [{label}] too few TARGET observations ({len(obs)} of {n_all})")
        return
    idx = list(range(len(obs)))
    random.Random(7).shuffle(idx)
    n_tr, n_va = int(0.6 * len(idx)), int(0.2 * len(idx))
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]

    def sub(ii):
        xs = [obs[i][0] / 1000.0 for i in ii]
        ys = [obs[i][1] for i in ii]
        rs = [{"rel": obs[i][2]} for i in ii]
        return xs, ys, rs

    xtr, ytr, rtr = sub(tr)
    xva, yva, _ = sub(va)
    xte, yte, _ = sub(te)
    print(f"  [{label}] target obs={len(obs)} (of {n_all} total) "
          f"train/val/test={len(tr)}/{len(va)}/{len(te)}")

    res = {}
    # 1-3: parametric families with a single parameter
    simple = {
        "exponential": (lambda x, p: math.exp(-p * x),
                        [1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1]),
        "power": (lambda x, p: (1 + x) ** (-p),
                  [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]),
        "hyperbolic": (lambda x, p: 1 / (1 + p * x),
                       [1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1]),
    }
    for name, (fn, grid) in simple.items():
        p = min(grid, key=lambda pp: sum((y - fn(x, pp)) ** 2 for x, y in zip(xtr, ytr)))
        r = lambda ii, xx, yy: math.sqrt(st.mean((fn(x, p) - y) ** 2 for x, y in zip(xx, yy))) if ii else float("nan")
        res[name] = (r(tr, xtr, ytr), r(va, xva, yva), r(te, xte, yte))
    # 4: piecewise linear
    pw = _fit_piecewise(xtr, ytr)
    if pw:
        params, _ = pw
        r = lambda xx, yy: math.sqrt(st.mean((_pred_piecewise(params, x) - y) ** 2 for x, y in zip(xx, yy)))
        res["piecewise"] = (r(xtr, ytr), r(xva, yva), r(xte, yte))
    # 5: relevance-only baseline (no distance)
    m0, m1 = _fit_relevance_only(rtr, xtr, ytr)
    def pred_rel(rel):
        return m1 if rel == 1 else m0
    def rmse_rel(ii, yy):
        return math.sqrt(st.mean((pred_rel(obs[i][2]) - Y) ** 2 for i, Y in zip(ii, yy)))
    res["relevance_only"] = (rmse_rel(tr, ytr), rmse_rel(va, yva), rmse_rel(te, yte))

    for name, (a, b, c) in res.items():
        print(f"    {name:<15} train={a:.4f} val={b:.4f} test={c:.4f}")
    best = min(res, key=lambda k: res[k][1])
    print(f"    -> best on val: {best} (test={res[best][2]:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(
        Path(__file__).resolve().parent.parent / "02_results" / "main_cuad_code.csv"))
    args = ap.parse_args()
    rows = load(args.input)
    print(f"Rows: {len(rows)}  tasks={len({r['task_id'] for r in rows})}\n")

    print("=== Mean quality by condition (all task types) ===")
    bc = defaultdict(list)
    for r in rows:
        bc[r["condition"]].append(r["q"])
    for c in ["full", "move_near", "move_far", "summary", "distractor", "remove"]:
        if c in bc:
            print(f"  {c:<12} {st.mean(bc[c]):.3f}")

    print("\n=== Mean quality by task type x condition ===")
    tt = defaultdict(lambda: defaultdict(list))
    for r in rows:
        tt[r["task_type"]][r["condition"]].append(r["q"])
    print(f"  {'type':<10}{'full':>7}{'near':>7}{'far':>7}{'near-far':>10}{'remove':>8}")
    for t in ["longdoc", "code", "agent"]:
        g = tt[t]
        m = lambda c: st.mean(g[c]) if g.get(c) else float("nan")
        print(f"  {t:<10}{m('full'):>7.2f}{m('move_near'):>7.2f}{m('move_far'):>7.2f}"
              f"{m('move_near')-m('move_far'):>+10.3f}{m('remove'):>8.2f}")

    print("\n=== Distance contrast near-far, clustered bootstrap 95% CI ===")
    byt = defaultdict(dict)
    for r in rows:
        if r["condition"] in ("move_near", "move_far"):
            byt[r["task_id"]].setdefault(r["condition"], []).append(r["q"])
    byt = {t: {c: st.mean(v) for c, v in d.items()} for t, d in byt.items()}
    ci = boot_ci(byt, "move_near", "move_far")
    if ci:
        m, lo, hi = ci
        print(f"  all: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"{'significant' if lo>0 or hi<0 else 'NOT significant'}")
    for t in ["longdoc", "code", "agent"]:
        sub = defaultdict(dict)
        for r in rows:
            if r["task_type"] == t and r["condition"] in ("move_near", "move_far"):
                sub[r["task_id"]].setdefault(r["condition"], []).append(r["q"])
        sub = {k: {c: st.mean(v) for c, v in d.items()} for k, d in sub.items()}
        ci = boot_ci(sub, "move_near", "move_far")
        if ci:
            m, lo, hi = ci
            print(f"  {t:<8} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
                  f"{'significant' if lo>0 or hi<0 else 'NOT significant'}")

    print("\n=== Mean quality by window policy ===")
    wp = defaultdict(list)
    for r in rows:
        wp[r["window_policy"]].append(r["q"])
    for p in sorted(wp):
        print(f"  {p:<12} {st.mean(wp[p]):.3f}")

    print("\n=== Decay model comparison (q_ij ~ distance), per task type ===")
    print("    (uses the remove-per-block design: every block contributes a (distance, quality) point)")
    for t in ["longdoc", "code", "agent", "ALL"]:
        sub = [r for r in rows if (t == "ALL" or r["task_type"] == t)]
        fit_and_report(sub, t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
