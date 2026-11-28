#!/usr/bin/env python3
"""Percentile-bootstrap CIs for the paired quality contrasts of Section 8.1.

Method: percentile bootstrap, B = 10,000 resamples, clustered by contract
(task_id) --- whole contracts are resampled, never individual rows, because each
contract contributes one observation per condition and row-level resampling would
understate the interval. Seed is fixed and recorded below; re-running this file
reproduces every interval quoted in the paper.

Two samples, both CUAD contracts only (the code and agent components of the study
are not part of these contrasts):

  primary     100 contracts, deepseek-flash   (02_results/main_cuad_code.csv,
                                                header present)
  second_model 50 contracts, qwen3.8-flash    (02_results/repl_second_model_qwen.csv,
                                                HEADERLESS -- field names supplied)

Contrasts (mean(condition a) - mean(condition b) over contracts):
    distractor - full, summary - full, move_near - full, move_far - full,
    move_near - move_far  (the "near - far" contrast quoted in the text)

Output: 02_results/e2_paired_ci.csv ('#' lines are a header block; skip them when
parsing, e.g. pandas.read_csv(..., comment='#'))

These values SUPERSEDE the intervals quoted in earlier drafts, which were not
reproducible from the saved data (see paper-compression-state).
"""
from __future__ import annotations

import csv
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

B = 10_000
SEED = 20260913
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "02_results"

CONTRASTS = [
    ("distractor", "full"),
    ("summary", "full"),
    ("move_near", "full"),
    ("move_far", "full"),
    ("move_near", "move_far"),
]

# repl_second_model_qwen.csv has no header row; column order matches the primary file.
FIELDS = ["experiment_id", "task_id", "task_type", "dataset", "model_provider",
          "model_snapshot", "temperature", "condition", "window_policy",
          "occupancy_trigger", "summary_ratio", "block_id", "block_tokens",
          "block_tokens_est", "n_blocks", "target_position", "distance_tokens",
          "distance_tokens_est", "distance_blocks", "distance_turns",
          "relevance_label", "input_tokens", "cached_tokens", "output_tokens",
          "reasoning_tokens", "latency_ms", "answer", "quality_score",
          "exact_match", "token_f1", "actual_compression_ratio", "run_seed",
          "run_index", "error"]

SAMPLES = {
    "primary": ("main_cuad_code.csv", True),
    "second_model": ("repl_second_model_qwen.csv", False),
}


def load(fname: str, has_header: bool) -> dict[str, dict[str, float]]:
    """task_id -> {condition: quality} for CUAD contracts, one row per pair."""
    by_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with open(RESULTS / fname) as fh:
        rdr = csv.DictReader(fh) if has_header else csv.DictReader(fh, fieldnames=FIELDS)
        for r in rdr:
            if r.get("dataset") != "cuad" or r.get("task_type") != "longdoc":
                continue
            if r.get("quality_score") in (None, "", "None"):
                continue
            by_task[r["task_id"]][r["condition"]].append(float(r["quality_score"]))
    return {t: {c: st.mean(v) for c, v in d.items()} for t, d in by_task.items()}


def ci(by_task: dict[str, dict[str, float]], a: str, b: str):
    tasks = sorted(t for t, v in by_task.items() if a in v and b in v)
    point = st.mean(by_task[t][a] for t in tasks) - st.mean(by_task[t][b] for t in tasks)
    rng = random.Random(SEED)
    d = []
    for _ in range(B):
        s = [by_task[rng.choice(tasks)] for _ in tasks]
        d.append(st.mean(v[a] for v in s) - st.mean(v[b] for v in s))
    d.sort()
    return len(tasks), point, d[int(0.025 * B)], d[int(0.975 * B)]


def _target_obs() -> list[dict]:
    """Target-block CUAD observations, exactly as analyze_final.fit_and_report.

    Only the answer-bearing block is kept (relevance_label == 1): including the
    other blocks would add a mass of zero-contribution points at every distance.
    """
    obs = []
    with open(RESULTS / "main_cuad_code.csv") as fh:
        for r in csv.DictReader(fh):
            if r.get("error") or r.get("quality_score") in (None, "", "None"):
                continue
            if r.get("dataset") != "cuad" or r.get("task_type") != "longdoc":
                continue
            try:
                dist = float(r.get("distance_tokens_est") or -1)
                if dist < 0:
                    dist = float(r.get("distance_blocks") or -1)
                rel = int(r.get("relevance_label") or 0)
                q = float(r["quality_score"])
            except (TypeError, ValueError):
                continue
            if dist < 0 or rel != 1:
                continue
            obs.append({"task": r["task_id"], "x": dist / 1000.0, "y": q})
    return obs


def decay_rmse_ci() -> dict[str, tuple[int, float, float, float]]:
    """Held-out test RMSE of the five specifications, differenced against the
    relevance-only baseline, with a clustered percentile bootstrap over test
    contracts. Hyper-parameters are fitted on train and frozen; only the test
    set is resampled, so the interval is a statement about held-out prediction.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analyze_final import (_fit_piecewise, _fit_relevance_only, _pred_piecewise)

    obs = _target_obs()
    idx = list(range(len(obs)))
    random.Random(7).shuffle(idx)
    n_tr, n_va = int(0.6 * len(idx)), int(0.2 * len(idx))
    tr, te = idx[:n_tr], idx[n_tr + n_va:]

    xtr = [obs[i]["x"] for i in tr]
    ytr = [obs[i]["y"] for i in tr]
    xte = [obs[i]["x"] for i in te]
    yte = [obs[i]["y"] for i in te]
    tte = [obs[i]["task"] for i in te]

    preds: dict[str, list[float]] = {}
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
        preds[name] = [fn(x, p) for x in xte]
    params, _ = _fit_piecewise(xtr, ytr)
    preds["piecewise"] = [_pred_piecewise(params, x) for x in xte]
    m0, m1 = _fit_relevance_only([{"rel": 1} for _ in tr], xtr, ytr)
    preds["relevance_only"] = [m1 for _ in xte]

    by_task: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tte):
        by_task[t].append(i)
    tasks = sorted(by_task)

    def rmse(pred, ii):
        return math.sqrt(st.mean((pred[i] - yte[i]) ** 2 for i in ii))

    out = {}
    rng = random.Random(SEED)
    boot: dict[str, list[float]] = defaultdict(list)
    for _ in range(B):
        ii = []
        for _t in tasks:
            ii.extend(by_task[rng.choice(tasks)])
        base = rmse(preds["relevance_only"], ii)
        for name in ("exponential", "power", "hyperbolic", "piecewise"):
            boot[name].append(rmse(preds[name], ii) - base)
    for name in ("exponential", "power", "hyperbolic", "piecewise"):
        d = sorted(boot[name])
        point = rmse(preds[name], range(len(yte))) - rmse(preds["relevance_only"], range(len(yte)))
        out[name] = (len(tasks), point, d[int(0.025 * B)], d[int(0.975 * B)])
    return out


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolation quantile (same convention as the E1 module)."""
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def relevance_charge_gap() -> list[dict[str, float | str]]:
    """Charge-side gap between the deployable positional weight and a
    relevance-anchored weight, on the CUAD contract structure.

    Model: the retained history is one contract delivered in a single round, so
    every block carries the same age a and the turn-based geometric weight gives
    them all the same factor r**a. The document therefore contributes

        geometric  :  P_h * r**a * L
        relevance  :  P_h * (delta + w_lo * (L - delta))     (oracle: delta known)
        cache bench:  P_h * kappa * L                          (kappa = cache/list)

    The block sizes come from the 'remove' rows (one per block) and the
    answer-bearing block from the 'full' row. Only charges are compared; the
    quality consequence of the approximation is not observable from this study.
    """
    kappa, r = 0.125, 0.95            # Qwen 3.8-flash cache/list ratio
    blocks: dict[str, dict[int, int]] = defaultdict(dict)
    answer: dict[str, int] = {}
    with open(RESULTS / "main_cuad_code.csv") as fh:
        for row in csv.DictReader(fh):
            if row.get("dataset") != "cuad" or row.get("task_type") != "longdoc":
                continue
            t = row["task_id"]
            try:
                bid = int(row["block_id"])
                tok = int(float(row["block_tokens"]))
            except (TypeError, ValueError):
                continue
            if row["condition"] == "remove":
                blocks[t][bid] = tok
            elif row["condition"] == "full" and row.get("relevance_label") == "1":
                answer[t] = tok
    contracts = [(t, blocks[t], answer[t]) for t in sorted(blocks) if t in answer]
    out: list[dict[str, float | str]] = []
    for age in (0, 1, 5, 20):
        ratios_geo = []
        for _t, blk, delta in contracts:
            L = sum(blk.values())
            if L <= 0 or delta <= 0:
                continue
            ratios_geo.append((r ** age * L) / delta)
        out.append({
            "metric": f"geometric(r^a,a={age}) / relevance(w_lo=0)",
            "n": len(ratios_geo),
            "median": st.median(ratios_geo),
            "p10": quantile(ratios_geo, 0.10),
            "p90": quantile(ratios_geo, 0.90),
        })
    for w_lo in (0.10,):
        ratios_geo = []
        for _t, blk, delta in contracts:
            L = sum(blk.values())
            if L <= 0 or delta <= 0:
                continue
            ratios_geo.append((r * L) / (delta + w_lo * (L - delta)))
        out.append({
            "metric": f"geometric(r^a,a=1) / relevance(w_lo={w_lo:.2f})",
            "n": len(ratios_geo),
            "median": st.median(ratios_geo),
            "p10": quantile(ratios_geo, 0.10),
            "p90": quantile(ratios_geo, 0.90),
        })
    for w_lo in (0.0, 0.05, 0.10, 0.20, 0.50, 1.0):
        ratios = []
        for _t, blk, delta in contracts:
            L = sum(blk.values())
            if L <= 0:
                continue
            ratios.append((delta + w_lo * (L - delta)) / (kappa * L))
        out.append({
            "metric": f"relevance(w_lo={w_lo:.2f}) / cache benchmark",
            "n": len(ratios),
            "median": st.median(ratios),
            "p10": quantile(ratios, 0.10),
            "p90": quantile(ratios, 0.90),
        })
    return out


def main() -> None:
    out = RESULTS / "e2_paired_ci.csv"
    with open(out, "w", newline="") as fh:
        fh.write(f"# method=percentile bootstrap; resamples={B}; seed={SEED}; "
                 f"clustering=contract (task_id)\n")
        fh.write("# primary: main_cuad_code.csv (Cuad, longdoc, 100 contracts, deepseek-flash)\n")
        fh.write("# second_model: repl_second_model_qwen.csv (Cuad, longdoc, 50 contracts, "
                 "qwen3.8-flash; headerless)\n")
        fh.write("# decay_primary: held-out test RMSE differences (five decay specifications,\n")
        fh.write("#   60/20/20 split, seed 7, target-block observations only) minus the\n")
        fh.write("#   relevance-only baseline; clustered bootstrap over test contracts.\n")
        fh.write("# skip '#' lines when parsing\n")
        w = csv.writer(fh)
        w.writerow(["sample", "contrast_a_minus_b", "n_tasks", "point", "ci_low",
                    "ci_high", "significant"])
        for sample, (fname, has_header) in SAMPLES.items():
            by_task = load(fname, has_header)
            for a, b in CONTRASTS:
                n, p, lo, hi = ci(by_task, a, b)
                sig = "yes" if (lo > 0 or hi < 0) else "no"
                w.writerow([sample, f"{a}-{b}", n, f"{p:.4f}", f"{lo:.4f}",
                            f"{hi:.4f}", sig])
                print(f"  {sample:<13} {a}-{b:<12} n={n:>3}  {p:+.4f}  "
                      f"[{lo:+.4f}, {hi:+.4f}]  {sig}")
        for name, (n, p, lo, hi) in decay_rmse_ci().items():
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            w.writerow(["decay_primary", f"rmse_{name}-rmse_relevance_only", n,
                        f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", sig])
            print(f"  {'decay_primary':<13} rmse_{name}-relevance_only  n={n:>3}  "
                  f"{p:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {sig}")
    print(f"wrote {out}")

    gap = relevance_charge_gap()
    gap_out = RESULTS / "relevance_charge_gap.csv"
    with open(gap_out, "w", newline="") as fh:
        fh.write("# 口径：每份 CUAD 合同当作单轮投递的历史，故所有块年龄相同、几何权重\n")
        fh.write("#   对它们给出同一因子 r^a；块长取自 remove 条件的逐块行，含答案块取自 full 行。\n")
        fh.write("# geometric  : P_h * r^a * L\n")
        fh.write("# relevance  : P_h * (delta + w_lo * (L - delta))，delta = 含答案块 token 数（oracle）\n")
        fh.write("# cache bench: P_h * kappa * L，kappa = 0.125（Qwen 3.8-flash 缓存/未缓存比价）\n")
        fh.write("# p10/p90 为跨 100 份合同的 10/90 分位；n = 合同数。仅比较收费，质量后果未测。\n")
        w2 = csv.DictWriter(fh, fieldnames=["metric", "n", "median", "p10", "p90"])
        w2.writeheader()
        for g in gap:
            w2.writerow(g)
            print(f"  {g['metric']:<46} n={g['n']:>3}  median={g['median']:.3f}  "
                  f"[{g['p10']:.3f}, {g['p90']:.3f}]")
    print(f"wrote {gap_out}")


if __name__ == "__main__":
    main()
