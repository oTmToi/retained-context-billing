#!/usr/bin/env python3
"""Percentile-bootstrap CIs for the measured cross-provider switching premium.

Method: percentile bootstrap, B = 10,000 resamples, clustered by round (`rep`).
Each round contributes one destination cold call and three incumbent warm calls;
the round's warm cost is the mean of its three calls, so the round-level mean
equals the overall mean reported in Table 10 of the paper. Resampling rounds
(not individual calls) preserves the pairing between the two providers.

Premium definition (as in the paper):
    (mean destination cold - mean incumbent warm) / mean incumbent warm

Input : results/e4_switching_raw_MERGED.csv
Output: results/e4_premium_ci.csv  ('#' lines are a header block)

These intervals did not previously exist in any E4 artefact.
"""
from __future__ import annotations

import csv
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

B = 10_000
SEED = 20260913
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
LENGTHS = ["10000", "100000", "200000"]


def load() -> dict[str, dict[str, dict[str, float]]]:
    """length -> rep -> {'warm': mean incumbent-warm cost, 'cold': destination cost}."""
    g: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(RESULTS / "e4_switching_raw_MERGED.csv") as fh:
        for r in csv.DictReader(fh):
            if r.get("cost_usd") in (None, "", "None"):
                continue
            if r["role"] == "incumbent_warm":
                g[r["history_nominal"]][r["rep"]]["warm"].append(float(r["cost_usd"]))
            elif r["role"] == "destination_cold":
                g[r["history_nominal"]][r["rep"]]["cold"].append(float(r["cost_usd"]))
    return {L: {rep: {k: st.mean(v) for k, v in d.items()} for rep, d in reps.items()}
            for L, reps in g.items()}


def premium(reps: list[dict[str, float]]) -> float:
    return st.mean(r["cold"] for r in reps) / st.mean(r["warm"] for r in reps) - 1


def main() -> None:
    data = load()
    out = RESULTS / "e4_premium_ci.csv"
    with open(out, "w", newline="") as fh:
        fh.write(f"# method=percentile bootstrap; resamples={B}; seed={SEED}; "
                 f"clustering=round (rep)\n")
        fh.write("# data=results/e4_switching_raw_MERGED.csv; "
                 "premium=(B_cold-A_warm)/A_warm; skip '#' lines when parsing\n")
        w = csv.writer(fh)
        w.writerow(["history_tokens", "n_rounds", "premium_pct", "ci_low_pct",
                    "ci_high_pct", "significant"])
        for L in LENGTHS:
            reps = data[L]
            keys = sorted(reps)
            point = premium([reps[k] for k in keys]) * 100
            rng = random.Random(SEED)
            d = []
            for _ in range(B):
                s = [reps[rng.choice(keys)] for _ in keys]
                d.append(premium(s) * 100)
            d.sort()
            lo, hi = d[int(0.025 * B)], d[int(0.975 * B)]
            sig = "yes" if lo > 0 else "no"
            w.writerow([L, len(keys), f"{point:.1f}", f"{lo:.0f}", f"{hi:.0f}", sig])
            print(f"  {int(L):>7,} tok  n={len(keys):>2}  {point:7.1f}%  [{lo:.0f}, {hi:.0f}]  {sig}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
