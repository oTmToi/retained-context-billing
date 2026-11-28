#!/usr/bin/env python3
"""How the three tariffs behave as the window binds: a volume sensitivity.

The baseline holds 250 new input and 1,000 retained output tokens per round in a
128K window, so truncation starts at round 102 of 200. Varying the retained
output moves that binding round, and the binding round is what decides whether a
geometric discount has anything left to discount: once the window keeps only a
few recent blocks, the weights r^a are still near one and the weighted tariff
converges to the uncached rate, while the cache tariff keeps its discount.

For each volume this writes the three cumulative 200-round charges, the binding
round, and a no-window counterfactual, so the truncation effect is isolated.

Writes results/truncation_volume_sensitivity.csv.
"""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from pricing_experiments import Prices, Scenario, simulate_session

W = 128_000
NO_WINDOW = 100_000_000
VOLUMES = [250, 500, 750, 1000, 1250, 1500, 3000, 5000]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default="results"); a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    prices = Prices()
    rows = []
    for out_tok in VOLUMES:
        s = Scenario(200, 250, out_tok, W, 0.80, 0.95)
        r = simulate_session(s, prices)[-1]
        free = simulate_session(Scenario(200, 250, out_tok, NO_WINDOW, 0.80, 0.95), prices)[-1]
        delta = 250 + out_tok
        bind = W / delta if delta else None
        rows.append({
            "output_tokens_per_round": out_tok,
            "delta_tokens_per_round": delta,
            "window": W,
            "bind_round": round(bind, 1) if bind else "",
            "binds_within_200_rounds": int(bool(bind and bind <= 200)),
            "linear_total": round(r["linear_cumulative"], 4),
            "cache_total": round(r["cache_cumulative"], 4),
            "weighted_total": round(r["weighted_cumulative"], 4),
            "weighted_vs_cache_pct": round(100 * (r["weighted_cumulative"] / r["cache_cumulative"] - 1), 1),
            "cache_no_window_total": round(free["cache_cumulative"], 4),
            "weighted_no_window_total": round(free["weighted_cumulative"], 4),
        })
    path = out / "truncation_volume_sensitivity.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")
    for r in rows:
        print(f"  out={r['output_tokens_per_round']:>5}  bind={str(r['bind_round']):>6}  weighted vs cache {r['weighted_vs_cache_pct']:>+6.1f}%")


if __name__ == "__main__":
    main()
