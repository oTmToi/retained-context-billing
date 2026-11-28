#!/usr/bin/env python3
"""Re-run the calibrated simulation on REAL provider price schedules.

This script re-runs the simulation functions under each provider's published
price schedule (converted CNY -> USD at 7.1) and writes a side-by-side
comparison, so the headline numbers are stated on real prices.

    python3 code/run_real_prices.py --outdir results

Nothing in pricing_experiments.py is modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pricing_experiments import (
    Scenario,
    Prices,
    developer_predictability,
    scenario_grid,
    simulate_session,
    switching_cost,
    write_csv,
)

CNY = 7.1


def p(inp: float, cache: float, out: float) -> Prices:
    """Build a Prices object from a CNY-per-million schedule."""
    return Prices(inp / CNY, cache / CNY, out / CNY)


SCHEDULES = {
    "deepseek_flash(2%)": p(1.0, 0.02, 4.0),            # idle
    "deepseek_v4pro(3.3%)": p(4.5, 0.15, 13.5),         # idle
    "qwen3.8_flash(12.5%)": p(0.8, 0.10, 2.7),
}


def baseline(prices: Prices, rounds: int = 200, r: float = 0.95) -> dict:
    res = simulate_session(Scenario(rounds=rounds, r=r), prices)
    cache = res[-1]["cache_cumulative"]
    weighted = res[-1]["weighted_cumulative"]
    return {
        "cache_session_cost": round(cache, 4),
        "weighted_session_cost": round(weighted, 4),
        "weighted_vs_cache_advantage_pct": round(100 * (1 - weighted / cache), 1),
    }


def switching(prices: Prices, history: int = 100_000) -> dict:
    d = switching_cost(history, [history // 10] * 10, 0.95, prices, 0.90)
    return {
        "incumbent_cached": round(d["incumbent_cached_cost"], 6),
        "cold_switch": round(d["cold_switch_cost"], 6),
        "switching_premium_pct": round(d["cold_switch_premium_pct"], 1),
        "portable_saving_r095_pct": round(d["portable_vs_cold_saving_pct"], 1),
    }


def grid_summary(prices: Prices) -> dict:
    rows = scenario_grid(prices)
    adv = [r["weighted_vs_cache_change_pct"] for r in rows]
    cheaper = sum(1 for a in adv if a < 0)
    adv_sorted = sorted(adv)
    return {
        "combos": len(rows),
        "weighted_cheaper_share_pct": round(100 * cheaper / len(rows)),
        "grid_change_min_pct": round(adv_sorted[0], 1),
        "grid_change_median_pct": round(adv_sorted[len(adv_sorted) // 2], 1),
        "grid_change_max_pct": round(adv_sorted[-1], 1),
    }


def developer(prices: Prices) -> dict:
    m = {r["tariff"]: r for r in developer_predictability(prices, 20260913)}
    c, w = m["cache"], m["weighted"]
    return {
        "mean_change_pct": round(100 * (w["mean"] / c["mean"] - 1), 1),
        "p99_change_pct": round(100 * (w["p99"] / c["p99"] - 1), 1),
        "cv_change_pct": round(100 * (w["coefficient_of_variation"] / c["coefficient_of_variation"] - 1), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, prices in SCHEDULES.items():
        rows.append({"schedule": name, **baseline(prices), **switching(prices),
                     **grid_summary(prices), **developer(prices)})

    write_csv(out / "real_price_comparison.csv", rows)
    cols = ["schedule", "weighted_vs_cache_advantage_pct", "switching_premium_pct",
            "portable_saving_r095_pct", "weighted_cheaper_share_pct",
            "grid_change_median_pct", "mean_change_pct", "p99_change_pct", "cv_change_pct"]
    print("  ".join(c[:22].ljust(22) for c in cols))
    for r in rows:
        print("  ".join(str(r[c])[:22].ljust(22) for c in cols))
    print(f"\nwrote {out / 'real_price_comparison.csv'}")


if __name__ == "__main__":
    main()
