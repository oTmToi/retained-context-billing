#!/usr/bin/env python3
"""Traceable artefact for the coverage quantities quoted in Section 10.1.

Every number that appears in the paper's coverage paragraph ("of order
2--4e4 tokens", "roughly 1e5 tokens at a hit rate of 0.8", "r >= 0.83",
"r <= 0.99", and the L*(h) table) is produced here so that it can be traced to
a script output rather than to prose.

Scope of the accounting (the "component condition", see Section 10.1):
    the numerator is the *historical* charge alone,  P_h*Delta/(1-r).
The new-input and output terms are billed at full price and do not depend on r,
so they are excluded, exactly as the revised Section 10.1 states. For reference,
include_io=True also reports the whole-round variant of Section 4.4, under which
the new-content revenue alone already exceeds the cold re-send cost at the
baseline calibration (that is the footnote in the paper).

Inputs: Prices() from pricing_experiments (Qwen 3.8-flash, 0.8/0.10/2.7 CNY per
million at 7.1 CNY/USD) and the measured cold-prefill slope S from E3.

Writes results/r_feasible_interval.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pricing_experiments import Prices

# Measured cold-prefill slope, USD per token (E3, 4K--64K linear segment).
S = 1.345e-8
DELTA = 250          # baseline accumulation, tokens per round (Table 3)
CONTEXT = 65_536     # reference context length for the r bounds
H_BASE = 0.80        # baseline cache-hit rate (Table 3)
R_FOR_LSTAR = 0.90   # the cover-bounding discount used throughout Section 10.1
R_COMPETITIVE = 0.99  # upper bound: above this the tariff loses to the cache rate
R_PAPER = 0.83       # value reported in the paper (truncated from r_min)
R_BASELINE = 0.95    # baseline utility parameter (Table 3)


def historical_charge(prices: Prices, delta: int, r: float, window: int) -> float:
    """P_h*Delta*(1-r^J)/(1-r), the steady per-round historical charge.

    As the window fills, J grows and the bracket tends to 1/(1-r), so the charge
    is bounded by P_h*Delta/(1-r): it does not grow with the retained history.
    """
    j = max(1, window // delta)
    return prices.pin * delta * (1 - r ** j) / (1 - r)


def coverage_ceiling(prices: Prices, h: float, r: float = R_FOR_LSTAR,
                     delta: int = DELTA, window: int = CONTEXT) -> float:
    """L*(h): context length at which the historical charge equals the expected
    per-round cold re-send cost (1-h)*L*S."""
    return historical_charge(prices, delta, r, window) / ((1 - h) * S)


def r_min(prices: Prices, h: float, window: int, delta: int = DELTA) -> float:
    """Smallest r at which the historical charge covers the expected cold re-send."""
    lo, hi = 1e-6, 0.999999
    for _ in range(200):
        mid = (lo + hi) / 2
        if historical_charge(prices, delta, mid, window) >= (1 - h) * window * S:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    prices = Prices()
    rows: list[dict] = []

    def add(quantity, key, value, unit, note):
        rows.append({"quantity": quantity, "key": key, "value": value,
                     "unit": unit, "note": note})

    for h in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        add("coverage_ceiling_L_star", f"h={h:.2f}", round(coverage_ceiling(prices, h)),
            "tokens", f"Delta={DELTA}, r={R_FOR_LSTAR}, historical charge only")

    r64 = r_min(prices, H_BASE, CONTEXT)
    add("r_lower_bound", f"L={CONTEXT},h={H_BASE}", round(r64, 4), "dimensionless",
        "historical charge covers (1-h)*L*S; paper reports 0.83")
    add("r_lower_bound_paper", f"L={CONTEXT},h={H_BASE}", R_PAPER, "dimensionless",
        "value quoted in Section 10.1 (conservative truncation of r_min)")
    add("r_upper_bound", "competitive", R_COMPETITIVE, "dimensionless",
        "above this the weighted history charge loses to the incumbent cache rate")

    io_round = prices.pin * DELTA + prices.pout * 750
    cold64 = (1 - H_BASE) * CONTEXT * S
    add("whole_round_io_revenue", f"L={CONTEXT},h={H_BASE}", round(io_round, 10),
        "USD/round", "new-input + output billed at full price (Section 4.4 view)")
    add("cold_resend_cost", f"L={CONTEXT},h={H_BASE}", round(cold64, 10),
        "USD/round", "expected per-round cold re-send cost (1-h)*L*S")
    add("whole_round_bound_degenerates", f"L={CONTEXT},h={H_BASE}",
        bool(io_round >= cold64), "bool",
        "True: under the whole-round view the r lower bound vanishes at this point")

    # Coverage ratio at the three lengths the paper quotes, under the baseline
    # calibration of Table 3 (Delta=250, r=0.95, h=0.80).  By construction
    # ratio(L) = L*(h,r)/L, since L* is the length at which the ratio is one.
    lstar_baseline = coverage_ceiling(prices, H_BASE, R_BASELINE)
    add("coverage_ceiling_L_star", f"h={H_BASE},r={R_BASELINE}",
        round(lstar_baseline), "tokens",
        f"Delta={DELTA}, historical charge only; = ratio 1 length")
    for L in (32_768, 128_000, 1_048_576):
        add("coverage_ratio", f"L={L},h={H_BASE},r={R_BASELINE}",
            round(lstar_baseline / L, 2), "ratio",
            "historical charge / expected cold re-send (1-h)*L*S")

    path = out / "r_feasible_interval.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "key", "value", "unit", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}  ({len(rows)} rows)")
    for r in rows:
        print(f"  {r['quantity']:28s} {r['key']:22s} {str(r['value']):>22s}  {r['unit']}")


if __name__ == "__main__":
    main()
