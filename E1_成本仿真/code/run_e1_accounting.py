#!/usr/bin/env python3
"""E1: accounting identities, finite-window curves, and robustness grid."""
import argparse
from pathlib import Path
from pricing_experiments import Prices, Scenario, scenario_grid, simulate_session, write_csv, write_svg

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--outdir", default="output/experiments"); p.add_argument("--rounds", type=int, default=200); p.add_argument("--r", type=float, default=0.95); a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True); prices = Prices()
    rows = simulate_session(Scenario(rounds=a.rounds, r=a.r), prices)
    write_csv(out / "per_round_costs.csv", rows); write_svg(out / "corrected_cost_curves.svg", rows)
    write_csv(out / "scenario_robustness_grid.csv", scenario_grid(prices))
    print("E1 complete: accounting curves and robustness grid written.")

if __name__ == "__main__": main()
