#!/usr/bin/env python3
"""Supplement: API switching, intelligent routing, and agent-state scenarios."""
import argparse
from pathlib import Path
from pricing_experiments import Prices, agent_scenario_grid, routing_frequency_grid, switching_cost, write_csv

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--outdir", default="output/experiments"); a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True); prices = Prices()
    rows = [switching_cost(100_000, [10_000] * 10, r, prices, 0.90) | {"r": r} for r in (0.70, 0.80, 0.90, 0.95, 0.98, 0.99)]
    write_csv(out / "api_switching.csv", rows); write_csv(out / "routing_frequency.csv", routing_frequency_grid(prices)); write_csv(out / "agent_scenario_grid.csv", agent_scenario_grid(prices))
    print("Switching, routing, and agent scenario simulations complete.")

if __name__ == "__main__": main()
