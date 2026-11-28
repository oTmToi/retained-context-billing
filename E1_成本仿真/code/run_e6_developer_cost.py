#!/usr/bin/env python3
"""E6 simulation: heterogeneous-user cost distribution and seed robustness."""
import argparse
from pathlib import Path
from pricing_experiments import Prices, developer_predictability, monte_carlo_seed_robustness, write_csv

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--outdir", default="output/experiments"); p.add_argument("--seed", type=int, default=20260913); a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True); prices = Prices()
    write_csv(out / "developer_cost_predictability.csv", developer_predictability(prices, a.seed))
    write_csv(
        out / "developer_cost_compressed.csv",
        developer_predictability(prices, a.seed, compress=(0.90, 0.10)),
    )
    write_csv(out / "monte_carlo_seed_robustness.csv", monte_carlo_seed_robustness(prices))
    print("E6 simulation complete. Replace synthetic users with SaaS logs for empirical claims.")

if __name__ == "__main__": main()
