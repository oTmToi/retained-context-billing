#!/usr/bin/env python3
"""E5 simulation: provider demand-elasticity and profit threshold."""
import argparse
from pathlib import Path
from pricing_experiments import Prices, Scenario, provider_outcome, simulate_session, write_csv

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--outdir", default="output/experiments"); a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    session = simulate_session(Scenario(), Prices())[-1]; baseline = session["cache_cumulative"]; proposed = session["weighted_cumulative"]
    rows = [provider_outcome(baseline, proposed, 0.55 * baseline, 10_000, e / 10) for e in range(31)]
    write_csv(out / "provider_elasticity_sensitivity.csv", rows)
    print("E5 simulation complete. Real demand evidence is still required.")

if __name__ == "__main__": main()
