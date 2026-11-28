#!/usr/bin/env python3
"""E7 simulation: context-window truncation and proactive compression policies.

Writes two artefacts: the policy grid (end-of-session totals) and the round-by-
round trajectory of the cumulative charge under truncation and under compression,
for both charging methods. Fidelity is assumed; real model evaluation is still
required.
"""
import argparse
from pathlib import Path
from pricing_experiments import (
    Prices, compression_policy_grid, compression_steady_state, memory_trajectory,
    write_csv,
)

WINDOWS = (128_000, 1_000_000)
POLICIES = ("hard_truncation", "summary_cache")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", default="output/experiments")
    a = p.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    prices = Prices()
    write_csv(out / "compression_policy_grid.csv", compression_policy_grid(prices))
    write_csv(out / "compression_steady_state.csv", compression_steady_state(prices))

    rows: list[dict] = []
    for window in WINDOWS:
        for policy in POLICIES:
            rows.extend(memory_trajectory(
                prices, policy=policy, rounds=1200, window=window,
                new_input=250, output=750, cache_hit=0.80, r=0.95,
                trigger_ratio=0.90, compression_ratio=0.10, fidelity=0.85,
            ))
    write_csv(out / "compression_trajectory.csv", rows)
    print("E7 simulation complete. Fidelity is assumed; real model evaluation is still required.")


if __name__ == "__main__":
    main()
