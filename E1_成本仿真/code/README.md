# Long-context pricing experiments

See `实验与代码对照.md` for the experiment-to-code map. The `run_*.py`
files are separate entry points; `pricing_experiments.py` is their shared
calculation library and the run-all entry point.

Run the dependency-free simulations from the `E1_成本仿真/` root:

```bash
python3 code/pricing_experiments.py --outdir results
python3 -m unittest discover -s code -p 'test_*.py'
```

Outputs are written to `results/`:

- `per_round_costs.csv`: corrected marginal and cumulative trajectories;
- `provider_elasticity_sensitivity.csv`: provider usage/profit sensitivity;
- `developer_cost_predictability.csv`: Monte Carlo mean, dispersion, P95 and P99;
- `api_switching.csv`: incumbent cache, cold switch, and portable weighting;
- `scenario_robustness_grid.csv`: 180 workload/window/cache/discount combinations;
- `monte_carlo_seed_robustness.csv`: 20 independent simulation seeds;
- `routing_frequency.csv`: expected cost as a router switches models more often;
- `agent_scenario_grid.csv`: persistent tool observations versus ephemeral reasoning;
- `compression_policy_grid.csv`: hard truncation versus proactive summaries and weighted summaries across window sizes, triggers, compression ratios, and fidelity assumptions;
- `corrected_cost_curves.svg`: journal-ready vector illustration;
- `assumption_summary.csv`: the assumed values that must not be reported as estimates.

The default provider cost and demand response are illustrative assumptions. Replace
them with measured serving costs and estimated elasticity before drawing empirical
conclusions. The portable switching case also assumes that providers recognize a
standardized, verifiable context-age representation; current API caches are generally
provider-specific.
