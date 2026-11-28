import math
import unittest

from pricing_experiments import (
    Prices,
    Scenario,
    agent_scenario_grid,
    compression_policy_grid,
    retained_blocks,
    routing_frequency_grid,
    scenario_grid,
    simulate_session,
)


class PricingExperimentTests(unittest.TestCase):
    def test_partial_window_retention(self):
        self.assertEqual(retained_blocks([100, 100, 100], 150), [0, 50, 100])

    def test_weighted_marginal_is_monotone_before_window_binds(self):
        rows = simulate_session(
            Scenario(rounds=80, new_input=50, output=150, window=1_000_000, r=0.9),
            Prices(),
        )
        values = [row["weighted_marginal"] for row in rows]
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))

    def test_cumulative_equals_sum_of_marginal(self):
        rows = simulate_session(Scenario(rounds=30), Prices())
        for tariff in ("linear", "cache", "weighted"):
            expected = sum(row[f"{tariff}_marginal"] for row in rows)
            self.assertTrue(
                math.isclose(rows[-1][f"{tariff}_cumulative"], expected, rel_tol=1e-12)
            )

    def test_robustness_grid_is_complete(self):
        rows = scenario_grid(Prices())
        self.assertEqual(len(rows), 5 * 2 * 3 * 6)
        self.assertTrue(all(math.isfinite(float(r["weighted_total"])) for r in rows))

    def test_scenario_extensions_are_complete(self):
        self.assertEqual(len(routing_frequency_grid(Prices())), 7)
        self.assertEqual(len(agent_scenario_grid(Prices())), 9)

    def test_compression_grid_and_window_constraint(self):
        rows = compression_policy_grid(Prices())
        self.assertEqual(len(rows), 3 * (1 + 4 * 3 * 3 * 2))
        self.assertTrue(all(float(r["p95_occupancy"]) <= int(r["window"]) for r in rows))


if __name__ == "__main__":
    unittest.main()
