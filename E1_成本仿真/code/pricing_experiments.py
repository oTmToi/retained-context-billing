#!/usr/bin/env python3
"""Reproducible simulations for utility-weighted long-context pricing.

The script uses only Python's standard library.  It generates CSV result files
and an SVG figure, so it runs without NumPy, pandas, or Matplotlib.

Important: simulated demand and serving cost are assumptions, not empirical
estimates. Replace them with measured values before using the results as
evidence in a paper.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Migration/verification fee charged per provider switch, expressed as a fraction
# of the cold-start charge for the transferred history. This is a DESIGN ASSUMPTION,
# not a measurement: no experiment in this package measures migration cost. The 1.25%
# magnitude is inherited from the original placeholder calibration (0.005 / 0.4) and
# rescaled to the real price schedule; the cross-provider experiment (E4) measures the
# switching premium, not kappa.
MIGRATION_COST_FRACTION_OF_COLD = 0.0125


@dataclass(frozen=True)
class Prices:
    """Official Qwen 3.8-flash schedule (0.8 / 0.10 / 2.7 CNY per million),
    converted at 7.1 CNY/USD. This is the reference schedule used throughout the
    paper; other providers' schedules are supplied by run_real_prices.py."""
    input_per_million: float = 0.8 / 7.1
    cached_per_million: float = 0.10 / 7.1
    output_per_million: float = 2.7 / 7.1

    @property
    def pin(self) -> float:
        return self.input_per_million / 1_000_000

    @property
    def pcache(self) -> float:
        return self.cached_per_million / 1_000_000

    @property
    def pout(self) -> float:
        return self.output_per_million / 1_000_000


@dataclass(frozen=True)
class Scenario:
    rounds: int = 200
    new_input: int = 250
    output: int = 750
    window: int = 128_000
    cache_hit: float = 0.80
    r: float = 0.95
    historical_price_ratio: float = 1.0


@dataclass
class MemoryBlock:
    tokens: int
    utility_mass: float
    age: int = 0


def retained_blocks(block_sizes: Sequence[int], window: int) -> list[int]:
    """Tokens retained from each old block, preserving the newest first."""
    remaining = max(0, window)
    kept_reversed: list[int] = []
    for size in reversed(block_sizes):
        kept = min(size, remaining)
        kept_reversed.append(kept)
        remaining -= kept
    return list(reversed(kept_reversed))


def simulate_session(
    s: Scenario,
    prices: Prices,
    compress: tuple[float, float] | None = None,
) -> list[dict[str, float]]:
    """Return round-level charges under no-cache, cache, and r-weighted tariffs.

    ``compress=(trigger_ratio, compression_ratio)`` turns on the proactive
    compression rule of Appendix C.1's simulation: whenever the retained history
    exceeds ``trigger_ratio`` times the room left for the round's input and
    retained output, the oldest half of it is replaced by a summary of
    ``compression_ratio`` times its length, billed once as an input pass over
    what it replaces plus its own generation. With ``compress=None`` (the
    default) the arms keep every block that fits and the charges are unchanged.
    """
    if not 0 < s.r < 1:
        raise ValueError("r must lie strictly between zero and one")
    if not 0 <= s.cache_hit <= 1:
        raise ValueError("cache_hit must lie between zero and one")

    blocks: list[list[int]] = []          # [tokens, age], oldest first
    rows: list[dict[str, float]] = []
    cumulative = {"linear": 0.0, "cache": 0.0, "weighted": 0.0}
    compression_cost = 0.0

    for k in range(1, s.rounds + 1):
        available_window = max(0, s.window - s.new_input)
        if compress is not None:
            trigger_ratio, compression_ratio = compress
            capacity = max(0, s.window - s.new_input - s.output)
            history = sum(b[0] for b in blocks)
            if history > int(trigger_ratio * capacity):
                # Oldest half into one summary sitting at the oldest end with age
                # zero, exactly as simulate_memory_policy does.
                to_remove = max(1, history // 2)
                removed = 0
                while to_remove > 0 and blocks:
                    take = min(to_remove, blocks[0][0])
                    blocks[0][0] -= take
                    removed += take
                    to_remove -= take
                    if blocks[0][0] == 0:
                        blocks.pop(0)
                summary = max(1, math.ceil(removed * compression_ratio))
                blocks.insert(0, [summary, 0])
                one_cost = prices.pin * removed + prices.pout * summary
                compression_cost += one_cost
                cumulative["linear"] += one_cost
                cumulative["cache"] += one_cost
                cumulative["weighted"] += one_cost

        kept = retained_blocks([b[0] for b in blocks], available_window)
        first_kept = len(blocks) - len(kept)
        history_tokens = sum(kept)
        fresh = prices.pin * s.new_input
        generated = prices.pout * s.output

        linear = fresh + prices.pin * history_tokens + generated
        effective_cache_price = (
            s.cache_hit * prices.pcache + (1 - s.cache_hit) * prices.pin
        )
        cache = fresh + effective_cache_price * history_tokens + generated

        weighted_history = 0.0
        # Newest previous block has age zero, matching Equation (9) in the paper.
        for offset, tokens in enumerate(kept):
            weighted_history += tokens * (s.r ** blocks[first_kept + offset][1])
        weighted = (
            fresh
            + prices.pin * s.historical_price_ratio * weighted_history
            + generated
        )

        for key, value in (
            ("linear", linear), ("cache", cache), ("weighted", weighted)
        ):
            cumulative[key] += value

        rows.append(
            {
                "round": k,
                "history_tokens": history_tokens,
                "linear_marginal": linear,
                "cache_marginal": cache,
                "weighted_marginal": weighted,
                "linear_cumulative": cumulative["linear"],
                "cache_cumulative": cumulative["cache"],
                "weighted_cumulative": cumulative["weighted"],
                "compression_cost": compression_cost,
            }
        )
        # The block introduced this round carries age zero next round, matching
        # the convention of the original session simulation.
        for block in blocks:
            block[1] += 1
        blocks.append([s.new_input + s.output, 0])
    return rows


def provider_outcome(
    baseline_price: float,
    new_price: float,
    variable_cost: float,
    baseline_sessions: float,
    elasticity: float,
) -> dict[str, float]:
    """Constant-elasticity demand illustration for a representative session."""
    if min(baseline_price, new_price) <= 0 or variable_cost < 0:
        raise ValueError("prices must be positive and cost non-negative")
    new_sessions = baseline_sessions * (new_price / baseline_price) ** (-elasticity)
    baseline_profit = baseline_sessions * (baseline_price - variable_cost)
    new_profit = new_sessions * (new_price - variable_cost)
    return {
        "elasticity": elasticity,
        "baseline_sessions": baseline_sessions,
        "weighted_sessions": new_sessions,
        "usage_change_pct": 100 * (new_sessions / baseline_sessions - 1),
        "baseline_profit": baseline_profit,
        "weighted_profit": new_profit,
        "profit_change_pct": (
            100 * (new_profit / baseline_profit - 1)
            if baseline_profit != 0
            else math.nan
        ),
    }


def switching_cost(
    history_tokens: int,
    age_blocks: Sequence[int],
    r: float,
    prices: Prices,
    incumbent_cache_hit: float,
) -> dict[str, float]:
    """Compare incumbent cache, cold-switch, and portable utility weighting.

    The portable case assumes that a new provider accepts verifiable age/block
    metadata. This is a proposed interoperability rule, not current API behavior.
    """
    if sum(age_blocks) != history_tokens:
        raise ValueError("age_blocks must sum to history_tokens")
    incumbent = history_tokens * (
        incumbent_cache_hit * prices.pcache
        + (1 - incumbent_cache_hit) * prices.pin
    )
    cold_switch = history_tokens * prices.pin
    portable = prices.pin * sum(size * r**age for age, size in enumerate(age_blocks))
    return {
        "history_tokens": history_tokens,
        "incumbent_cached_cost": incumbent,
        "cold_switch_cost": cold_switch,
        "portable_weighted_cost": portable,
        "cold_switch_premium_pct": 100 * (cold_switch / incumbent - 1),
        "portable_vs_cold_saving_pct": 100 * (1 - portable / cold_switch),
    }


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def developer_predictability(
    prices: Prices, seed: int, users: int = 2000,
    compress: tuple[float, float] | None = None,
) -> list[dict[str, float]]:
    """Monte Carlo distribution of monthly user cost under heterogeneous usage.

    ``compress`` is forwarded to simulate_session, so the same population can be
    priced with proactive compression switched on.
    """
    rng = random.Random(seed)
    totals = {"linear": [], "cache": [], "weighted": []}
    for _ in range(users):
        rounds = max(2, min(500, int(rng.lognormvariate(3.3, 0.9))))
        new_input = max(20, int(rng.lognormvariate(5.3, 0.55)))
        output = max(50, int(rng.lognormvariate(6.2, 0.55)))
        hit = min(0.98, max(0.20, rng.betavariate(7, 2)))
        r = min(0.99, max(0.70, rng.gauss(0.93, 0.025)))
        rows = simulate_session(
            Scenario(rounds, new_input, output, 128_000, hit, r), prices,
            compress=compress,
        )
        for tariff in totals:
            totals[tariff].append(rows[-1][f"{tariff}_cumulative"])

    result = []
    for tariff, values in totals.items():
        result.append(
            {
                "tariff": tariff,
                "users": users,
                "mean": statistics.fmean(values),
                "stdev": statistics.stdev(values),
                "p50": quantile(values, 0.50),
                "p95": quantile(values, 0.95),
                "p99": quantile(values, 0.99),
                "coefficient_of_variation": statistics.stdev(values)
                / statistics.fmean(values),
            }
        )
    return result


def two_part_and_tiered(
    prices: Prices, seed: int = 20260913, users: int = 2000
) -> list[dict[str, float | str]]:
    """Benchmark the weighted tariff against two standard instruments on the same
    Monte Carlo user population (same seed and draws as developer_predictability).

      two_part : B = F + alpha * C  with F = (1 - alpha) * mean(C), hence
                 revenue-neutral against the cache tariff by construction.
      tiered   : the effective cache rate on retained history up to T tokens and
                 beta times that rate beyond T; the revenue change is reported
                 rather than neutralised.

    Every row reports the change in the mean, P50, P95, P99 and the coefficient of
    variation relative to the cache tariff, plus the revenue change.
    """
    rng = random.Random(seed)
    cache_bills: list[float] = []
    weighted_bills: list[float] = []
    tier_profiles: list[list[tuple[float, float, float]]] = []
    for _ in range(users):
        rounds = max(2, min(500, int(rng.lognormvariate(3.3, 0.9))))
        new_input = max(20, int(rng.lognormvariate(5.3, 0.55)))
        output = max(50, int(rng.lognormvariate(6.2, 0.55)))
        hit = min(0.98, max(0.20, rng.betavariate(7, 2)))
        r = min(0.99, max(0.70, rng.gauss(0.93, 0.025)))
        rows = simulate_session(
            Scenario(rounds, new_input, output, 128_000, hit, r), prices
        )
        cache_bills.append(rows[-1]["cache_cumulative"])
        weighted_bills.append(rows[-1]["weighted_cumulative"])
        eff = hit * prices.pcache + (1 - hit) * prices.pin
        fixed = prices.pin * new_input + prices.pout * output
        tier_profiles.append([(fixed, row["history_tokens"], eff) for row in rows])

    def summary(values: list[float]) -> dict[str, float]:
        mean = statistics.fmean(values)
        return {
            "mean": mean,
            "p50": quantile(values, 0.50),
            "p95": quantile(values, 0.95),
            "p99": quantile(values, 0.99),
            "cv": statistics.stdev(values) / mean,
        }

    base = summary(cache_bills)
    weighted = summary(weighted_bills)

    def row(name: str, param: str, values: list[float]) -> dict[str, float | str]:
        s = summary(values)
        return {
            "instrument": name,
            "parameter": param,
            "mean_change_pct": 100 * (s["mean"] / base["mean"] - 1),
            "p50_change_pct": 100 * (s["p50"] / base["p50"] - 1),
            "p95_change_pct": 100 * (s["p95"] / base["p95"] - 1),
            "p99_change_pct": 100 * (s["p99"] / base["p99"] - 1),
            "cv_change_pct": 100 * (s["cv"] / base["cv"] - 1),
            "revenue_change_pct": 100 * (s["mean"] / base["mean"] - 1),
        }

    out: list[dict[str, float | str]] = [
        row("weighted", "r=0.95 (paper)", weighted_bills)
    ]

    # (a) revenue-neutral two-part tariffs over an alpha grid
    for alpha in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50):
        f = (1 - alpha) * base["mean"]
        bills = [f + alpha * c for c in cache_bills]
        out.append(row("two_part", f"alpha={alpha:.2f}", bills))

    # alpha that reproduces the weighted tariff's P99 change
    target = 100 * (weighted["p99"] / base["p99"] - 1)
    best = min(
        ((abs(100 * (quantile([(1 - a) * base["mean"] + a * c for c in cache_bills], 0.99)
                    / base["p99"] - 1) - target), a)
         for a in [i / 1000 for i in range(300, 1001, 1)]),
        key=lambda t: t[0],
    )[1]
    matched = [(1 - best) * base["mean"] + best * c for c in cache_bills]
    out.append(
        row("two_part_matched", f"alpha={best:.3f},F=${(1 - best) * base['mean']:.5f}", matched)
    )

    # (b) length-tiered volumetric tariff, made revenue-neutral by a fixed fee so
    #     that only the shape of the distribution is compared
    for tier in (64_000, 32_000, 16_000):
        for beta in (0.5, 0.25, 0.10):
            raw = [
                sum(
                    fixed
                    + eff * min(hist, tier)
                    + beta * eff * max(0, hist - tier)
                    for fixed, hist, eff in profile
                )
                for profile in tier_profiles
            ]
            fee = base["mean"] - statistics.fmean(raw)
            out.append(
                row("tiered", f"T={tier // 1000}K,beta={beta:.2f},F=${fee:.5f}",
                    [b + fee for b in raw])
            )

    # (c) both instruments re-calibrated to the *weighted tariff's* revenue, with
    #     their parameters chosen so that P99 matches it as well. Comparing
    #     instruments that collect different amounts puts a tariff that gives
    #     revenue away against ones that do not, so this is the fair basis.
    w_mean, w_p99 = weighted["mean"], weighted["p99"]
    a_m = (w_p99 - w_mean) / (base["p99"] - base["mean"])
    f_m = w_mean - a_m * base["mean"]
    out.append(row("two_part_matched_revenue", f"alpha={a_m:.3f},F=${f_m:.5f}",
                   [f_m + a_m * c for c in cache_bills]))
    best = None
    for tier in (96_000, 64_000, 48_000, 32_000, 24_000, 16_000):
        for beta in [i / 100 for i in range(0, 101, 2)]:
            raw = [sum(fx + eff * min(h, tier) + beta * eff * max(0, h - tier)
                       for fx, h, eff in profile) for profile in tier_profiles]
            fee = w_mean - statistics.fmean(raw)
            bills = [b + fee for b in raw]
            d = abs(quantile(bills, 0.99) - w_p99)
            if best is None or d < best[0]:
                best = (d, tier, beta, fee, bills)
    _d, tier, beta, fee, bills = best
    out.append(row("tiered_matched_revenue",
                   f"T={tier // 1000}K,beta={beta:.2f},F=${fee:.5f}", bills))
    return out


def scenario_grid(prices: Prices) -> list[dict[str, float | str]]:
    """Robustness grid across workloads, cache rates, windows, and r values."""
    workloads = {
        "basic_dialogue": (50, 1500),
        "long_generation": (1000, 5000),
        "agent_reasoning": (1000, 5000),
        "image_dialogue": (581, 1120),
        "repository_qa": (2000, 1200),
    }
    rows: list[dict[str, float | str]] = []
    for workload, (new_input, output) in workloads.items():
        for window in (32_000, 128_000):
            for hit in (0.50, 0.80, 0.95):
                for r in (0.70, 0.80, 0.90, 0.95, 0.98, 0.99):
                    result = simulate_session(
                        Scenario(200, new_input, output, window, hit, r), prices
                    )[-1]
                    cache = result["cache_cumulative"]
                    weighted = result["weighted_cumulative"]
                    rows.append(
                        {
                            "workload": workload,
                            "window": window,
                            "cache_hit": hit,
                            "r": r,
                            "cache_total": cache,
                            "weighted_total": weighted,
                            "weighted_vs_cache_change_pct": 100 * (weighted / cache - 1),
                        }
                    )
    return rows


def monte_carlo_seed_robustness(prices: Prices) -> list[dict[str, float | int]]:
    """Repeat the heterogeneous-user simulation across fixed independent seeds."""
    rows: list[dict[str, float | int]] = []
    for seed in range(20260901, 20260921):
        metrics = {r["tariff"]: r for r in developer_predictability(prices, seed, 500)}
        cache, weighted = metrics["cache"], metrics["weighted"]
        rows.append(
            {
                "seed": seed,
                "users": 500,
                "mean_change_pct": 100 * (weighted["mean"] / cache["mean"] - 1),
                "p95_change_pct": 100 * (weighted["p95"] / cache["p95"] - 1),
                "p99_change_pct": 100 * (weighted["p99"] / cache["p99"] - 1),
                "cv_change_pct": 100
                * (
                    weighted["coefficient_of_variation"]
                    / cache["coefficient_of_variation"]
                    - 1
                ),
            }
        )
    return rows


def routing_frequency_grid(prices: Prices) -> list[dict[str, float]]:
    """Expected historical charge as a router switches providers more often."""
    history = 100_000
    warm_hit = 0.90
    r = 0.95
    blocks = [10_000] * 10  # newest-to-oldest convention is immaterial here
    warm = history * (warm_hit * prices.pcache + (1 - warm_hit) * prices.pin)
    cold = history * prices.pin
    # Design assumption (see MIGRATION_COST_FRACTION_OF_COLD); scales with the
    # cold-start charge of the history actually being transferred.
    migration_cost = MIGRATION_COST_FRACTION_OF_COLD * cold
    portable_base = prices.pin * sum(size * r**age for age, size in enumerate(blocks))
    rows = []
    for switch_rate in (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0):
        cache_expected = (1 - switch_rate) * warm + switch_rate * cold
        # The portable rule prices only history that is actually moved, so a
        # round that stays with the incumbent is still served from its own warm
        # cache. (An earlier version applied the age weights to the whole
        # history at every switch rate, which contradicted Section 5.3.)
        portable_expected = (1 - switch_rate) * warm + switch_rate * (
            portable_base + migration_cost
        )
        rows.append(
            {
                "switch_rate": switch_rate,
                "history_tokens": history,
                "warm_cache_expected_cost": warm,
                "cold_cost": cold,
                "cache_router_expected_cost": cache_expected,
                "portable_router_expected_cost": portable_expected,
                "portable_vs_cache_router_change_pct": 100
                * (portable_expected / cache_expected - 1),
                "assumed_migration_cost_per_switch": migration_cost,
            }
        )
    return rows


def agent_scenario_grid(prices: Prices) -> list[dict[str, float | int]]:
    """Separate persistent tool observations from ephemeral reasoning tokens."""
    rows: list[dict[str, float | int]] = []
    for tool_tokens in (0, 500, 5_000):
        for reasoning_tokens in (0, 1_000, 5_000):
            s = Scenario(
                rounds=100,
                new_input=500 + tool_tokens,
                output=1_000,
                window=128_000,
                cache_hit=0.80,
                r=0.95,
            )
            result = simulate_session(s, prices)[-1]
            # Reasoning is ephemeral and is charged once per round at output price.
            reasoning_charge = 100 * reasoning_tokens * prices.pout
            rows.append(
                {
                    "rounds": 100,
                    "tool_tokens_per_round_persistent": tool_tokens,
                    "reasoning_tokens_per_round_ephemeral": reasoning_tokens,
                    "cache_total": result["cache_cumulative"] + reasoning_charge,
                    "weighted_total": result["weighted_cumulative"] + reasoning_charge,
                    "weighted_vs_cache_change_pct": 100
                    * (
                        (result["weighted_cumulative"] + reasoning_charge)
                        / (result["cache_cumulative"] + reasoning_charge)
                        - 1
                    ),
                }
            )
    return rows


def _trim_oldest(blocks: list[MemoryBlock], tokens_to_remove: int) -> tuple[int, float]:
    """Remove tokens from oldest blocks and return removed tokens and utility."""
    removed_tokens, removed_utility = 0, 0.0
    while tokens_to_remove > 0 and blocks:
        block = blocks[0]
        take = min(tokens_to_remove, block.tokens)
        fraction = take / block.tokens
        removed_tokens += take
        removed_utility += block.utility_mass * fraction
        block.tokens -= take
        block.utility_mass *= 1 - fraction
        tokens_to_remove -= take
        if block.tokens == 0:
            blocks.pop(0)
    return removed_tokens, removed_utility


def simulate_memory_policy(
    prices: Prices,
    *,
    policy: str,
    rounds: int,
    window: int,
    new_input: int,
    output: int,
    cache_hit: float,
    r: float,
    trigger_ratio: float = 1.0,
    compression_ratio: float = 0.1,
    fidelity: float = 0.85,
) -> dict[str, float | int | str]:
    """Simulate hard truncation, cached summaries, or weighted summaries.

    A summary preserves ``fidelity`` times the removed utility mass and occupies
    ``compression_ratio`` times the removed tokens. Compression itself is
    charged as one input pass plus generated summary tokens. Utility mass is a
    calibrated proxy and must be replaced by task-quality measurements.
    """
    if policy not in {"hard_truncation", "summary_cache", "weighted_summary"}:
        raise ValueError("unknown memory policy")
    blocks: list[MemoryBlock] = []
    total_charge = compression_cost = 0.0
    cache_charge = 0.0
    weighted_charge = 0.0
    total_original_utility = 0.0
    compression_count = compressed_tokens = evicted_tokens = 0
    occupancies: list[int] = []

    for _ in range(rounds):
        for block in blocks:
            block.age += 1
        # Reserve room for both the current input and its expected retained
        # output.  This makes the post-round state feasible for the advertised
        # context window instead of allowing a one-output-block overshoot.
        capacity = max(0, window - new_input - output)

        if policy != "hard_truncation":
            trigger = int(trigger_ratio * capacity)
            history = sum(b.tokens for b in blocks)
            if history > trigger:
                # Compress the oldest half of the current history. This creates
                # hysteresis and avoids compressing on every subsequent round.
                target_remove = max(1, history // 2)
                removed, removed_utility = _trim_oldest(blocks, target_remove)
                summary_tokens = max(1, math.ceil(removed * compression_ratio))
                blocks.insert(
                    0,
                    MemoryBlock(summary_tokens, fidelity * removed_utility, age=0),
                )
                compression_count += 1
                compressed_tokens += removed
                one_cost = prices.pin * removed + prices.pout * summary_tokens
                compression_cost += one_cost
                total_charge += one_cost

        history = sum(b.tokens for b in blocks)
        if history > capacity:
            removed, _ = _trim_oldest(blocks, history - capacity)
            evicted_tokens += removed

        fresh_and_output = prices.pin * new_input + prices.pout * output
        effective_cache = cache_hit * prices.pcache + (1 - cache_hit) * prices.pin
        hist_cache = effective_cache * sum(b.tokens for b in blocks)
        hist_weighted = prices.pin * sum(b.tokens * r**b.age for b in blocks)
        # Both charging methods are reported for every memory policy, so that the
        # policy (truncate vs compress) and the tariff (cache vs weighted) are
        # not confounded in one column.
        cache_charge += fresh_and_output + hist_cache
        weighted_charge += fresh_and_output + hist_weighted
        total_charge += fresh_and_output + (
            hist_weighted if policy == "weighted_summary" else hist_cache
        )

        new_tokens = new_input + output
        blocks.append(MemoryBlock(new_tokens, float(new_tokens), age=0))
        total_original_utility += new_tokens
        occupancies.append(sum(b.tokens for b in blocks))

    retained_utility = sum(b.utility_mass for b in blocks)
    return {
        "policy": policy,
        "rounds": rounds,
        "window": window,
        "trigger_ratio": trigger_ratio,
        "compression_ratio": compression_ratio,
        "fidelity": fidelity,
        "total_charge": total_charge,
        "cache_charge": cache_charge + compression_cost,
        "weighted_charge": weighted_charge + compression_cost,
        "compression_cost": compression_cost,
        "compression_count": compression_count,
        "compressed_tokens": compressed_tokens,
        "evicted_tokens": evicted_tokens,
        "mean_occupancy": statistics.fmean(occupancies),
        "p95_occupancy": quantile(occupancies, 0.95),
        "final_utility_retention_pct": 100 * retained_utility / total_original_utility,
    }


def memory_trajectory(
    prices: Prices,
    *,
    policy: str,
    rounds: int,
    window: int,
    new_input: int,
    output: int,
    cache_hit: float,
    r: float,
    trigger_ratio: float = 1.0,
    compression_ratio: float = 0.1,
    fidelity: float = 0.85,
) -> list[dict]:
    """Round-by-round cumulative charge under a memory policy, both tariffs.

    Same mechanics as ``simulate_memory_policy`` but returns the whole path, so
    that the effect of truncation and compression can be read as it accumulates
    rather than only at the end of the session.
    """
    if policy not in {"hard_truncation", "summary_cache", "weighted_summary"}:
        raise ValueError("unknown memory policy")
    blocks: list[MemoryBlock] = []
    compression_cost = 0.0
    cache_cum = weighted_cum = 0.0
    compressions = 0
    rows: list[dict] = []
    for k in range(1, rounds + 1):
        for block in blocks:
            block.age += 1
        capacity = max(0, window - new_input - output)
        if policy != "hard_truncation":
            history = sum(b.tokens for b in blocks)
            if history > int(trigger_ratio * capacity):
                removed, removed_utility = _trim_oldest(blocks, max(1, history // 2))
                summary_tokens = max(1, math.ceil(removed * compression_ratio))
                blocks.insert(0, MemoryBlock(summary_tokens, fidelity * removed_utility, age=0))
                compression_cost += prices.pin * removed + prices.pout * summary_tokens
                compressions += 1
        history = sum(b.tokens for b in blocks)
        waited = history > capacity
        if waited:
            _trim_oldest(blocks, history - capacity)
        fresh_and_output = prices.pin * new_input + prices.pout * output
        effective_cache = cache_hit * prices.pcache + (1 - cache_hit) * prices.pin
        cache_cum += fresh_and_output + effective_cache * sum(b.tokens for b in blocks)
        weighted_cum += fresh_and_output + prices.pin * sum(b.tokens * r**b.age for b in blocks)
        rows.append({
            "round": k, "policy": policy, "window": window,
            "cache_cumulative": round(cache_cum + compression_cost, 6),
            "weighted_cumulative": round(weighted_cum + compression_cost, 6),
            "compressions": compressions,
            "history_bound": int(waited),
        })
        new_tokens = new_input + output
        blocks.append(MemoryBlock(new_tokens, float(new_tokens), age=0))
    return rows


def compression_policy_grid(prices: Prices) -> list[dict[str, float | int | str]]:
    """Grid for window size, proactive trigger, compression, and fidelity."""
    rows: list[dict[str, float | int | str]] = []
    for window in (32_000, 128_000, 1_000_000):
        # One hard-truncation benchmark per window.
        rows.append(
            simulate_memory_policy(
                prices,
                policy="hard_truncation",
                rounds=1200,
                window=window,
                new_input=250,
                output=750,
                cache_hit=0.80,
                r=0.95,
            )
        )
        for trigger in (0.75, 0.80, 0.90, 1.00):
            for ratio in (0.05, 0.10, 0.20):
                for fidelity in (0.70, 0.85, 0.95):
                    for policy in ("summary_cache", "weighted_summary"):
                        rows.append(
                            simulate_memory_policy(
                                prices,
                                policy=policy,
                                rounds=1200,
                                window=window,
                                new_input=250,
                                output=750,
                                cache_hit=0.80,
                                r=0.95,
                                trigger_ratio=trigger,
                                compression_ratio=ratio,
                                fidelity=fidelity,
                            )
                        )
    return rows


def compression_steady_state(
    prices: Prices,
    rounds: int = 9_600,
    triggers: Sequence[float] = (0.75, 0.80, 0.90, 1.00),
) -> list[dict[str, float | int | str]]:
    """The trigger sweep of compression_policy_grid, run long enough for the
    working set to reach its stationary cycle at every window.

    The 1,200-round run in compression_policy_grid is still in its ramp at 1M:
    the window first fills at round 1{,}001 and one compression cycle is about
    405 rounds, so its 1M entries are transients rather than steady states.
    """
    rows: list[dict[str, float | int | str]] = []
    for window in (32_000, 128_000, 1_000_000):
        rows.append(
            simulate_memory_policy(
                prices, policy="hard_truncation", rounds=rounds, window=window,
                new_input=250, output=750, cache_hit=0.80, r=0.95,
            )
        )
        for trigger in triggers:
            rows.append(
                simulate_memory_policy(
                    prices, policy="summary_cache", rounds=rounds, window=window,
                    new_input=250, output=750, cache_hit=0.80, r=0.95,
                    trigger_ratio=trigger, compression_ratio=0.10, fidelity=0.85,
                )
            )
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg_polyline(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_svg(path: Path, rows: Sequence[dict[str, float]]) -> None:
    width, height, margin = 960, 520, 62
    plot_w, plot_h = width - 2 * margin, height - 2 * margin
    max_x = rows[-1]["round"]
    max_y = max(r["linear_marginal"] for r in rows)
    colors = {"linear": "#222222", "cache": "#2878b5", "weighted": "#d95f02"}
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>',
        f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-family="Arial" font-size="16">Interaction round</text>',
        f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="Arial" font-size="16">Marginal charge (USD)</text>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Corrected per-round cost trajectories</text>',
    ]
    for idx, tariff in enumerate(("linear", "cache", "weighted")):
        key = f"{tariff}_marginal"
        points = [
            (
                margin + plot_w * (r["round"] - 1) / max(1, max_x - 1),
                height - margin - plot_h * r[key] / max_y,
            )
            for r in rows
        ]
        elements.append(
            f'<polyline points="{svg_polyline(points)}" fill="none" stroke="{colors[tariff]}" stroke-width="2.5"/>'
        )
        lx, ly = width - 245, 62 + idx * 25
        elements.extend(
            [
                f'<line x1="{lx}" y1="{ly}" x2="{lx+32}" y2="{ly}" stroke="{colors[tariff]}" stroke-width="3"/>',
                f'<text x="{lx+40}" y="{ly+5}" font-family="Arial" font-size="15">{tariff.title()}</text>',
            ]
        )
    elements.append("</svg>")
    path.write_text("\n".join(elements), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="output/experiments")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--r", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prices = Prices()
    session = simulate_session(Scenario(rounds=args.rounds, r=args.r), prices)
    write_csv(outdir / "per_round_costs.csv", session)
    write_svg(outdir / "corrected_cost_curves.svg", session)

    baseline = session[-1]["cache_cumulative"]
    proposed = session[-1]["weighted_cumulative"]
    # Assumed: variable cost equals 55% of baseline revenue. Replace with measured serving cost.
    assumed_cost = 0.55 * baseline
    sensitivity = [
        provider_outcome(baseline, proposed, assumed_cost, 10_000, e / 10)
        for e in range(0, 31)
    ]
    write_csv(outdir / "provider_elasticity_sensitivity.csv", sensitivity)

    switching = [
        switching_cost(
            100_000,
            [10_000] * 10,
            r,
            prices,
            incumbent_cache_hit=0.90,
        )
        | {"r": r}
        for r in (0.70, 0.80, 0.90, 0.95, 0.98, 0.99)
    ]
    write_csv(outdir / "api_switching.csv", switching)
    write_csv(
        outdir / "developer_cost_predictability.csv",
        developer_predictability(prices, args.seed),
    )
    write_csv(
        outdir / "two_part_comparison.csv",
        two_part_and_tiered(prices, args.seed),
    )
    write_csv(outdir / "scenario_robustness_grid.csv", scenario_grid(prices))
    write_csv(
        outdir / "monte_carlo_seed_robustness.csv",
        monte_carlo_seed_robustness(prices),
    )
    write_csv(outdir / "routing_frequency.csv", routing_frequency_grid(prices))
    write_csv(outdir / "agent_scenario_grid.csv", agent_scenario_grid(prices))
    write_csv(
        outdir / "compression_policy_grid.csv",
        compression_policy_grid(prices),
    )

    summary = {
        "baseline_cache_session_cost": baseline,
        "weighted_session_cost": proposed,
        "assumed_provider_variable_cost": assumed_cost,
        "weighted_vs_cache_saving_pct": 100 * (1 - proposed / baseline),
        "warning": "Serving cost and demand elasticity are assumptions, not estimates.",
    }
    write_csv(outdir / "assumption_summary.csv", [summary])
    print(f"Wrote experiment outputs to {outdir.resolve()}")


if __name__ == "__main__":
    main()
