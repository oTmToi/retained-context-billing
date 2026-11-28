#!/usr/bin/env python3
"""E3: cost analysis (plan section 五, 成本计算).

Reads `e3_gpu_cost_raw.csv` and computes, for each context length:

  Two cost bases
    (1) rental   = GPU hourly price x occupied time
    (2) energy   = energy cost + amortised hardware
        (the raw CSV already carries both columns; this script aggregates)

  Four metrics per pricing tariff (linear / cache / utility-weighted)
    (0) variable cost per request          G_k
    (1) charge - variable cost             revenue above cost
    (2) cost coverage ratio                charge / cost
    (3) contribution profit per GPU hour   (charge - cost) / (latency/3600)
    (4) break-even price per context length  the price at which charge = cost

The tariff charges are computed from the same formulas as the paper (Eq. 3-6),
using the measured token counts and the published price schedule supplied via
--pin/--pcache/--pout, so the comparison is apples-to-apples.

Usage
-----
    python e3_analyze.py --input results/e3_gpu_cost_raw.csv \
        --pin 5.0 --pcache 0.5 --pout 30.0 --r 0.90
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    rows = []
    for r in csv.DictReader(path.open(encoding="utf-8")):
        if r.get("success") not in ("1", 1):
            continue
        try:
            r["latency_s"] = float(r["latency_s"])
            r["context_tokens"] = int(r.get("context_tokens_actual") or r["context_tokens"])
            r["new_input_tokens"] = int(r["new_input_tokens"])
            r["output_tokens"] = int(r["output_tokens"] or 0)
            r["rental_cost_usd"] = float(r["rental_cost_usd"] or 0)
            r["energy_cost_usd"] = float(r["energy_cost_usd"] or 0)
        except (TypeError, ValueError):
            continue
        rows.append(r)
    return rows


def load_many(inputs: list[Path]) -> list[dict]:
    """Load one or more CSVs (e.g. all e3_gpu_cost_raw_*.csv sweeps)."""
    rows: list[dict] = []
    for p in inputs:
        rows.extend(load(p))
    return rows


def default_inputs(outdir: Path) -> list[Path]:
    """All sweep CSVs in outdir, preferring the per-tag files if present."""
    tagged = sorted(outdir.glob("e3_gpu_cost_raw_*.csv"))
    if tagged:
        return tagged
    single = outdir / "e3_gpu_cost_raw.csv"
    return [single] if single.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="",
                    help="one or more CSVs; empty = all e3_gpu_cost_raw_*.csv "
                         "in --outdir (or the legacy single file)")
    ap.add_argument("--pin", type=float, default=5.0, help="USD per M uncached input")
    ap.add_argument("--pcache", type=float, default=0.5, help="USD per M cached input")
    ap.add_argument("--pout", type=float, default=30.0, help="USD per M output")
    ap.add_argument("--r", type=float, default=0.90, help="utility discount factor")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    if args.input:
        inputs = [Path(s) for s in args.input.split(",")]
    else:
        inputs = default_inputs(Path(args.outdir))
    rows = load_many([p for p in inputs if p.exists()])
    if not rows:
        print("No successful rows."); return 1
    print(f"Loaded {len(rows)} successful requests from {len(inputs)} file(s)\n")

    # Snap the measured token count to its NOMINAL context length so that
    # calibration jitter (a few tokens) does not split one condition into
    # many.  Nominal levels are the classic 4K/16K/32K/64K/128K ladder plus
    # the smaller 2K/8K levels used by the concurrency/output sweeps.  A
    # value is only snapped when it is within 10% of the ladder point --
    # anything else keeps its raw measured count.
    ladder = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]

    def snap(n: int) -> int:
        best = min(ladder, key=lambda x: abs(x - n))
        return best if abs(best - n) <= 0.10 * best else n

    for r in rows:
        r["context_nominal"] = snap(r["context_tokens"])

    # Group by (nominal length, cache mode) -- the true cold arm costs very
    # differently from warm and must not be averaged together.
    by_len = defaultdict(list)
    for r in rows:
        by_len[(r["context_nominal"], r.get("cache_mode", ""))].append(r)

    # ---- aggregate measured variable cost ----
    print("=== Measured variable cost by (length, cache mode) ===")
    print(f"{'len':>8} {'mode':>5} {'n':>4} {'lat(s)':>8} {'rental$':>10} {'energy$':>10} "
          f"{'tokens/s':>9} {'memMB':>7} {'power W':>8} {'cached':>8}")
    summary = []
    for K in sorted(by_len):
        L, cmode = K
        g = by_len[K]
        lat = st.mean(x["latency_s"] for x in g)
        rent = st.mean(x["rental_cost_usd"] for x in g)
        en = st.mean(x["energy_cost_usd"] for x in g)
        tps = [float(x["tokens_per_second"]) for x in g if x.get("tokens_per_second")]
        mem = [float(x["peak_gpu_mem_mb"]) for x in g if x.get("peak_gpu_mem_mb")]
        pw = [float(x["gpu_power_avg_w"]) for x in g if x.get("gpu_power_avg_w")]
        ct = [float(x["prompt_cache_hit_tokens"]) for x in g
              if x.get("prompt_cache_hit_tokens") not in (None, "")]
        summary.append({"len": L, "cache_mode": cmode, "n": len(g), "lat": lat,
                        "rent": rent, "energy": en,
                        "tps": st.mean(tps) if tps else None,
                        "mem": st.mean(mem) if mem else None,
                        "power": st.mean(pw) if pw else None,
                        "cached_tok": st.mean(ct) if ct else None})
        print(f"{L:>8} {cmode:>5} {len(g):>4} {lat:>8.2f} {rent:>10.6f} {en:>10.6f} "
              f"{(st.mean(tps) if tps else float('nan')):>9.1f} "
              f"{(st.mean(mem) if mem else float('nan')):>7.0f} "
              f"{(st.mean(pw) if pw else float('nan')):>8.1f} "
              f"{(st.mean(ct) if ct else float('nan')):>8.0f}")

    # ---- four metrics per tariff ----
    print("\n=== Cost coverage by tariff ===")
    pin, pc, po = args.pin / 1e6, args.pcache / 1e6, args.pout / 1e6
    print(f"{'len':>8} {'mode':>5} {'tariff':>10} {'cost$':>10} {'charge$':>10} "
          f"{'charge-cost$':>13} {'coverage':>9} {'profit/GPU-h$':>14} {'breakeven $/M':>14}")

    for s in summary:
        L, cmode = s["len"], s["cache_mode"]
        cost = s["rent"] + s["energy"]
        g = by_len[(L, cmode)]
        nin = st.mean(x["new_input_tokens"] for x in g)
        ncached = st.mean(max(0, x["context_tokens"] - x["new_input_tokens"]) for x in g)
        nout = st.mean(x["output_tokens"] for x in g)
        lat = s["lat"]
        # tariff charges (per request)
        linear = pin * nin + pin * ncached + po * nout
        cache = pin * nin + pc * ncached + po * nout
        # utility-weighted: each historical token charged at weight r^age.
        # Age is measured in rounds. The measurement does not reveal each
        # token's round of arrival, so we take the CONSERVATIVE LOWER BOUND:
        # treat every historical token as its own round (maximal discount).
        # If cost coverage holds at this lower bound, it holds for every
        # round structure. The geometric sum saturates at 1/(1-r) token
        # equivalents -- the paper's bounded-history property.
        hist_w = (1 - args.r ** (int(ncached) + 1)) / (1 - args.r) if args.r < 1 else ncached
        weighted = pin * nin + pin * hist_w + po * nout
        for name, charge in [("linear", linear), ("cache", cache), ("weighted", weighted)]:
            diff = charge - cost
            cov = charge / cost if cost > 0 else float("inf")
            prof = diff / (lat / 3600) if lat > 0 else float("inf")
            # break-even price per M tokens such that charge = cost
            per_token = (nin + ncached + nout)
            be = cost * 1e6 / per_token if per_token > 0 else float("nan")
            print(f"{L:>8} {cmode:>5} {name:>10} {cost:>10.6f} {charge:>10.6f} "
                  f"{diff:>13.6f} {cov:>9.1f} {prof:>14.4f} {be:>14.4f}")
        print()

    meta = {"n_requests": len(rows), "pin": args.pin, "pcache": args.pcache,
            "pout": args.pout, "r": args.r, "by_length_cache_mode": summary,
            "input_files": [str(p) for p in inputs]}
    import json
    (Path(args.outdir) / "e3_cost_summary.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.outdir}/e3_cost_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
