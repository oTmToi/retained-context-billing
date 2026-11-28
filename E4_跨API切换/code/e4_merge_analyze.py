#!/usr/bin/env python3
"""Merge E4 worker CSVs into one clean dataset and run the analysis."""
from __future__ import annotations
import csv
import glob
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e4", HERE / "e4_switch.py")
e4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e4)

RES = HERE.parent / "results"


def main():
    rows = {}
    for fp in sorted(glob.glob(str(RES / "e4_switching_raw*.csv"))):
        name = Path(fp).name
        if "dryrun" in name or name == "e4_switching_raw_MERGED.csv":
            continue
        for r in e4.load_rows(Path(fp)):
            key = (r["history_nominal"], r["rep"], r["role"], r["call_index"])
            rows[key] = r

    all_rows = sorted(rows.values(), key=lambda r: (r["history_nominal"] or 0,
                                                    r["rep"] or 0, r["role"], r["call_index"] or 0))

    # drop any incomplete reps (should be none)
    expected = ({("incumbent_cold", 0), ("destination_cold", 0), ("destination_warm", 1)}
                | {("incumbent_warm", i) for i in range(1, 4)})
    by_rep = {}
    for r in all_rows:
        by_rep.setdefault((r["history_nominal"], r["rep"]), set()).add((r["role"], r["call_index"]))
    complete = {k for k, v in by_rep.items() if v == expected}
    dropped = [r for r in all_rows if (r["history_nominal"], r["rep"]) not in complete]
    all_rows = [r for r in all_rows if (r["history_nominal"], r["rep"]) in complete]
    print(f"merged rows: {len(all_rows)}; reps complete: {len(complete)}; dropped: {len(dropped)}")

    # ---- normalise every row to ONE price basis ---------------------------
    # DeepSeek has a peak/idle schedule (idle = half price); Qwen is flat. Rounds
    # collected at different times of day would otherwise be incomparable, so we
    # recompute all charges from the token counts on a single basis. The raw
    # per-round files keep the as-observed charges.
    basis = os.environ.get("E4_COST_BASIS", "peak")
    for r in all_rows:
        tag = r["provider"]
        p = e4.PRICES[tag][basis]
        inp = r["input_tokens"] or 0
        cached = r["cached_tokens"] or 0
        out = r["output_tokens"] or 0
        cny = ((inp - cached) * p["pin"] + cached * p["pcache"] + out * p["pout"]) / 1e6
        r["cost_cny"] = round(cny, 8)
        r["cost_usd"] = round(cny / e4.CNY_PER_USD, 8)
        r["price_basis"] = basis
    print(f"normalised all charges to price basis = {basis}")

    out = RES / "e4_switching_raw_MERGED.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=e4.FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {out}")

    lengths = sorted({r["history_nominal"] for r in all_rows})
    summary = e4.analyze(all_rows, lengths, [0.70, 0.80, 0.90, 0.95, 0.99], 10)
    summary["cost_cny_total"] = round(sum((r.get("cost_cny") or 0.0) for r in all_rows), 3)
    summary["n_rows"] = len(all_rows)
    (RES / "e4_switching_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
