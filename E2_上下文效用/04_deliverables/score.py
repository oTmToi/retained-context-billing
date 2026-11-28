#!/usr/bin/env python3
"""E2 scoring script (standalone).

Recomputes quality scores for any E2 result CSV. The scoring logic is identical
to `code/runner.py` (extracted verbatim), so this can be used to audit or
re-score any output without re-running the API calls.

Scoring
-------
exact_match(pred, ref) = 1 if the normalised reference occurs in the normalised
    prediction, else 0. Normalisation strips everything but [a-z0-9].
token_f1(pred, ref)    = token-level F1 between prediction and reference.
quality_score          = exact_match if 1, else token_f1.

Usage
-----
    # re-score in place into a new column, print a summary
    python3 score.py --input results/main_results_9000_units.csv --out scored.csv

    # just audit: check stored scores match recomputed scores
    python3 score.py --input results/main_results_9000_units.csv --audit
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics as st
from pathlib import Path


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if ref and normalize(ref) in normalize(pred) else 0.0


def token_f1(pred: str, ref: str) -> float:
    p = re.findall(r"[a-z0-9]+", pred.lower())
    r = re.findall(r"[a-z0-9]+", ref.lower())
    if not p or not r:
        return 0.0
    common, rr = 0, list(r)
    for t in p:
        if t in rr:
            common += 1
            rr.remove(t)
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


def quality(pred: str, ref: str) -> float:
    return 1.0 if exact_match(pred, ref) else token_f1(pred, ref)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="", help="write scored CSV here")
    ap.add_argument("--audit", action="store_true",
                    help="compare stored quality_score against recomputed")
    args = ap.parse_args()

    rows = list(csv.DictReader(Path(args.input).open(encoding="utf-8")))
    print(f"Loaded {len(rows)} rows from {args.input}")

    # reference column name varies: 'expected' (strict) or 'reference'
    def ref_of(r):
        return r.get("expected") or r.get("reference") or ""

    n_scored = 0
    mismatches = 0
    out_rows = []
    for r in rows:
        ans = r.get("answer", "")
        ref = ref_of(r)
        if not ans or not ref:
            r["recomputed_quality"] = ""
            r["recomputed_match"] = ""
            out_rows.append(r)
            continue
        q = quality(ans, ref)
        r["recomputed_quality"] = round(q, 6)
        r["recomputed_match"] = exact_match(ans, ref)
        n_scored += 1
        if r.get("quality_score") not in ("", None):
            try:
                if abs(float(r["quality_score"]) - q) > 1e-6:
                    mismatches += 1
            except ValueError:
                pass
        out_rows.append(r)

    print(f"Scored {n_scored} rows")
    if args.audit:
        print(f"Stored-vs-recomputed mismatches: {mismatches}")
    qs = [float(r["recomputed_quality"]) for r in out_rows
          if r["recomputed_quality"] != ""]
    if qs:
        print(f"Mean recomputed quality: {st.mean(qs):.4f}")

    if args.out:
        fields = list(out_rows[0].keys())
        with Path(args.out).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(out_rows)
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
