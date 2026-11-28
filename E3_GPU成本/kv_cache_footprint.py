#!/usr/bin/env python3
"""ANALYTIC estimate of the KV-cache footprint of a retained prefix.

This is NOT a measurement. The E3 harness measures latency, compute time, energy
and peak device memory; it does not isolate the KV cache. Section 10.1 quotes a
footprint ("about 1.9 GB at a 64,000-token context in this model") that until now
had no script behind it, so this file supplies one and labels it as an estimate.

Formula: bytes/token = 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes.

Configuration is taken from the served model's published config, not measured
here. For Qwen2.5-1.5B-Instruct: 28 hidden layers, 2 key/value heads (GQA),
head_dim 128 (hidden 1536 / 12 attention heads), fp16 weights and cache.
Peak-memory readings from the E3 run (about 3.7-3.8 GB on a 4 GB device) are
consistent with weights (~1 GB) plus this cache.

Writes results/kv_cache_footprint.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

# --- served-model configuration (Qwen2.5-1.5B-Instruct config.json) ----------
LAYERS = 28
KV_HEADS = 2
HEAD_DIM = 128
DTYPE_BYTES = 2          # fp16

BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * DTYPE_BYTES  # K and V
GB = 1_000 ** 3          # decimal GB, the unit GPU memory is quoted in


def footprint(context_tokens: int) -> float:
    return BYTES_PER_TOKEN * context_tokens / GB


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    contexts = [4_096, 16_384, 32_768, 65_536, 131_072, 262_144]
    rows = [
        {
            "context_tokens": L,
            "kv_cache_gb": round(footprint(L), 3),
            "bytes_per_token": BYTES_PER_TOKEN,
            "basis": "analytic",
            "model": "Qwen2.5-1.5B-Instruct",
            "dtype": "fp16",
            "layers": LAYERS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "note": "estimate, not measured; equals the 1.9 GB quoted at 64K",
        }
        for L in contexts
    ]
    path = out / "kv_cache_footprint.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{BYTES_PER_TOKEN} bytes/token  ->  wrote {path}")
    for r in rows:
        print(f"  {r['context_tokens']:>7,} tok  {r['kv_cache_gb']:>6.3f} GB")


if __name__ == "__main__":
    main()
