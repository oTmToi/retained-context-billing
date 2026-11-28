#!/usr/bin/env python3
"""E3: hardware and software environment file (plan deliverable).

Collects the exact environment in which the serving-cost measurements were
taken, so the numbers are reproducible and auditable. Writes
`e3_environment.json` and a human-readable `e3_environment.txt`.

Run it once on the measurement machine, before the sweep.

Usage
-----
    python e3_environment.py --outdir results
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def collect() -> dict:
    env = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu": platform.processor() or _run(["wmic", "cpu", "get", "name"]),
        "gpu": {},
        "framework": {},
    }
    # GPU via nvidia-smi
    for key, q in [("name", "name"), ("driver_version", "driver_version"),
                   ("cuda_version", "cuda_version"), ("memory_total_mb", "memory.total"),
                   ("power_limit_w", "power.limit")]:
        v = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
        if v:
            env["gpu"][key] = v
    # optional: llama.cpp version if the server binary is on PATH
    env["framework"]["llama_cpp"] = _run(["llama-server", "--version"]) or "(version not captured; fill in manually)"
    # note about the model file: user should fill these
    env["model"] = {
        "name": "(fill in, e.g. qwen2.5-0.5b-instruct)",
        "quantisation": "(fill in, e.g. Q4_K_M)",
        "context_configured": "(fill in, e.g. -c 131072)",
        "gpu_layers": "(fill in, e.g. -ngl 99)",
        "flash_attn": "(fill in, e.g. --flash-attn)",
    }
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    env = collect()
    (outdir / "e3_environment.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["E3 measurement environment", "=" * 40]
    for k, v in env.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            for kk, vv in v.items():
                lines.append(f"  {kk}: {vv}")
        else:
            lines.append(f"{k}: {v}")
    text = "\n".join(lines)
    (outdir / "e3_environment.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nWrote {outdir}/e3_environment.json and .txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
