#!/usr/bin/env python3
"""E3: serving-cost measurement (full plan compliance).

Measures the provider's true variable cost so the coverage condition
C_k^w >= G_k can be tested rather than assumed.

Plan section 五 requirements implemented here
---------------------------------------------
Environment (fixed, recorded in e3_environment output):
    open-source model + framework; GPU model/count; driver; quantisation;
    batch size; output length.

Variables swept (six):
    (1) context length        4K / 16K / 32K / 64K / 128K
    (2) KV/prefix cache       hit (warm prefix) vs miss (fresh prefix)
    (3) new-input length      fixed context, varying genuinely new tokens
    (4) output length         16 / 128 / 512
    (5) concurrency           1 / 2 / 4 in-flight requests
    (6) cross-session prefix  same prefix reused across "sessions" vs new

Recorded per request (plan field list):
    gpu_model, gpu_count, model, framework_version, context_tokens,
    new_input_tokens, output_tokens, time_to_first_token, total_latency,
    tokens_per_second, peak_gpu_memory, gpu_power_avg_w, energy_j,
    cache_hit, success, oom, rental_cost_usd, energy_cost_usd, error.

    2026-09-14 revision notes (minimal fixes after data review):
    - cold arm: nonce is PREPENDED to the prompt. The old version appended
      it at the end, so a pre-warmed prefix still hit the cache and "cold"
      measured nothing.
    - requests use the non-streaming endpoint so the server's full `usage`
      (cached-token details) is captured; output tokens are re-counted with
      /tokenize. ttft_s is left blank in this mode (not fabricated).
    - B3/B6 prompts append a per-rep unique tail so new-token cost is real.
    - power/energy sampled per batch (global version raced between threads).

Warm-up: each condition issues `--warmup` requests before measurement.
Repeats: >=30 per condition (plan minimum).

Runs on the user's Windows machine with llama.cpp's llama-server (vLLM does
not install there); see E3_windows_guide.md. The harness speaks the
OpenAI-compatible API, so any local server works.

Usage (on the GPU box)
----------------------
    llama-server.exe -m qwen2.5-0.5b-instruct-q4_k_m.gguf -c 131072 -ngl 99 --port 8000
    python e3_gpu_cost.py --mode run --outdir results \
        --lengths 4096 16384 32768 65536 131072 --repeats 30
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLAN_TEXT = """
E3 PROTOCOL (plan section 五)
=============================
Goal: show whether discounted charging still covers real variable cost.

Fixed: GPU model & count; model + framework + version; quantisation;
       batch size; output length.
Vary : context length (4K/16K/32K/64K/128K); KV/prefix cache (hit/miss);
       new-input length; output length; concurrency; cross-session prefix.
Each condition: warm-up, then >=30 repeats.
Record: GPU model/count, model/framework/version, context_tokens,
        new_input_tokens, output_tokens, TTFT, total latency, tokens/s,
        peak GPU memory, mean GPU power, energy, cache_hit, success/OOM,
        estimated electricity + rental cost.

Cost bases reported: (1) GPU rental price x occupied time;
                     (2) energy cost + amortised hardware.
Derived per tariff: charge - variable cost, cost coverage ratio,
        contribution profit per GPU hour, break-even price by context length.
"""

FIELDS = [
    "gpu_model", "gpu_count", "model", "framework_version",
    "condition", "context_tokens", "context_tokens_actual",
    "new_input_tokens", "output_tokens_set",
    "cache_mode", "concurrency", "cross_session",
    "repeat", "ttft_s", "latency_s", "output_tokens", "tokens_per_second",
    "peak_gpu_mem_mb", "gpu_power_avg_w", "energy_j",
    "cache_hit", "prompt_cache_hit_tokens", "finish_reason",
    "success", "oom",
    "rental_cost_usd", "energy_cost_usd", "error",
]


# --------------------------------------------------------------------------- #
# GPU sampling
# --------------------------------------------------------------------------- #

def nvidia_smi(query: str) -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None
    return None


class PowerSampler:
    """nvidia-smi power.draw sampler; one instance per BATCH (so concurrent
    requests do not share a global sample list -- the previous global version
    raced between threads and corrupted the power/energy columns)."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: list[float] = []
        self._stop = False
        self._th: threading.Thread | None = None

    def start(self):
        self._stop = False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop:
            v = nvidia_smi("power.draw")
            if v is not None:
                try:
                    self.samples.append(float(v))
                except ValueError:
                    pass
            time.sleep(self.interval)

    def stop(self):
        self._stop = True
        if self._th:
            self._th.join(timeout=self.interval * 4)

    def mean(self) -> float | None:
        return statistics.mean(self.samples) if self.samples else None


def gpu_info() -> dict:
    return {"gpu_model": nvidia_smi("name") or "unknown",
            "gpu_count": len((nvidia_smi("name") or "").splitlines()) or 0}


# --------------------------------------------------------------------------- #
# Request execution
# --------------------------------------------------------------------------- #

def _tokenize_post(url: str, text: str, timeout: float = 10) -> int | None:
    """POST {content: text} to `url`, return len(tokens) or None."""
    import urllib.request
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        toks = data.get("tokens")
        return len(toks) if toks is not None else None
    except Exception:  # noqa: BLE001
        return None


def count_tokens(base_url: str, text: str,
                 timeout: float = 10) -> int | None:
    """Exact token count via the server's /tokenize endpoint.

    llama-server exposes /tokenize at the root; some builds also alias it under
    /v1. Try both so the calibration works regardless of build.
    """
    root = base_url.rsplit("/v1", 1)[0] if base_url.endswith("/v1") else base_url
    for url in (f"{root}/tokenize", f"{root}/v1/tokenize"):
        n = _tokenize_post(url, text, timeout=timeout)
        if n is not None:
            return n
    return None


def calibrate_prompt(base_url: str, target_tokens: int,
                     new_input_tokens: int, marker: str,
                     instruction: str, prefix: str = "",
                     max_tokens: int = 16, tol: float = 0.02,
                     vary_tag: str | None = None,
                     hard_ceiling: int | None = None) -> tuple[int, str, int]:
    """Build a prompt whose EXACT token count is close to `target_tokens`.

    The naive char-based estimate badly overshot (a 64K request was built at
    82K tokens and rejected by the server), so we calibrate against the
    server's own tokenizer.

    `instruction` is the closing task sentence (which drives the OUTPUT length);
    `prefix` is an optional shared cross-session prefix prepended verbatim so a
    later session can reuse it as a cache prefix; `vary_tag` is passed through
    to build_prompt_fixed (unique per-rep tag for B3/B6 sweeps).

    hard_ceiling: prompts ABOVE this many tokens are never preferred -- the
    first 64K run lost every request to a 14-token overshoot at the context
    limit, so near the server limit we must land under, not within a
    symmetric tolerance.

    Returns (filler_reps, prompt, actual_tokens).  actual_tokens is 0 when the
    prompt could not be tokenized (caller falls back); filler_reps lets the
    caller REBUILD the prompt for later repetitions with a different tag.
    """
    est_per_unit = 8  # ~4.1 chars/token
    # the instruction and prefix consume part of the budget too
    overhead = max(1, new_input_tokens) + max(8, len((instruction + prefix)) // 4)
    repeats = max(1, (target_tokens - overhead) // est_per_unit)
    best_reps, best, best_n = repeats, None, None

    def better(n: int, bn: int | None) -> bool:
        if bn is None:
            return True
        n_ok = hard_ceiling is None or n <= hard_ceiling
        b_ok = hard_ceiling is None or bn <= hard_ceiling
        if n_ok != b_ok:
            return n_ok          # any under-ceiling attempt beats an over one
        return abs(n - target_tokens) < abs(bn - target_tokens)

    for _ in range(8):
        prompt = build_prompt_fixed(repeats, new_input_tokens, marker,
                                    instruction, prefix, vary_tag)
        n = count_tokens(base_url, prompt)
        if n is None:            # server without /tokenize -> fall back
            return repeats, prompt, 0
        if better(n, best_n):
            best_reps, best, best_n = repeats, prompt, n
        within = abs(n - target_tokens) <= tol * target_tokens
        if within and (hard_ceiling is None or n <= hard_ceiling):
            break
        repeats = max(1, int(repeats * (target_tokens - overhead) / max(1, n - overhead)))
    return best_reps, best, best_n


def build_prompt_fixed(repeats: int, new_input_tokens: int, marker: str,
                       instruction: str, prefix: str = "",
                       vary_tag: str | None = None) -> str:
    """Assemble a prompt. Order: prefix | marker | filler | NEW | instruction.

    vary_tag: when set (new-input / cross-session sweeps), the NEW block
    STARTS with this unique tag, so no repetition can inherit the previous
    one's new tokens from the prefix cache -- only the shared prefix may be
    reused. Without it, warm/concurrency/cache sweeps stay byte-identical.
    """
    unit = "filler text for context padding "
    body = unit * repeats
    if vary_tag:
        tail = vary_tag + " " + ("genuinely new instruction tokens " *
                                 max(1, new_input_tokens // 8))
    else:
        tail = ("genuinely new instruction tokens " *
                max(1, new_input_tokens // 8))
    parts = []
    if prefix:
        parts.append(prefix)          # shared cross-session prefix, byte-identical
    parts += [marker, body, tail, instruction]
    return "\n".join(parts)


# output-length presets: the closing instruction drives how many tokens the
# model actually generates (the earlier fixed "one word" made output length a
# no-op -- every request emitted exactly one token)
INSTRUCTION_BY_OUTPUT = {
    16: "Answer in one word.",
    128: "Write a short paragraph of about 100 words.",
    512: "Write a detailed multi-paragraph explanation of about 400 words.",
}


def instruction_for(output_tokens: int) -> str:
    for k in sorted(INSTRUCTION_BY_OUTPUT):
        if output_tokens <= k:
            return INSTRUCTION_BY_OUTPUT[k]
    return INSTRUCTION_BY_OUTPUT[512]


def build_prompt(context_tokens: int, new_input_tokens: int,
                 marker: str) -> str:
    """Legacy estimator (kept for --no-calibrate fallback)."""
    body = ("filler text for context padding " * (context_tokens // 4))
    tail = ("genuinely new instruction tokens " * (max(1, new_input_tokens) // 4))
    return f"{marker}\n{body}\n{tail}\nAnswer in one word."


def one_request(client, model: str, prompt: str, max_tokens: int,
                cache_mode: str, sampler: PowerSampler,
                tokenize_base: str) -> dict:
    """Issue one streaming request; capture TTFT, usage and exact output count.

    Streaming is kept because the plan requires time_to_first_token.  The
    server's own usage object is requested via stream_options.include_usage
    (falling back silently if the client is too old), so cached-token counts
    are MEASURED rather than inferred.  Output tokens are re-counted exactly
    with /tokenize (the old word-split estimate could not represent B4).

    cache_mode is kept for the record only; the cold/warm manipulation lives
    in the prompt text.
    """
    mem_before = nvidia_smi("memory.used")
    t0 = time.time()
    ok, oom, err = True, False, ""
    first = None
    text_parts: list[str] = []
    usage = None
    timings = None
    finish = None
    try:
        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0, max_tokens=max_tokens, stream=True,
        )
        try:
            stream = client.chat.completions.create(
                **kwargs, stream_options={"include_usage": True})
        except TypeError:
            # older client without stream_options: keep streaming, usage blank
            stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            u = getattr(chunk, "usage", None)
            if u is not None:
                try:
                    usage = u.model_dump()
                except AttributeError:
                    try:
                        usage = dict(u)
                    except Exception:  # noqa: BLE001
                        usage = None
            t = getattr(chunk, "timings", None)
            if t is not None:
                try:
                    timings = dict(t)
                except Exception:  # noqa: BLE001
                    timings = None
            if chunk.choices:
                ch0 = chunk.choices[0]
                if ch0.finish_reason:
                    finish = ch0.finish_reason
                delta = ch0.delta.content if ch0.delta else None
                if delta:
                    if first is None:
                        first = time.time()
                    text_parts.append(delta)
    except Exception as exc:  # noqa: BLE001
        ok = False
        err = repr(exc)
        if "out of memory" in err.lower() or "oom" in err.lower():
            oom = True
    total = time.time() - t0
    mem_after = nvidia_smi("memory.used")
    text = "".join(text_parts)

    # exact output token count via the server tokenizer (None -> leave blank)
    out_exact = None
    if ok and text:
        out_exact = count_tokens(tokenize_base, text, timeout=120)

    # cached prompt tokens: from usage details when the server provides them;
    # else from llama.cpp's per-chunk `timings.cache_n` (b10809 sends it in
    # streamed responses). Left blank (None) if neither is available -- never
    # fabricated from the requested cache_mode.
    cached_tok = None
    if usage:
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            cached_tok = int(details["cached_tokens"])
        elif usage.get("cache_hit_tokens") is not None:
            cached_tok = int(usage["cache_hit_tokens"])
    if cached_tok is None and timings and timings.get("cache_n") is not None:
        try:
            cached_tok = int(timings["cache_n"])
        except (TypeError, ValueError):
            cached_tok = None

    peak = None
    try:
        peak = max(float(x) for x in (mem_before, mem_after) if x is not None)
    except (TypeError, ValueError):
        pass
    return {
        "ok": ok, "oom": oom, "error": err,
        "ttft": (first - t0) if first else None,
        "latency": total, "output_tokens": out_exact,
        "prompt_cache_hit_tokens": cached_tok, "finish_reason": finish,
        "peak_gpu_mem_mb": peak,
    }


# --------------------------------------------------------------------------- #
# Main sweep
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description="E3 serving-cost measurement")
    ap.add_argument("--mode", choices=["plan", "run"], default="plan")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--framework-version", default="llama.cpp b10809 (CUDA 12.4)")
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[4096, 16384, 32768, 65536, 131072])
    ap.add_argument("--output-lengths", type=int, nargs="+", default=[16])
    ap.add_argument("--new-input-lengths", type=int, nargs="+", default=[32])
    ap.add_argument("--cache-modes", nargs="+", default=["cold", "warm"])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1])
    ap.add_argument("--cross-sessions", nargs="+", default=["no"])
    ap.add_argument("--vary-new-tail", action="store_true",
                    help="append a per-rep unique new tail (use for the "
                         "new-input-length sweep so each rep pays real "
                         "new-token cost)")
    ap.add_argument("--tag", default="",
                    help="output file tag; defaults to the length list. Use a "
                         "different tag per variable sweep to keep files apart.")
    ap.add_argument("--ctx-ceiling", type=int, default=65376,
                    help="max prompt tokens allowed by the server (n_ctx minus "
                         "headroom); prompts are calibrated under this")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--gpu-hourly-usd", type=float, default=0.0,
                    help="cloud rental price for an equivalent GPU")
    ap.add_argument("--kwh-usd", type=float, default=0.0)
    ap.add_argument("--gpu-price-usd", type=float, default=0.0,
                    help="hardware purchase price, for amortisation")
    ap.add_argument("--amortise-years", type=float, default=3.0)
    args = ap.parse_args()

    if args.mode == "plan":
        print(PLAN_TEXT)
        print("GPU detected:", nvidia_smi("name") or "none")
        return 0

    from openai import OpenAI
    client = OpenAI(api_key="EMPTY", base_url=args.base_url)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    gi = gpu_info()

    # amortised hardware cost per hour
    amort_hourly = 0.0
    if args.gpu_price_usd > 0:
        amort_hourly = args.gpu_price_usd / (args.amortise_years * 365 * 24)

    jobs = []
    for L in args.lengths:
        for om in args.output_lengths:
            for nm in args.new_input_lengths:
                for cm in args.cache_modes:
                    for cc in args.concurrencies:
                        for cs in args.cross_sessions:
                            jobs.append((L, om, nm, cm, cc, cs))

    total_jobs = len(jobs) * args.repeats
    print(f"Conditions: {len(jobs)}  x {args.repeats} repeats = {total_jobs} requests")

    def run_condition(job) -> list[dict]:
        L, om, nm, cm, cc, cs = job
        # output-length instruction (drives the number of generated tokens)
        instr = instruction_for(om)
        marker = f"MARKER-{time.time_ns()}"

        # Per-rep unique tag for the NEW block (first line of it, so no
        # repetition can inherit the previous one's new tokens from cache).
        def tag_for(rep: int) -> str:
            return f"NEWTAG-{rep:03d}-{time.time_ns()}-{L}-{om}-{nm}-{cs}"

        # Is the cross-session variable itself being swept? Only then do the
        # two cs arms get their distinct session semantics; otherwise cs is a
        # fixed context label and the prefix stays constant per condition
        # (required for warm cache sweeps to actually hit the cache).
        sweep_cs = len(args.cross_sessions) > 1

        # Calibrate the filler count once against the server's own tokenizer
        # (a naive char estimate overshot 64K to 82K and every request was
        # rejected). Returns the filler reps so each rep can rebuild the
        # prompt with its own tag.
        # The cold arm prepends a nonce (~50 tokens), and 64K targets sit just
        # under the 65536 server limit, so leave ~160 tokens of headroom --
        # the first run lost all 64K requests to a 14-token overshoot.
        L_cal = L - (96 if cm == "cold" else 0)
        reps_f0, _, actual_tokens = calibrate_prompt(
            args.base_url, min(L_cal, args.ctx_ceiling), nm, marker, instr,
            prefix="",
            max_tokens=om,
            vary_tag=(tag_for(0) if (args.vary_new_tail or cs == "yes") else None),
            hard_ceiling=args.ctx_ceiling)
        if actual_tokens and actual_tokens > args.ctx_ceiling:
            print(f"    WARNING: calibrated {actual_tokens} tokens exceeds the "
                  f"ceiling {args.ctx_ceiling}; requests may be rejected", flush=True)
        print(f"    calibrated L={L} O={om} N={nm} S={cs}: actual≈{actual_tokens} tokens", flush=True)

        def build_rep_prompt(rep: int) -> str:
            """Prompt text for one repetition.

            Fixes (2026-09-14 review):
            - cold nonce is PREPENDED, not appended. The old version appended
              it at the end of a pre-warmed prompt, so the first 65K tokens
              were still prefix-cache hits and "cold" measured nothing.
            - cross-session prefixes: only when cs is swept (both `no` and
              `yes` given) do the arms differ -- cs=yes reuses ONE shared
              session prefix ("same document, new question"), cs=no gets a
              fresh per-rep prefix ("new document every request"). In a
              single-valued run the prefix is constant per condition, which
              is what warm cache sweeps need. The old version built one
              prefix per condition in BOTH arms, so the two arms measured
              the same thing (caught in mock testing).
            - B3 (--vary-new-tail): the NEW block starts with a per-rep tag
              so rep 1+ actually pays for new tokens.
            """
            if sweep_cs and cs == "no":
                pf = f"UNIQUE-PREFIX-{rep:03d}-{time.time_ns()}-{L}-{om}-{nm}"
            elif cs == "yes":
                pf = f"SHARED-PREFIX-SESSION-{L}-{om}-{nm}"
            else:
                pf = f"FIXED-PREFIX-{marker}-{L}-{om}-{nm}"
            vary = tag_for(rep) if (args.vary_new_tail or cs == "yes") else None
            p = build_prompt_fixed(reps_f0, nm, marker, instr, pf, vary)
            if cm == "cold":
                p = f"nonce-{rep:03d}-{time.time_ns()}-{L}-{om}-{nm}-{cs}\n" + p
            return p

        # warm-up: run the rep -1 prompt repeatedly so the shared parts
        # (prefix, marker, body) are in the cache before rep 0 is measured.
        # With concurrency cc the server has cc slots (--parallel), so warm
        # each of them: warmup x cc requests.
        for _ in range(args.warmup * max(1, cc)):
            warm_p = build_rep_prompt(-1)
            one_request(client, args.model, warm_p, om, cm, PowerSampler(), args.base_url)

        out = []
        cond_name = f"L{L}_O{om}_N{nm}_{cm}_C{cc}_S{cs}"
        # concurrency: issue cc requests in flight, one sampler per batch
        def worker(rep, sampler):
            if (cond_name, str(rep)) in done_keys:
                return None  # already measured in a previous run of this tag
            p = build_rep_prompt(rep)
            res = one_request(client, args.model, p, om, cm, sampler, args.base_url)
            out_n = res["output_tokens"]
            recall = (out_n / res["latency"]) if res["ok"] and out_n and res["latency"] > 0 else None
            rental = args.gpu_hourly_usd * res["latency"] / 3600
            amort = amort_hourly * res["latency"] / 3600
            return {
                **gi, "model": args.model, "framework_version": args.framework_version,
                "condition": f"L{L}_O{om}_N{nm}_{cm}_C{cc}_S{cs}",
                "context_tokens": L, "context_tokens_actual": actual_tokens,
                "new_input_tokens": nm, "output_tokens_set": om,
                "cache_mode": cm, "concurrency": cc, "cross_session": cs,
                "repeat": rep,
                "ttft_s": round(res["ttft"], 4) if res.get("ttft") else None,
                "latency_s": round(res["latency"], 4),
                "output_tokens": res["output_tokens"],
                "tokens_per_second": round(recall, 3) if recall else None,
                "peak_gpu_mem_mb": res["peak_gpu_mem_mb"],
                "gpu_power_avg_w": None,   # filled per batch below
                "energy_j": None,          # filled per batch below
                "cache_hit": (1 if res["prompt_cache_hit_tokens"] else 0)
                            if res["prompt_cache_hit_tokens"] is not None else None,
                "prompt_cache_hit_tokens": res["prompt_cache_hit_tokens"],
                "finish_reason": res["finish_reason"] or "",
                "success": int(res["ok"]), "oom": int(res["oom"]),
                "rental_cost_usd": round(rental + amort, 8),
                "energy_cost_usd": None,   # filled per batch below
                "error": res["error"],
            }
        # batches of size cc, one shared power sampler per batch
        for i in range(0, args.repeats, max(1, cc)):
            batch = list(range(i, min(i + max(1, cc), args.repeats)))
            sampler = PowerSampler()
            sampler.start()
            t_batch0 = time.time()
            with ThreadPoolExecutor(max_workers=max(1, cc)) as ex:
                recs = list(ex.map(lambda r: worker(r, sampler), batch))
            t_batch = time.time() - t_batch0
            sampler.stop()
            power = sampler.mean()
            energy_j = (power * t_batch) if power is not None else None
            for rec in recs:
                if rec is None:
                    continue  # skipped by resume logic
                rec["gpu_power_avg_w"] = round(power, 2) if power is not None else None
                rec["energy_j"] = round(energy_j, 4) if energy_j is not None else None
                if energy_j is not None:
                    rec["energy_cost_usd"] = round(energy_j / 3.6e6 * args.kwh_usd, 10)
                out.append(rec)
        return out

    # Output file per sweep: the five variable sweeps run as separate commands
    # and must NOT overwrite each other. Rows are flushed after EVERY condition
    # so an interrupted 64K-cold sweep keeps everything measured so far
    # (a previous E2 run lost hours of data by writing only at the end).
    tag = args.tag or ("L" + "_".join(str(x) for x in args.lengths))

    def open_writer():
        p = outdir / f"e3_gpu_cost_raw_{tag}.csv"
        exists = p.exists()
        fh = p.open("a", newline="", encoding="utf-8")
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        return fh, w, p

    fh, w, out = open_writer()
    # skip (condition, repeat) pairs already MEASURED SUCCESSFULLY so a re-run
    # after an interruption continues instead of appending duplicates; failed
    # rows stay in the file as the failure record and are re-attempted.
    done_keys: set[tuple[str, str]] = set()
    if out.stat().st_size > 0:
        with out.open(encoding="utf-8") as fh_in:
            for row in csv.DictReader(fh_in):
                if row.get("success") == "1":
                    done_keys.add((row.get("condition", ""), row.get("repeat", "")))
    print(f"output: {out}  ({len(done_keys)} prior successful rows will be skipped)")

    done = 0
    total_written = 0
    try:
        for job in jobs:
            recs = [r for r in run_condition(job)
                    if (r["condition"], str(r["repeat"])) not in done_keys]
            for rec in recs:
                full = {k: None for k in FIELDS}
                full.update(rec)
                w.writerow(full)
            fh.flush()
            total_written += len(recs)
            done += args.repeats
            print(f"  [{done}/{total_jobs}] condition {job}", flush=True)
    finally:
        fh.close()
    print(f"\nWrote {total_written} rows to {out}")

    meta = {"gpu": gi, "model": args.model, "framework": args.framework_version,
            "gpu_hourly_usd": args.gpu_hourly_usd, "kwh_usd": args.kwh_usd,
            "amortised_hourly_usd": round(amort_hourly, 6),
            "lengths": args.lengths, "repeats": args.repeats,
            "tag": tag, "output_file": out.name,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    meta_path = outdir / f"e3_run_meta_{tag}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
