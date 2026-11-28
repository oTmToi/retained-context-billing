#!/usr/bin/env python3
"""E4: Cross-API cold-cache switching experiment (实验执行清单 §六).

Two independent OpenAI-compatible providers (A = incumbent, B = destination).
For each target history length and each repeat we:

  1. build a prefix whose FIRST token-run is a per-round nonce, so the prefix is
     genuinely unseen by both providers at the start of the round
     (this is what makes B a true cold cache and A genuinely re-warmed every
      round; without it, later rounds would silently measure a warm cache);
  2. send it to A several times and record the first (cold) call and the
     subsequent (warm) calls, plus how many calls A needs before its cache fills;
  3. send it to B once (destination_cold) and once more (destination_warm);
  4. record TTFT, latency, timestamps, prefix hash, and raw usage JSON;
  5. afterwards compute the switching premium and the portable-weighting
     counterfactual offline.

Credential handling: read from environment variables only. Nothing is written
to any tracked file.

    export E4_A_URL=https://api.deepseek.com            E4_A_KEY=sk-...  E4_A_MODEL=deepseek-flash
    export E4_B_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
    export E4_B_KEY=sk-...  E4_B_MODEL=qwen3.8-flash

Usage:
    python3 e4_switch.py --smoke                 # 1 length, 1 repeat (pipeline check)
    python3 e4_switch.py --lengths 10000 50000 100000 200000 --repeats 20 --yes
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

CST = timezone(timedelta(hours=8))

# ---- deterministic content -------------------------------------------------
SENT = (
    "The system specification states that the service must remain available during "
    "regional maintenance windows and that all state transitions be logged for auditing purposes. "
)
QUESTION = "\n\nQuestion: In one short phrase, what must all state transitions do?"
ANSWER_KEY = "log"  # accepted answers contain this substring (case-insensitive)

# ---- price schedules (CNY per million tokens) ------------------------------
CNY_PER_USD = 7.1
PRICES = {
    "A": {  # DeepSeek flash: idle / peak (peak = weekday 09-12 & 14-18 Beijing)
        "idle": {"pin": 1.0, "pcache": 0.02, "pout": 4.0},
        "peak": {"pin": 2.0, "pcache": 0.04, "pout": 8.0},
    },
    "B": {  # Alibaba qwen3.8-flash (flat)
        "idle": {"pin": 0.8, "pcache": 0.10, "pout": 2.7},
        "peak": {"pin": 0.8, "pcache": 0.10, "pout": 2.7},
    },
}
PRICE_LABEL = {
    "A": "DeepSeek deepseek-flash",
    "B": "Alibaba qwen3.8-flash",
}

# provider-specific request quirks (disable thinking so short answers are not
# eaten by reasoning tokens -- verified in preflight 2026-09-16)
EXTRA_BODY = {
    "A": {"thinking": {"type": "disabled"}},
    "B": {"enable_thinking": False},
}

FIELDS = [
    "experiment_id", "timestamp", "history_nominal", "history_actual",
    "provider", "model_snapshot", "role", "block_order", "call_index",
    "rep", "input_tokens", "cached_tokens", "uncached_tokens", "output_tokens",
    "reasoning_tokens", "ttft_ms", "latency_ms", "price_basis",
    "cost_cny", "cost_usd", "answer", "answer_correct", "prefix_sha256", "error",
]


def is_peak(dt: datetime) -> bool:
    if dt.weekday() >= 5:
        return False
    h = dt.hour + dt.minute / 60.0
    return (9 <= h < 12) or (14 <= h < 18)


def price_for(tag: str, dt: datetime) -> tuple[dict, str]:
    basis = "peak" if is_peak(dt) else "idle"
    return PRICES[tag][basis], basis


def compute_cost(tag: str, dt: datetime, inp, cached, out):
    p, basis = price_for(tag, dt)
    cached = cached or 0
    uncached = (inp or 0) - cached
    cny = (uncached * p["pin"] + cached * p["pcache"] + (out or 0) * p["pout"]) / 1e6
    return cny, cny / CNY_PER_USD, basis


# ---- streaming call --------------------------------------------------------
def call_stream(client, model: str, tag: str, text: str, max_tokens: int = 32) -> dict:
    t0 = time.time()
    ttft = None
    parts: list[str] = []
    usage = None
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": text}],
            temperature=0.0,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=EXTRA_BODY[tag],
        )
        for ch in stream:
            if getattr(ch, "usage", None):
                usage = ch.usage
            if ch.choices:
                delta = ch.choices[0].delta
                if delta and delta.content:
                    if ttft is None:
                        ttft = (time.time() - t0) * 1000.0
                    parts.append(delta.content)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)[:300],
                "latency_ms": (time.time() - t0) * 1000.0}
    latency = (time.time() - t0) * 1000.0
    ptd = getattr(usage, "prompt_tokens_details", None) if usage else None
    ctd = getattr(usage, "completion_tokens_details", None) if usage else None
    return {
        "ok": True,
        "answer": "".join(parts).strip(),
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "cached_tokens": (getattr(ptd, "cached_tokens", None) if ptd else None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": (getattr(ctd, "reasoning_tokens", None) if ctd else None),
        "ttft_ms": ttft,
        "latency_ms": latency,
        "raw_usage": (usage.model_dump() if usage and hasattr(usage, "model_dump") else None),
    }


def build_prefix(length: int, tok_per_sent: float, rid) -> str:
    """Build a round-unique long history of ~`length` tokens.

    A per-round unique marker is interleaved after every sentence so that no
    cache block of this history can match a previous round's history. A nonce
    placed only at the very start proved unreliable (DeepSeek/Qwen still matched
    deeper 1024-token blocks), so uniqueness is distributed through the body.
    """
    reps = max(1, int(round(length / tok_per_sent)))
    return "".join(SENT + f" (doc {rid} line {i}) " for i in range(reps))


def make_row(exp_id, hist_nom, hist_act, prov, role, order, idx, rep, res, sha) -> dict:
    dt = datetime.now(CST)
    if res.get("ok"):
        cny, usd, basis = compute_cost(prov, dt, res.get("input_tokens"),
                                       res.get("cached_tokens"), res.get("output_tokens"))
        ans = res.get("answer", "")
        correct = ANSWER_KEY in ans.lower()
    else:
        cny = usd = None
        basis = "peak" if is_peak(dt) else "idle"
        ans = ""
        correct = None
    cached = res.get("cached_tokens")
    inp = res.get("input_tokens")
    return {
        "experiment_id": exp_id,
        "timestamp": dt.isoformat(timespec="seconds"),
        "history_nominal": hist_nom,
        "history_actual": hist_act,
        "provider": prov,
        "model_snapshot": PROVIDERS[prov][1],
        "role": role,
        "block_order": order,
        "call_index": idx,
        "rep": rep,
        "input_tokens": inp,
        "cached_tokens": cached,
        "uncached_tokens": (None if inp is None else inp - (cached or 0)),
        "output_tokens": res.get("output_tokens"),
        "reasoning_tokens": res.get("reasoning_tokens"),
        "ttft_ms": None if res.get("ttft_ms") is None else round(res["ttft_ms"], 1),
        "latency_ms": None if res.get("latency_ms") is None else round(res["latency_ms"], 1),
        "price_basis": basis,
        "cost_cny": None if cny is None else round(cny, 8),
        "cost_usd": None if usd is None else round(usd, 8),
        "answer": ans.replace("\n", " "),
        "answer_correct": correct,
        "prefix_sha256": sha,
        "error": res.get("error", ""),
    }


PROVIDERS: dict = {}
RUN_ID = "run"  # set in main(); salts every rid so repeated runs never collide


def setup_providers(dry: bool):
    global PROVIDERS
    for tag in ("A", "B"):
        url = os.environ.get(f"E4_{tag}_URL", "")
        key = os.environ.get(f"E4_{tag}_KEY", "")
        model = os.environ.get(f"E4_{tag}_MODEL", "")
        if not (url and key and model):
            if dry:
                url, key, model = "dry", "dry", f"dry-model-{tag}"
            else:
                raise SystemExit(f"ERROR: set E4_{tag}_URL/KEY/MODEL (or use --dry-run).")
        PROVIDERS[tag] = (url, model, key)


def make_clients(dry: bool):
    if dry:
        return None, None
    from openai import OpenAI
    return (OpenAI(api_key=PROVIDERS["A"][2], base_url=PROVIDERS["A"][0],
                   timeout=120.0, max_retries=1),
            OpenAI(api_key=PROVIDERS["B"][2], base_url=PROVIDERS["B"][0],
                   timeout=120.0, max_retries=1))


def calibrate(client, tag, target, tok_per_sent=24.0, tol=0.02):
    """Adjust tok_per_sent until a fresh prefix lands within `tol` of `target`."""
    if client is None:  # dry-run
        return tok_per_sent
    for _ in range(5):
        # use a rid of the same character length as the run's rid so the token
        # count of the interleaved markers matches what the run will produce
        rid = f"L{target}r0-{RUN_ID}-00000000"  # same char length as the run's rid
        txt = build_prefix(target, tok_per_sent, rid) + QUESTION
        res = call_stream(client, PROVIDERS[tag][1], tag, txt, max_tokens=4)
        if not res.get("ok"):
            raise SystemExit(f"calibration call failed for {tag}: {res.get('error')}")
        got = res["input_tokens"]
        if abs(got - target) / target < tol:
            return tok_per_sent
        # got > target  =>  need *larger* tok_per_sentence (fewer sentences)
        tok_per_sent *= got / target
    return tok_per_sent


_INT_FIELDS = ["history_nominal", "rep", "call_index", "input_tokens",
               "cached_tokens", "uncached_tokens", "output_tokens", "reasoning_tokens"]
_FLT_FIELDS = ["history_actual", "ttft_ms", "latency_ms", "cost_cny", "cost_usd"]


def load_rows(path: Path) -> list[dict]:
    """Read a previously written CSV back with correct numeric types (for resume)."""
    out: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for k in _INT_FIELDS:
                r[k] = int(r[k]) if r.get(k) not in ("", "None", None) else None
            for k in _FLT_FIELDS:
                r[k] = float(r[k]) if r.get(k) not in ("", "None", None) else None
            v = r.get("answer_correct")
            r["answer_correct"] = (v == "True") if v in ("True", "False") else None
            out.append(r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="E4 cross-API switching (checklist §六)")
    ap.add_argument("--lengths", type=int, nargs="+", default=[10000, 50000, 100000, 200000])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--rep-start", type=int, default=0, help="first rep index (inclusive)")
    ap.add_argument("--rep-end", type=int, default=None, help="last rep index (exclusive)")
    ap.add_argument("--tag", default="", help="suffix for output files (for parallel workers)")
    ap.add_argument("--tok-per-sentence", type=float, default=None,
                    help="skip calibration and use this tokens-per-sentence value")
    ap.add_argument("--warm-calls", type=int, default=3,
                    help="warm calls to A after its first (cold) call")
    ap.add_argument("--r-values", type=float, nargs="+", default=[0.70, 0.80, 0.90, 0.95, 0.99])
    ap.add_argument("--blocks", type=int, default=10, help="historical blocks for the portable counterfactual")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--budget-cny", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=20260916)
    ap.add_argument("--max-seconds", type=float, default=480.0,
                    help="stop cleanly after this many seconds; re-run to resume")
    ap.add_argument("--smoke", action="store_true", help="1 length x 1 repeat, ~2K tokens")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirm the paid run")
    args = ap.parse_args()

    if args.smoke:
        args.lengths = [2000]
        args.repeats = 1

    setup_providers(args.dry_run)
    global RUN_ID
    RUN_ID = datetime.now(CST).strftime("%y%m%d%H%M%S")
    clientA, clientB = make_clients(args.dry_run)
    rng = random.Random(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_csv = outdir / (f"e4_switching_raw{'_' + args.tag if args.tag else ''}{'_dryrun' if args.dry_run else ''}.csv")
    raw_usage_fh = (outdir / (f"e4_raw_usage{'_' + args.tag if args.tag else ''}{'_dryrun' if args.dry_run else ''}.jsonl")).open("a", encoding="utf-8")

    # ---- resume: keep only *complete* reps from earlier segments -----------
    prev_rows = load_rows(out_csv) if out_csv.exists() else []
    expected = ({("incumbent_cold", 0), ("destination_cold", 0), ("destination_warm", 1)}
                | {("incumbent_warm", i) for i in range(1, args.warm_calls + 1)})
    by_rep: dict = {}
    for r in prev_rows:
        by_rep.setdefault((r["history_nominal"], r["rep"]), set()).add((r["role"], r["call_index"]))
    done_reps = {k for k, v in by_rep.items() if v == expected}
    if len(done_reps) != len(by_rep):
        dropped = len(by_rep) - len(done_reps)
        prev_rows = [r for r in prev_rows if (r["history_nominal"], r["rep"]) in done_reps]
        print(f"[resume] dropped {dropped} incomplete rep(s) for a clean re-run", flush=True)
    if out_csv.exists():
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(prev_rows)
        csv_fh = out_csv.open("a", newline="", encoding="utf-8")
    else:
        csv_fh = out_csv.open("w", newline="", encoding="utf-8")
        csv.DictWriter(csv_fh, fieldnames=FIELDS).writeheader()
    writer = csv.DictWriter(csv_fh, fieldnames=FIELDS)
    csv_fh.flush()
    rows: list[dict] = []
    spent_cny = sum((r.get("cost_cny") or 0.0) for r in prev_rows)

    def emit(row: dict) -> None:
        nonlocal spent_cny
        rows.append(row)
        writer.writerow(row)
        csv_fh.flush()
        spent_cny += row["cost_cny"] or 0.0

    # ---- projected cost guard ---------------------------------------------
    if not args.dry_run and not args.yes:
        per_rep_calls = (1 + args.warm_calls) + 2
        tot_tokens = sum(args.lengths) * args.repeats * per_rep_calls
        approx = tot_tokens / 1e6 * 1.4  # CNY/M blended upper-ish bound at peak
        print(f"Projected: {len(args.lengths)} lengths x {args.repeats} reps x "
              f"{per_rep_calls} calls = {len(args.lengths)*args.repeats*per_rep_calls} calls, "
              f"~{tot_tokens/1e6:.1f}M tokens, rough cost ~CNY {approx:.1f}. "
              f"Re-run with --yes to proceed.")
        return 3

    # ---- calibrate sentences-per-token once per length --------------------
    tok_per_sent = 24.0
    calib = {}
    for L in args.lengths:
        if args.tok_per_sentence:
            tok_per_sent = args.tok_per_sentence
        elif not args.dry_run:
            tok_per_sent = calibrate(clientA, "A", L, tok_per_sent)
        calib[L] = tok_per_sent
        print(f"[calib] length={L}: tok_per_sentence={tok_per_sent:.2f}", flush=True)

    t_start = time.time()
    rep_end = args.rep_end if args.rep_end is not None else args.repeats

    for L in args.lengths:
        for rep in range(args.rep_start, rep_end):
            if (L, rep) in done_reps:
                continue
            if time.time() - t_start > args.max_seconds:
                print(f"  [stop] reached --max-seconds={args.max_seconds:.0f}; "
                      f"re-run to resume remaining reps", flush=True)
                break
            rid = f"L{L}r{rep}-{RUN_ID}-{rng.randrange(16**8):08x}"
            prefix = build_prefix(L, calib[L], rid)
            sha = hashlib.sha256(prefix.encode()).hexdigest()[:16]
            text = prefix + QUESTION

            # randomize block order per round (checklist: 调用顺序随机化)
            order = "AB" if rng.random() < 0.5 else "BA"
            hist_actual = None

            def do_A():
                nonlocal spent_cny, hist_actual
                for idx in range(args.warm_calls + 1):
                    role = "incumbent_cold" if idx == 0 else "incumbent_warm"
                    if args.dry_run:
                        res = {"ok": True, "answer": "logged",
                               "input_tokens": L, "cached_tokens": 0 if idx == 0 else int(L*0.99),
                               "output_tokens": 5, "reasoning_tokens": 0,
                               "ttft_ms": 900.0, "latency_ms": 1200.0, "raw_usage": None}
                    else:
                        res = call_stream(clientA, PROVIDERS["A"][1], "A", text)
                    if res.get("ok") and idx == 0:
                        hist_actual = res["input_tokens"]
                    row = make_row("E4", L, hist_actual, "A", role, order, idx, rep, res, sha)
                    emit(row)
                    _dump_usage(raw_usage_fh, "A", L, rep, role, res)

            def do_B():
                nonlocal spent_cny, hist_actual
                for idx, role in ((0, "destination_cold"), (1, "destination_warm")):
                    if args.dry_run:
                        res = {"ok": True, "answer": "logged",
                               "input_tokens": L, "cached_tokens": 0 if idx == 0 else int(L*0.99),
                               "output_tokens": 5, "reasoning_tokens": 0,
                               "ttft_ms": 1400.0, "latency_ms": 1800.0, "raw_usage": None}
                    else:
                        res = call_stream(clientB, PROVIDERS["B"][1], "B", text)
                    if res.get("ok") and idx == 0 and hist_actual is None:
                        hist_actual = res["input_tokens"]
                    row = make_row("E4", L, hist_actual, "B", role, order, idx, rep, res, sha)
                    emit(row)
                    _dump_usage(raw_usage_fh, "B", L, rep, role, res)

            if order == "AB":
                do_A(); do_B()
            else:
                do_B(); do_A()

            print(f"  L={L} rep={rep+1}/{args.repeats} order={order} "
                  f"spent=CNY{spent_cny:.2f}", flush=True)
            if spent_cny > args.budget_cny:
                print(f"!! budget {args.budget_cny} CNY exceeded -> stopping early")
                break
        if spent_cny > args.budget_cny:
            break

    csv_fh.close()
    raw_usage_fh.close()
    all_rows = prev_rows + rows
    lengths_all = sorted({r["history_nominal"] for r in all_rows
                          if r["history_nominal"] is not None})
    print(f"\nWrote {len(rows)} new rows ({len(all_rows)} total) to {out_csv}; "
          f"elapsed {time.time()-t_start:.0f}s; spent CNY {spent_cny:.2f}")

    summary = analyze(all_rows, lengths_all, args.r_values, args.blocks)
    summary["cost_cny_total"] = round(spent_cny, 3)
    summary["n_rows"] = len(all_rows)
    summary["price_basis"] = "peak" if is_peak(datetime.now(CST)) else "idle"
    (outdir / "e4_switching_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:4000])
    return 0


def _dump_usage(fh, tag, L, rep, role, res):
    fh.write(json.dumps({
        "provider": tag, "history_nominal": L, "rep": rep, "role": role,
        "ok": res.get("ok"), "raw_usage": res.get("raw_usage"),
        "error": res.get("error", ""),
    }, ensure_ascii=False) + "\n")
    fh.flush()


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def portable_charge(hist, r, prices, n_blocks, block_tokens):
    """Illustrative portable charge in USD: destination uncached price applied to
    the geometric-weighted history (CNY schedule / CNY_PER_USD)."""
    weighted = sum((r ** (n_blocks - 1 - j)) * block_tokens for j in range(n_blocks))
    return prices["pin"] / 1e6 * weighted / CNY_PER_USD


def analyze(rows, lengths, r_values, n_blocks) -> dict:
    out = {"note": ("Costs use each provider's official schedule (DeepSeek flash idle/peak, "
                    "qwen3.8-flash flat) at the request timestamp. Portable weighting is a "
                    "counterfactual; no provider currently supports it."),
           "by_length": [], "cold_check": []}
    for L in lengths:
        def vals(role, key):
            return [r[key] for r in rows if r["history_nominal"] == L and r["role"] == role]
        # verify the cold roles really were cold (the whole point of the nonce)
        cold_cached = vals("destination_cold", "cached_tokens") + vals("incumbent_cold", "cached_tokens")
        warm_cached = vals("destination_warm", "cached_tokens") + vals("incumbent_warm", "cached_tokens")
        out["cold_check"].append({
            "history_nominal": L,
            "cold_rows": len(cold_cached),
            "cold_cached_tokens_max": max([c for c in cold_cached if c is not None], default=None),
            "cold_cached_frac_le_64": (sum(1 for c in cold_cached if c is not None and c <= 64) / len(cold_cached)) if cold_cached else None,
            "warm_cached_frac_gt_64": (sum(1 for c in warm_cached if c is not None and c > 64) / len(warm_cached)) if warm_cached else None,
        })
        entry = {
            "history_nominal": L,
            "history_actual": _mean(vals("incumbent_cold", "input_tokens")),
            "A_cold_cost": _mean(vals("incumbent_cold", "cost_usd")),
            "A_warm_cost": _mean(vals("incumbent_warm", "cost_usd")),
            "B_cold_cost": _mean(vals("destination_cold", "cost_usd")),
            "B_warm_cost": _mean(vals("destination_warm", "cost_usd")),
            "A_cold_ttft_ms": _mean(vals("incumbent_cold", "ttft_ms")),
            "A_warm_ttft_ms": _mean(vals("incumbent_warm", "ttft_ms")),
            "B_cold_ttft_ms": _mean(vals("destination_cold", "ttft_ms")),
            "B_warm_ttft_ms": _mean(vals("destination_warm", "ttft_ms")),
            "A_cold_cached_tokens": _mean(vals("incumbent_cold", "cached_tokens")),
            "A_warm_cached_tokens": _mean(vals("incumbent_warm", "cached_tokens")),
            "B_cold_cached_tokens": _mean(vals("destination_cold", "cached_tokens")),
            "B_warm_cached_tokens": _mean(vals("destination_warm", "cached_tokens")),
            "answer_correct_rate": _mean([1.0 if r["answer_correct"] else 0.0
                                          for r in rows if r["history_nominal"] == L
                                          and r["answer_correct"] is not None]),
        }
        aw, bc = entry["A_warm_cost"], entry["B_cold_cost"]
        if aw and bc:
            entry["switching_premium_pct"] = round((bc - aw) / aw * 100, 1)
        # cache-fill: mean call index of the first cached>0 within each rep
        fills = []
        by_rep = {}
        for r in rows:
            if r["history_nominal"] == L and r["provider"] == "A":
                by_rep.setdefault(r["rep"], []).append(r)
        for rep, rs in by_rep.items():
            for r in sorted(rs, key=lambda x: x["call_index"]):
                if (r["cached_tokens"] or 0) > 0:
                    fills.append(r["call_index"])
                    break
        entry["cache_fill_call_index_mean"] = _mean([float(f) for f in fills])
        # portable counterfactual (destination schedule B). The history must be
        # measured in the *destination's* own token count, not the nominal
        # target, so the comparison against B's cold charge is apples-to-apples.
        dest_tokens = _mean(vals("destination_cold", "input_tokens")) or L
        bt = dest_tokens / n_blocks
        pB = PRICES["B"]["peak"]
        entry["portable_charge_by_r_usd"] = {
            str(r): round(portable_charge(L, r, pB, n_blocks, bt), 6) for r in r_values}
        if bc:
            entry["portable_saving_vs_Bcold_pct"] = {
                str(r): round((bc - portable_charge(L, r, pB, n_blocks, bt)) / bc * 100, 1)
                for r in r_values}
        out["by_length"].append(entry)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
