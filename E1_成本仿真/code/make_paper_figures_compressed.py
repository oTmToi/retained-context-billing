#!/usr/bin/env python3
"""Build the four consolidated multi-panel figures for the compressed paper.

Fig 1  cost shape      (a) per-round tariff trajectories      [E1, calibrated]
                       (b) serving cost vs context length     [E3, measured]
                       (c) coverage ratio vs accumulation     [E1+E3, derived]
Fig 2  context utility (a) quality by condition               [E2, measured]
                       (b) quality by target position         [E2, measured]
                       (c) held-out RMSE by decay family      [E2, measured]
Fig 3  cross-provider  (a) cost by role  (b) premium          [E4, measured]
                       (c) first-token latency (d) portable saving by r
Fig 4  coverage        (a) coverage ceiling L* vs hit rate     [E1+E3, derived]
                       (b) admissible discount interval        [E1+E3, derived]

Writes PDFs into ../../paper/output/experiments/.
"""
from __future__ import annotations

import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3,
                     "figure.dpi": 200, "axes.titlesize": 9.5})

HERE = Path(__file__).resolve().parent
E1 = HERE.parent                       # E1_成本仿真/
E2 = E1.parent / "E2_上下文效用"
E3 = E1.parent / "E3_GPU成本"
E4 = E1.parent / "E4_跨API切换"
OUT = E1.parent / "paper" / "output" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)

CNY = 7.1
P_IN = 0.8 / CNY / 1e6
P_OUT = 2.7 / CNY / 1e6
S = 1.345e-8          # measured cold-prefill slope, USD/token
H_HIT = 0.80
TAIL = 250 + 750      # new input + retained output per round

C_LIN, C_CACHE, C_W = "#222222", "#2878b5", "#d95f02"


# ---------------------------------------------------------------- Fig 1
def fig1() -> None:
    rows = list(csv.DictReader(open(E1 / "results" / "per_round_costs.csv")))
    x = [int(r["round"]) for r in rows]

    g = defaultdict(list)
    e3fp = E3 / "results" / "e3_gpu_cost_raw_cache.csv"
    for r in csv.DictReader(open(e3fp)):
        if r.get("success") == "1" and r.get("cache_mode") in ("cold", "warm"):
            g[(int(r["context_tokens"]), r["cache_mode"])].append(r)
    mean = lambda k, f: st.mean([float(r[f]) for r in g[k] if r[f] not in ("", "None")])
    lens = sorted({k[0] for k in g})

    deltas = [4, 8, 16, 32, 64, 100, 155, 250, 500, 1000]
    # History charge alone must cover the expected cold-resend cost (the model
    # behind Section 10.1 and the E3 report): no credit for the new-content tail.
    cov, denom = [], (1 - H_HIT) * 65536 * S
    for D in deltas:
        J = max(1, 65536 // D)
        cov.append(P_IN * D * (1 - 0.90 ** J) / (1 - 0.90) / denom)

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.4))
    for k, lab, c in (("linear", "Linear", C_LIN), ("cache", "Cache", C_CACHE),
                      ("weighted", "Weighted", C_W)):
        ax[0].plot(x, [float(r[k + "_marginal"]) for r in rows], label=lab, color=c)
    ax[0].set(xlabel="Interaction round", ylabel="Marginal charge (USD)",
              title="(a) Per-round charge")
    ax[0].legend(fontsize=8)

    for mode, lab, mk in (("cold", "Cold (no cache)", "o-"), ("warm", "Warm (cache hit)", "s-")):
        ax[1].plot([L / 1000 for L in lens],
                   [mean((L, mode), "rental_cost_usd") + mean((L, mode), "energy_cost_usd") for L in lens],
                   mk, label=lab)
    ax[1].set(xlabel="Context length (K tokens)", ylabel="Serving cost (USD/request)",
              title="(b) Serving cost, measured")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)

    ax[2].plot(deltas, cov, "o-", color=C_W)
    ax[2].axhline(1.0, ls="--", color="gray", lw=1)
    ax[2].annotate("break-even", (deltas[0], 1.15), fontsize=8, color="gray")
    cross = next((d for d, c in zip(deltas, cov) if c >= 1), None)
    if cross:
        ax[2].annotate(f"covered above\n~{cross} tok/round", (cross, 1.0),
                       textcoords="offset points", xytext=(-58, 12), fontsize=8)
    ax[2].set(xscale="log", yscale="log",
              xlabel=r"Accumulation per round $\Delta$ (tokens)",
              ylabel="Coverage ratio (history charge / cold-resend cost)",
              title="(c) Coverage at 64K ($h=0.80$, $r=0.90$)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_cost_shape.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2
def fig2() -> None:
    fp = E2 / "02_results" / "main_cuad_code.csv"
    d = [r for r in csv.DictReader(open(fp))
         if r.get("dataset") == "cuad" and r.get("task_type") == "longdoc"]
    q = lambda c: [float(r["quality_score"]) for r in d if r["condition"] == c]

    conds = [("full", "full"), ("move_near", "move-near"), ("move_far", "move-far"),
             ("summary", "summary"), ("distractor", "distractor")]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.4))

    vals = [st.mean(q(c)) for c, _ in conds]
    cols = [C_CACHE, C_CACHE, C_CACHE, C_W, C_W]
    ax[0].bar([l for _, l in conds], vals, color=cols)
    for i, v in enumerate(vals):
        ax[0].text(i, v + .01, f"{v:.3f}", ha="center", fontsize=8)
    ax[0].set(ylabel="Mean quality", title="(a) Quality by condition (CUAD, $n=100$)")
    ax[0].set_ylim(0, .78)

    pos = [("move_far", "start\n(0–25%)"), ("full", "middle\n(25–75%)"), ("move_near", "end\n(75–100%)")]
    pv = [st.mean(q(c)) for c, _ in pos]
    ax[1].bar([l for _, l in pos], pv, color=["#2ca02c", "#c0392b", "#4c78b5"])
    for i, v in enumerate(pv):
        ax[1].text(i, v + .01, f"{v:.3f}", ha="center", fontsize=8)
    ax[1].set(ylabel="Mean quality", title="(b) Quality by target position (U-shaped)")
    ax[1].set_ylim(0, .78)

    fams = [("relevance-only", 0.303), ("piecewise", 0.311), ("power", 0.391),
            ("hyperbolic", 0.415), ("geometric", 0.431)]
    ax[2].barh([f for f, _ in fams][::-1], [v for _, v in fams][::-1],
               color=[C_W, C_CACHE, C_CACHE, C_CACHE, C_CACHE][::-1])
    for i, (_, v) in enumerate(fams[::-1]):
        ax[2].text(v + .005, i, f"{v:.3f}", va="center", fontsize=8)
    ax[2].set(xlabel="Held-out RMSE (lower is better)",
              title="(c) Decay families vs a relevance-only baseline")
    ax[2].set_xlim(0, .50)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_context_utility.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3
def fig3() -> None:
    rows = list(csv.DictReader(open(E4 / "results" / "e4_switching_raw_MERGED.csv")))
    gv = lambda x: float(x) if x not in ("", "None") else None
    m4 = lambda L, role, k: st.mean([gv(r[k]) for r in rows
                                     if r["history_nominal"] == L and r["role"] == role])
    L3, xl = ["10000", "100000", "200000"], [10, 100, 200]

    fig, ax = plt.subplots(1, 4, figsize=(16.5, 3.3))
    for role, lab, c, ls in (("incumbent_warm", "A warm (incumbent cache)", C_CACHE, "-"),
                             ("destination_cold", "B cold (destination)", C_W, "-"),
                             ("incumbent_cold", "A cold", "#7f7f7f", "--"),
                             ("destination_warm", "B warm", "#9ecae1", "--")):
        ax[0].plot(xl, [m4(L, role, "cost_usd") for L in L3], marker="o", ls=ls, label=lab, color=c)
    ax[0].set(xlabel="History (K tokens)", ylabel="Cost (USD/request)",
              title="(a) Cost by role")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=6.5)

    prem = [100 * (m4(L, "destination_cold", "cost_usd") / m4(L, "incumbent_warm", "cost_usd") - 1)
            for L in L3]
    ax[1].plot(xl, prem, "o-", color="#c0392b")
    for x, y in zip(xl, prem):
        ax[1].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=8)
    ax[1].set(xlabel="History (K tokens)", ylabel="Switching premium (%)",
              title="(b) Cold-switch premium")
    ax[1].set_ylim(min(prem) * .9, max(prem) * 1.08)

    for role, lab, c, ls in (("incumbent_warm", "A warm", C_CACHE, "-"),
                             ("incumbent_cold", "A cold", C_CACHE, "--"),
                             ("destination_cold", "B cold", C_W, "-"),
                             ("destination_warm", "B warm", C_W, "--")):
        ax[2].plot(xl, [m4(L, role, "ttft_ms") / 1000 for L in L3], marker="o", ls=ls, label=lab, color=c)
    ax[2].set(xlabel="History (K tokens)", ylabel="TTFT (s)",
              title="(c) First-token latency")
    ax[2].set_yscale("log")
    ax[2].legend(fontsize=6.5)

    rs, sv = [0.70, 0.80, 0.90, 0.95, 0.99], [67.6, 55.4, 34.9, 19.8, 4.4]
    ax[3].plot(rs, sv, "o-", color=C_W)
    for x, y in zip(rs, sv):
        ax[3].annotate(f"{y}%", (x, y), textcoords="offset points", xytext=(0, 7),
                       ha="center", fontsize=8)
    ax[3].set(xlabel="Discount $r$", ylabel="Saving vs cold switch (%)",
              title="(d) Portable-weighting saving")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_cross_provider.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4
def fig4() -> None:
    """History charge vs expected cold-resend cost (the Section 10.1 model)."""
    def hist_charge(D, r, W):
        J = max(1, int(W // D))
        return P_IN * D * (1 - r ** J) / (1 - r)

    def cold_cost(L, h):
        return (1 - h) * L * S

    fig, ax = plt.subplots(1, 2, figsize=(9.9, 3.5))

    hs = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    ch = hist_charge(250, 0.90, 65536)
    Ls = [ch / ((1 - h) * S) / 1000 for h in hs]
    ax[0].plot(hs, Ls, "o-", color=C_CACHE)
    for h, L in zip(hs, Ls):
        ax[0].annotate(f"{L:.0f}K", (h, L), textcoords="offset points", xytext=(0, 8),
                       ha="center", fontsize=7.5)
    ax[0].set(xlabel="Cache hit rate $h$", ylabel=r"Coverage ceiling $L^{*}$ (K tokens)",
              title=r"(a) Historical-component ceiling $L^{*}$ ($\Delta=250$, $r=0.90$)")
    ax[0].set_xlim(.45, 1.0)

    Lgrid = [8192, 16384, 32768, 65536, 131072, 262144]
    rmin = []
    for L in Lgrid:
        lo, hi = 0.10, 0.999
        for _ in range(90):
            mid = (lo + hi) / 2
            if hist_charge(250, mid, L) < cold_cost(L, H_HIT):
                lo = mid
            else:
                hi = mid
        rmin.append((lo + hi) / 2)
    xs = [L / 1000 for L in Lgrid]
    ax[1].plot(xs, rmin, "o-", color=C_W, label=r"coverage bound $r_{\min}$")
    ax[1].axhline(0.99, ls="--", color="gray", lw=1)
    ax[1].annotate("competitive bound 0.99", (xs[0], .993), fontsize=7.5, color="gray")
    ax[1].axhline(0.95, ls=":", color="#666", lw=1)
    ax[1].annotate("calibration $r=0.95$", (xs[0], .938), fontsize=7.5, color="#666")
    ax[1].set(xlim=(7, 300), ylim=(0.70, 1.02), xscale="log",
              xlabel="Context length (K tokens)",
              ylabel="Admissible discount $r$",
              title=r"(b) Admissible interval ($\Delta$=250, $h$=0.80)")
    ax[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_coverage_feasibility.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("figures written to", OUT)
