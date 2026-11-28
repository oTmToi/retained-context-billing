#!/usr/bin/env python3
"""Dense multi-panel figures for the 8-page version of the paper.

    F1  costs and coverage feasibility           (5 panels, 2 rows)
    F2  context utility                       (3 panels, 1 row)
    F3  cross-provider switching              (4 panels, 2 rows)

Drawn at the printed width (6.5 in) so the on-page font size equals the size set
here; **every text element is at least 7 pt**. Panel attribution
([calibrated] / [measured] / [derived]) belongs in the LaTeX caption.
Cache state is colour-coded consistently across figures: cold = blue,
warm = orange. Numeric annotations use ASCII hyphens so the minus signs survive
PDF text extraction.

Writes F1_*.pdf / F2_*.pdf / F3_*.pdf into ../../paper/output/experiments/.
"""
from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": .3,
                     "figure.dpi": 300, "axes.titlesize": 9.5,
                     "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8,
                     "lines.linewidth": 1.2, "lines.markersize": 3.2})
BOX = dict(facecolor="white", edgecolor="none", alpha=.90, pad=1.4)

HERE = Path(__file__).resolve().parent
E1 = HERE.parent
E2 = E1.parent / "E2_上下文效用"
E3 = E1.parent / "E3_GPU成本"
E4 = E1.parent / "E4_跨API切换"
OUT = E1.parent / "paper" / "output" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)

CNY = 7.1
P_IN = 0.8 / CNY / 1e6
S = 1.345e-8                    # measured cold-prefill slope, USD/token (E3)
H_HIT = 0.80
DELTA = 250
R_COV = 0.90
R_MIN_PAPER, R_MAX = 0.83, 0.99
W64 = 65_536
C_LIN, C_CACHE, C_W = "#222222", "#2878b5", "#d95f02"   # blue = cold/cache, orange = warm/weighted
C_GREY = "#7f7f7f"
W = 6.5


def rows(path):
    """Read a CSV, skipping '#' header/comment lines."""
    with open(path) as fh:
        return list(csv.DictReader(l for l in fh if not l.startswith("#")))


def hist_charge(r, window=W64, delta=DELTA):
    j = max(1, window // delta)
    return P_IN * delta * (1 - r ** j) / (1 - r)


# --------------------------------------------------------------------- F1
def f1() -> None:
    per = rows(E1 / "results" / "per_round_costs.csv")
    rnd = [int(r["round"]) for r in per]

    g = defaultdict(list)
    for r in rows(E3 / "results" / "e3_gpu_cost_raw_cache.csv"):
        if r.get("success") == "1" and r.get("cache_mode") in ("cold", "warm"):
            g[(int(r["context_tokens"]), r["cache_mode"])].append(r)
    med = lambda k, c: st.median(float(x[c]) for x in g[k])
    cost = lambda k: med(k, "rental_cost_usd") + med(k, "energy_cost_usd")
    lens = sorted({k[0] for k in g})

    deltas = [4, 8, 16, 32, 64, 100, 155, 250, 500, 1000]
    denom = (1 - H_HIT) * W64 * S
    cov = []
    for D in deltas:
        j = max(1, W64 // D)
        cov.append(P_IN * D * (1 - R_COV ** j) / (1 - R_COV) / denom)

    fig = plt.figure(figsize=(W, 7.4))
    gs = GridSpec(3, 2, figure=fig, hspace=.62, wspace=.30,
                  left=.105, right=.985, top=.955, bottom=.055)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
          fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
          fig.add_subplot(gs[2, 0:2])]

    # (a) per-round charge
    for k, lab, c in (("linear", "Linear", C_LIN), ("cache", "Cache", C_CACHE),
                      ("weighted", "Weighted", C_W)):
        ax[0].plot(rnd, [float(r[k + "_marginal"]) for r in per], label=lab, color=c)
    ax[0].set(xlabel="Round", ylabel="Marginal charge (USD)", ylim=(-.0008, .019),
              title="(a) Per-round charge")
    ax[0].legend(loc="lower right")
    ax[0].annotate("crossover: 111 / 164 / 182\ncumulative saving 27.8%", (.04, .97),
                   xycoords="axes fraction", va="top", fontsize=7.5, bbox=BOX)

    # (b) measured serving cost; the four table rows are the point labels
    for mode, lab, mk, c, dy in (("cold", "Cold (no cache)", "o-", C_CACHE, 7),
                                 ("warm", "Warm (cache hit)", "s-", C_W, 7)):
        y = [cost((L, mode)) for L in lens]
        ax[1].plot([L / 1000 for L in lens], y, mk, label=lab, color=c)
        for i, (L, v) in enumerate(zip(lens, y)):
            if mode == "warm" and i != 0:
                continue          # warm labels only at the ends; see caption
            ax[1].annotate(f"{v:.2e}", (L / 1000, v), textcoords="offset points",
                           xytext=(5 if i == 0 else 0, dy if mode == "cold" else 8),
                           ha="left" if i == 0 else "center", fontsize=7.5, color=c, bbox=BOX)
    ax[1].set(xlabel="Context length (K tokens)", ylabel="USD/request", yscale="log",
              xscale="log", xlim=(2.2, 105), ylim=(3e-7, 3e-3), title="(b) Serving cost")
    ax[1].set_xticks([4, 8, 16, 32, 64])
    ax[1].set_xticklabels(["4", "8", "16", "32", "64"])
    ax[1].legend(loc="lower left", framealpha=.9, ncol=2, fontsize=7.5)
    ax[1].annotate("237$\\times$ at 64K\nslope 1.35e-8/token", (.97, .46),
                   xycoords="axes fraction", ha="right", va="top", fontsize=7.5, bbox=BOX)

    # (c) coverage ratio vs accumulation (64K slice)
    ax[2].plot(deltas, cov, "o-", color=C_W)
    ax[2].axhline(1.0, ls="--", color=C_GREY, lw=1)
    ax[2].annotate("break-even", (1000, 1.3), fontsize=7.5, color=C_GREY, ha="right")
    ax[2].set(xscale="log", yscale="log", xlabel=r"Accumulation $\Delta$ (tok/round)",
              ylabel="Coverage ratio", title="(c) Coverage at 64K")

    # (d) coverage ceiling L* vs hit rate
    hs = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    Ls = [hist_charge(R_COV) / ((1 - h) * S) / 1000 for h in hs]
    ax[3].plot(hs, Ls, "o-", color=C_CACHE)
    for h, L in zip(hs, Ls):
        ax[3].annotate(f"{L:.0f}K", (h, L), textcoords="offset points", xytext=(0, 6),
                       ha="center", fontsize=7.5, bbox=BOX)
    ax[3].set(xlabel="Cache-hit rate $h$", ylabel=r"Ceiling $L^{*}$ (K tokens)",
              ylim=(0, 500), xlim=(.45, 1.03), title=r"(d) Coverage ceiling $L^{*}$")
    ax[3].axvline(0.67, ls=":", color="#c0392b", lw=1.1)
    ax[3].annotate("$h^{*}=0.67$", (0.655, 300), ha="right", fontsize=7.5, color="#c0392b",
                   bbox=BOX)

    # (e) admissible discount
    Lgrid = [8192, 16384, 32768, 65536, 131072, 262144]
    rmin = []
    for L in Lgrid:
        lo, hi = 1e-6, .999999
        for _ in range(120):
            m = (lo + hi) / 2
            if hist_charge(m, L) >= (1 - H_HIT) * L * S:
                hi = m
            else:
                lo = m
        rmin.append((lo + hi) / 2)
    xs = [L / 1000 for L in Lgrid]
    ax[4].plot(xs, rmin, "o-", color=C_W, label=r"$r_{\min}$ (coverage)")
    ax[4].axhspan(R_MIN_PAPER, R_MAX, color="#cfe3f2", alpha=.55, zorder=0)
    ax[4].axhline(R_MAX, ls="--", color=C_GREY, lw=1)
    ax[4].axhline(R_MIN_PAPER, ls="--", color=C_GREY, lw=1)
    ax[4].annotate("admissible $r\\in[0.83,0.99]$", (.97, .92), xycoords="axes fraction",
                   ha="right", fontsize=7.5, bbox=BOX)
    ax[4].set(xlim=(6, 400), ylim=(.70, 1.03), xscale="log",
              xlabel="Context length (K tokens)", ylabel="Admissible discount $r$",
              title=r"(e) Admissible discount")
    ax[4].legend(loc="lower right", framealpha=.9)
    fig.savefig(OUT / "F1_cost_coverage.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- F2
def f2() -> None:
    d = [r for r in rows(E2 / "02_results" / "main_cuad_code.csv")
         if r.get("dataset") == "cuad" and r.get("task_type") == "longdoc"]
    q = lambda c: [float(r["quality_score"]) for r in d if r["condition"] == c]

    ci = {}
    for r in rows(E2 / "02_results" / "e2_paired_ci.csv"):
        if r.get("sample") == "primary":
            ci[r["contrast_a_minus_b"]] = (float(r["point"]), float(r["ci_low"]), float(r["ci_high"]))

    fig = plt.figure(figsize=(W, 5.4))
    gs = GridSpec(2, 2, figure=fig, hspace=.62, wspace=.30,
                  left=.125, right=.985, top=.945, bottom=.09)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
          fig.add_subplot(gs[1, 0:2])]

    # (a) contrasts vs full, with the 95% CI of each contrast
    order = [("distractor-full", "distractor"), ("summary-full", "summary"),
             ("move_far-full", "move-far"), ("move_near-full", "move-near")]
    pt = [ci[k][0] for k, _ in order]
    err = [[ci[k][0] - ci[k][1] for k, _ in order],
           [ci[k][2] - ci[k][0] for k, _ in order]]
    ax[0].bar([l for _, l in order], pt, yerr=err, capsize=2.5,
              color=[C_W, C_W, C_CACHE, C_CACHE])
    ax[0].axhline(0, color="k", lw=.8)
    ax[0].set(ylabel="Quality change vs full", ylim=(-.36, .22),
              title="(a) Quality by condition")
    ax[0].tick_params(axis="x", rotation=22)
    ax[0].annotate(f"full = {st.mean(q('full')):.3f}", (.97, .05),
                   xycoords="axes fraction", ha="right", fontsize=7.5, bbox=BOX)

    # (b) position, levels; orange marks the reference (full) condition
    pos = [("move_far", "start"), ("full", "middle"), ("move_near", "end")]
    pv = [st.mean(q(c)) for c, _ in pos]
    ax[1].bar([l for _, l in pos], pv, color=[C_CACHE, C_W, C_CACHE])
    for i, v in enumerate(pv):
        ax[1].text(i, v - .07, f"{v:.3f}", ha="center", va="top", fontsize=7.5,
                   color="white", fontweight="bold")
    ax[1].set(ylim=(0, 1.42), ylabel="Mean quality", title="(b) Target position")
    ax[1].annotate("start-mid\n+0.058\n[+0.020, +0.10]", (.02, .68),
                   xycoords="axes fraction", ha="left", va="bottom", fontsize=7.5, bbox=BOX)
    ax[1].annotate("end-mid\n+0.014\n(n.s.)", (.98, .68),
                   xycoords="axes fraction", ha="right", va="bottom", fontsize=7.5, bbox=BOX)
    ax[1].annotate("near-far = -0.045", (.50, .93), xycoords="axes fraction",
                   ha="center", va="bottom", fontsize=7.5, bbox=BOX)

    # (c) held-out RMSE by decay family
    fams = [("relevance-only", 0.303), ("piecewise", 0.311), ("power", 0.391),
            ("hyperbolic", 0.415), ("geometric", 0.431)]
    ax[2].barh([f for f, _ in fams][::-1], [v for _, v in fams][::-1],
               color=[C_W, C_CACHE, C_CACHE, C_CACHE, C_CACHE][::-1])
    for i, (_, v) in enumerate(fams[::-1]):
        ax[2].text(v + .008, i, f"{v:.3f}", va="center", fontsize=7.5, bbox=BOX)
    ax[2].set(xlim=(0, .56), xlabel="Held-out RMSE", title="(c) Decay families")
    ax[2].tick_params(axis="y", labelsize=7)
    fig.savefig(OUT / "F2_context_utility.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- F3
def f3() -> None:
    raw = rows(E4 / "results" / "e4_switching_raw_MERGED.csv")
    gv = lambda x: float(x) if x not in ("", "None") else None
    m = lambda L, role, k: st.mean([gv(r[k]) for r in raw
                                    if r["history_nominal"] == L and r["role"] == role
                                    and r[k] not in ("", "None")])
    L3, xl = ["10000", "100000", "200000"], [10, 100, 200]
    prem = {}
    for r in rows(E4 / "results" / "e4_premium_ci.csv"):
        if r.get("history_tokens"):
            prem[r["history_tokens"]] = (float(r["premium_pct"]), float(r["ci_low_pct"]),
                                         float(r["ci_high_pct"]))

    fig = plt.figure(figsize=(W, 4.6))
    gs = GridSpec(2, 2, figure=fig, hspace=1.0, wspace=.36,
                  left=.11, right=.985, top=.90, bottom=.19)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
          fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    # (a) cost per request: colour = cache state (cold blue / warm orange), style = provider
    for role, lab, c, ls in (("incumbent_warm", "A warm", C_W, "-"),
                             ("destination_warm", "B warm", C_W, "--"),
                             ("incumbent_cold", "A cold", C_CACHE, "-"),
                             ("destination_cold", "B cold", C_CACHE, "--")):
        y = [m(L, role, "cost_usd") for L in L3]
        ax[0].plot(xl, y, "o", ls=ls, color=c)
        ax[0].annotate(lab, (xl[-1], y[-1]), textcoords="offset points",
                       xytext=(6, 0), ha="left", va="center", fontsize=7.5, color=c, bbox=BOX)
    ax[0].set(xlabel="History (K tokens)", ylabel="USD/request", yscale="log",
              xlim=(7, 240), title="(a) Cost by provider and cache state")

    # (b) premium with CI
    ys = [prem[L][0] for L in L3]
    err = [[prem[L][0] - prem[L][1] for L in L3], [prem[L][2] - prem[L][0] for L in L3]]
    ax[1].errorbar(xl, ys, yerr=err, fmt="o-", color="#c0392b", capsize=2.5)
    for i, (x, y) in enumerate(zip(xl, ys)):
        ax[1].annotate(f"{y:.0f}%", (x, y), textcoords="offset points",
                       xytext=(7, -4), ha="left", va="top", fontsize=7.5, bbox=BOX)
    ax[1].set(xlabel="History (K tokens)", ylabel="Premium (%)", ylim=(1050, 2950),
              xlim=(7, 300), title="(b) Cold-switch premium")

    # (c) waterfall decomposition at 100K; labels carry enough precision to close
    L = "100000"
    toks = m(L, "destination_cold", "input_tokens") / m(L, "incumbent_warm", "input_tokens")
    price = 0.8 / 0.04
    gross = toks * price
    final = 1 + prem[L][0] / 100
    steps = [("A warm", 0, 1.0), ("tokeniser", 1.0, toks),
             ("list price", toks, gross), ("dilution", gross, final),
             ("measured", 0, final)]
    lab_txt = ["1.00", f"{toks:.2f}", f"{gross:.2f}", f"{final - gross:+.2f}", f"{final:.2f}"]
    for i, (lab, base, top) in enumerate(steps):
        col = {0: C_CACHE, 1: "#c0392b", 2: "#c0392b", 3: C_GREY, 4: "#c0392b"}[i]
        ax[2].bar(i, top - base, bottom=base, color=col, width=.62)
    for i, (lab, base, top) in enumerate(steps):
        ax[2].annotate(lab_txt[i], (i, max(base, top) + 1.5), ha="center", fontsize=7.5, bbox=BOX)
    ax[2].set_xticks(range(5))
    ax[2].set_xticklabels([s[0] for s in steps], fontsize=7.5, rotation=20)
    ax[2].set(ylabel="Premium ($\\times$ A warm)", ylim=(0, 36),
              title="(c) Decomposition at 100K")
    ax[2].annotate(f"{toks:.2f}$\\times${price:.0f} $\\approx$ {gross:.2f}", (.03, .95),
                   xycoords="axes fraction", ha="left", va="top", fontsize=7.5, bbox=BOX)

    # (d) portable saving vs r
    rs = [0.70, 0.80, 0.90, 0.95, 0.99]
    # Read from the artefact rather than hard-coding, so the panel cannot drift
    # from the text (the previous hard-coded entry was 19.8 for 19.747).
    api = {round(float(row["r"]), 2): float(row["portable_vs_cold_saving_pct"])
           for row in rows(E1 / "results" / "api_switching.csv")}
    sv = [api[r] for r in rs]
    ax[3].plot(rs, sv, "o-", color=C_W)
    for i, (x, y) in enumerate(zip(rs, sv)):
        ax[3].annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                       xytext=(0, -15 if i == 0 else 8), ha="center",
                       fontsize=7.5, bbox=BOX)
    ax[3].set(xlabel="Discount $r$", ylabel="Saving vs cold switch (%)", ylim=(-8, 92), xlim=(0.675, 1.035),
              title="(d) Saving from portability")
    ax[3].annotate("identical at 10K / 100K / 200K", (.03, .09), xycoords="axes fraction",
                   ha="left", va="bottom", fontsize=7.5, bbox=BOX)
    fig.savefig(OUT / "F3_cross_provider.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- F4 (compression path)
def f4() -> None:
    """Cumulative charge along a 1,200-round session, truncation vs compression."""
    traj = rows(E1 / "results" / "compression_trajectory.csv")
    styles = [("hard_truncation", "Cache - truncate", C_CACHE, "-"),
              ("summary_cache", "Cache - compress", C_CACHE, "--"),
              ("hard_truncation", "Weighted - truncate", C_W, "-"),
              ("summary_cache", "Weighted - compress", C_W, "--")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    fig.subplots_adjust(wspace=.26, left=.085, right=.985, top=.90, bottom=.16)
    for j, (window, title) in enumerate(((128_000, "128K window"), (1_000_000, "1M window"))):
        for policy, lab, col, ls in styles:
            d = [r for r in traj if int(r["window"]) == window and r["policy"] == policy]
            key = "weighted_cumulative" if lab.startswith("Weighted") else "cache_cumulative"
            ax[j].plot([int(r["round"]) for r in d], [float(r[key]) for r in d],
                       ls, color=col, lw=1.3, label=lab)
        c_round = next((int(r["round"]) for r in traj if int(r["window"]) == window
                        and r["policy"] == "summary_cache" and int(r["compressions"]) > 0), None)
        b_round = next((int(r["round"]) for r in traj if int(r["window"]) == window
                        and r["policy"] == "hard_truncation" and int(r["history_bound"]) > 0), None)
        if c_round:
            ax[j].axvline(c_round, ls="-.", color=C_GREY, lw=1.1)
            ax[j].annotate(f"compress r{c_round}", (c_round, .06),
                           xycoords=("data", "axes fraction"), fontsize=7.5, rotation=90,
                           ha="right", va="bottom", color=C_GREY)
        if b_round:
            ax[j].axvline(b_round, ls=":", color=C_GREY, lw=1.1)
            ax[j].annotate(f"binds r{b_round}", (b_round, .06),
                           xycoords=("data", "axes fraction"), fontsize=7.5, rotation=90,
                           ha="left", va="bottom", color=C_GREY)
        ax[j].set(xlabel="Round", ylabel="Cumulative charge (USD)", title=title, xlim=(0, 1200))
        ax[j].legend(loc="upper left", fontsize=7.5, framealpha=.92)
    fig.savefig(OUT / "F4_compression_path.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    f1(); f2(); f3(); f4()
    print("dense figures written to", OUT)
