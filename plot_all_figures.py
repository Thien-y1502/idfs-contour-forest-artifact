"""Reproduce publication figures (Fig 3 - Fig 7) from verified CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
OUT = BASE / "figures" / "rendered"
OUT.mkdir(parents=True, exist_ok=True)

OI = {
    "blue": "#0072B2", "orange": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
    "gold": "#B87D00", "sky": "#56B4E9", "slate": "#2C3E50", "grey": "#64748B", "black": "#111827",
}

def _apply_style(base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font, "axes.titlesize": title_font, "axes.titleweight": "bold",
        "axes.labelsize": base_font, "xtick.labelsize": tick_font, "ytick.labelsize": tick_font,
        "legend.fontsize": legend_font, "legend.frameon": True, "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1", "axes.linewidth": 0.9, "axes.edgecolor": "#334155",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })

class _QK:
    @staticmethod
    def apply_style(_preset, base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5):
        _apply_style(base_font, title_font, tick_font, legend_font)

qk = _QK()


def boot_ci95(arr: Sequence[float], seed: int = 2026) -> Tuple[float, float, float]:
    x = np.asarray(arr, dtype=float)
    m = float(np.mean(x))
    if len(x) <= 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    bs = np.mean(x[idx], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return m, float(lo), float(hi)


def export_fig(fig: plt.Figure, stem: str, dpi: int = 300) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,svg,png}}")


def make_fig3_exact_mip_and_pop() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
    df = pd.read_csv(RES / "exact_mip_benchmark.csv")
    med = df[df["tier"] == "medium"].copy()
    pop_star = pd.read_csv(RES / "price_of_precedence_star.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 3.15), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Mean Route Optimality Gap (%) on 60 medium forests solved by HiGHS IDFS-MIP
    methods = [
        ("Best-order\nCC-PDFS", "gapK_CC", OI["grey"]),
        ("CC-RePack\n(NoSplit)", "gapK_RePack", OI["sky"]),
        ("Bicriteria\nB-IDFS", "gapK_BI", OI["orange"]),
        ("SFM-IDFS\n(Full)", "gapK_SFM", OI["blue"]),
    ]
    xs = np.arange(len(methods))
    means, los, his, cols = [], [], [], []
    for _, col, c in methods:
        m, lo, hi = boot_ci95(med[col].values * 100.0)
        means.append(m)
        los.append(max(0.0, m - lo))
        his.append(max(0.0, hi - m))
        cols.append(c)

    bars = ax1.bar(
        xs, means, width=0.56, color=cols, edgecolor=OI["slate"], linewidth=0.9, zorder=3
    )
    ax1.errorbar(
        xs, means, yerr=[los, his], fmt="none", ecolor=OI["black"], elinewidth=1.1, capsize=3.5, zorder=4
    )
    ymax1 = max(m + h for m, h in zip(means, his))
    ax1.set_ylim(0, max(5.0, ymax1 * 1.32))
    for i, (m, h) in enumerate(zip(means, his)):
        ax1.text(
            i, m + h + ax1.get_ylim()[1] * 0.035,
            f"{m:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=OI["slate"]
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.5)
    ax1.set_ylabel("Mean route gap to HiGHS MIP (%)")
    ax1.set_title("(a) Optimality Gap on 60 Medium Forests", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Analytical Star Family Price of Precedence vs. Certified Empirical Medium Forests
    r_vals = pop_star["r"].values
    pop_vals = pop_star["PoP_ratio"].values
    med_both = med[(med["mip_prec_status"] == "OPTIMAL") & (med["mip_noprec_status"] == "OPTIMAL")]
    emp_mean = float(med_both["PoP_K_ratio"].mean())
    emp_max = float(med_both["PoP_K_ratio"].max())
    n_both = len(med_both)

    ax2.plot(
        r_vals, pop_vals, color=OI["blue"], marker="o", markersize=5.2, linewidth=1.8,
        label=r"Adversarial star ($K^{\star}_{\mathrm{Prec}}/K^{\star}_{\mathrm{NoPrec}}$)", zorder=4
    )
    ax2.axhline(
        1.5, color=OI["orange"], linestyle="--", linewidth=1.35,
        label=r"Exact even-$r$ asymptote ($3/2$)", zorder=3
    )
    ax2.axhline(
        emp_mean, color=OI["green"], linestyle="-.", linewidth=1.5,
        label=f"Certified medium ({n_both} opt.: mean {emp_mean:.3f}, max {emp_max:.3f})", zorder=3
    )
    ax2.set_xlabel(r"Star half-degree parameter $r$")
    ax2.set_ylabel(r"Price of Precedence ($K^{\star}_{\mathrm{Prec}} / K^{\star}_{\mathrm{NoPrec}}$)")
    ax2.set_xticks([2, 4, 6, 8, 10, 12])
    ax2.set_ylim(0.95, 1.62)
    ax2.set_title("(b) Analytical vs. Empirical Price of Precedence", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1,
        frameon=True, fontsize=8.0, borderpad=0.35
    )

    fig.tight_layout(w_pad=1.6)
    export_fig(fig, "fig3_exact_mip_and_pop")


def make_fig4_controlled_ablation() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
    df = pd.read_csv(RES / "ablation_controlled.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 3.45), gridspec_kw={"width_ratios": [1.05, 1.18]})

    # Panel (a): Route ratio vs component count n (Splits OFF vs Splits ON from same CC start, B-IDFS, SFM-Full)
    ns = sorted(df["n_comp"].unique())
    x_pos = np.arange(len(ns))
    series = [
        ("CC-RePack (Splits OFF)", "CCRePack_rhoK", OI["grey"], "s", "--"),
        ("CC-SFM (Same start, Splits ON)", "CCSplit_rhoK", OI["purple"], "^", "-."),
        ("Bicriteria B-IDFS", "BI_rhoK", OI["orange"], "D", ":"),
        ("SFM-IDFS (Full)", "SFM_rhoK", OI["blue"], "o", "-"),
    ]
    ax1.axhline(1.0, color=OI["black"], linestyle=":", linewidth=1.0, alpha=0.65, zorder=1)
    for label, col, color, marker, ls in series:
        ys, ylo, yhi = [], [], []
        for n in ns:
            m, lo, hi = boot_ci95(df[df["n_comp"] == n][col].values)
            ys.append(m)
            ylo.append(lo)
            yhi.append(hi)
        ax1.plot(x_pos, ys, color=color, marker=marker, linestyle=ls, linewidth=1.75, markersize=5.2, label=label, zorder=4)
        ax1.fill_between(x_pos, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlabel(r"Number of forest components $n$")
    ax1.set_ylabel(r"Route ratio $\rho_K$ (vs. Best-order CC-PDFS)")
    ax1.set_title("(a) Controlled Split-OFF vs. Split-ON Scaling", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ymin1 = min(df["SFM_rhoK"].min(), 0.80)
    ax1.set_ylim(max(0.76, ymin1 - 0.03), 1.03)

    # Panel (b): Mechanism Decomposition (delta=0 vs delta>0)
    ab_methods = [
        ("CC-RePack\nNoSplit", "CCRePack_rhoK"),
        ("CC-SFM\nSplitOn", "CCSplit_rhoK"),
        ("SFM\nRootOnly", "RootSplit_rhoK"),
        ("SFM\nNoMerge", "NoMerge_rhoK"),
        ("SFM\nFull", "SFM_rhoK"),
    ]
    bx = np.arange(len(ab_methods))
    w = 0.36
    z_df = df[df["portal_mode"] == "zero"]
    p_df = df[df["portal_mode"] == "positive"]

    z_means, z_lo, z_hi = [], [], []
    p_means, p_lo, p_hi = [], [], []
    for _, col in ab_methods:
        m, lo, hi = boot_ci95((1.0 - z_df[col].values) * 100.0)
        z_means.append(m); z_lo.append(max(0.0, m - lo)); z_hi.append(max(0.0, hi - m))
        m2, lo2, hi2 = boot_ci95((1.0 - p_df[col].values) * 100.0)
        p_means.append(m2); p_lo.append(max(0.0, m2 - lo2)); p_hi.append(max(0.0, hi2 - m2))

    ax2.bar(bx - w / 2, z_means, width=w, color=OI["blue"], edgecolor=OI["slate"], linewidth=0.8, label=r"Zero portals ($\delta_i = 0$)", zorder=3)
    ax2.errorbar(bx - w / 2, z_means, yerr=[z_lo, z_hi], fmt="none", ecolor=OI["black"], elinewidth=1.0, capsize=2.8, zorder=4)
    ax2.bar(bx + w / 2, p_means, width=w, color=OI["green"], edgecolor=OI["slate"], linewidth=0.8, label=r"Positive portals ($\delta_i > 0$)", zorder=3)
    ax2.errorbar(bx + w / 2, p_means, yerr=[p_lo, p_hi], fmt="none", ecolor=OI["black"], elinewidth=1.0, capsize=2.8, zorder=4)

    ymax2 = max(max(m + h for m, h in zip(z_means, z_hi)), max(m + h for m, h in zip(p_means, p_hi)))
    ax2.set_ylim(0, max(4.0, ymax2 * 1.28))
    ax2.set_xticks(bx)
    ax2.set_xticklabels([m[0] for m in ab_methods], fontsize=8.0)
    ax2.set_ylabel("Mean route reduction vs. CC-PDFS (%)")
    ax2.set_title("(b) Mechanism Isolation by Portal Regime", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Clean external legends strictly below each panel (zero data occlusion!)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.8, columnspacing=0.9)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=8.0, columnspacing=0.9)

    fig.tight_layout(w_pad=1.5)
    export_fig(fig, "fig4_controlled_ablation")


def make_fig5_budget_and_topology() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.2)
    dfb = pd.read_csv(RES / "budget_sweep.csv")
    dft = pd.read_csv(RES / "topology_and_infra.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 3.35), gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Panel (a): Budget tightness sweep on EXACT SAME 48 forests
    gammas = sorted(dfb["gamma"].unique())
    gx = np.arange(len(gammas))
    b_series = [
        ("CC-RePack (NoSplit)", "CCRePack_rhoK", OI["grey"], "s", "--"),
        ("CC-SFM (SplitOn)", "CCSplit_rhoK", OI["purple"], "^", "-."),
        ("Bicriteria B-IDFS", "BI_rhoK", OI["orange"], "D", ":"),
        ("SFM-IDFS (Full)", "SFM_rhoK", OI["blue"], "o", "-"),
    ]
    ax1.axhline(1.0, color=OI["black"], linestyle=":", linewidth=1.0, alpha=0.6)
    for label, col, color, marker, ls in b_series:
        ys, ylo, yhi = [], [], []
        for g in gammas:
            m, lo, hi = boot_ci95(dfb[dfb["gamma"] == g][col].values)
            ys.append(m); ylo.append(lo); yhi.append(hi)
        ax1.plot(gx, ys, color=color, marker=marker, linestyle=ls, linewidth=1.75, markersize=5.2, label=label, zorder=4)
        ax1.fill_between(gx, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax1.set_xticks(gx)
    ax1.set_xticklabels([f"{g:.2f}" for g in gammas])
    ax1.set_xlabel(r"Budget tightness factor $\gamma = B / \max_i(\delta_i + h(T_i))$")
    ax1.set_ylabel(r"Route ratio $\rho_K$ (vs. Best-order CC-PDFS)")
    ax1.set_title("(a) Budget Tightness Sweep (Same 48 Forests)", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ymin1 = min(dfb.groupby("gamma")["SFM_rhoK"].mean().min() - 0.04, 0.85)
    ax1.set_ylim(ymin1, 1.03)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=True, fontsize=7.8, columnspacing=0.8)

    # Panel (b): Multi-topology + Municipal Feeder certified Gap_LB (%)
    fams = [
        ("recursive", "Recursive"),
        ("caterpillar", "Pipeline\nCaterpillar"),
        ("hub_spoke", "Hub-and-\nSpoke"),
        ("heavy_tail", "Heavy-\nTail"),
        ("municipal_feeder", "Municipal\nFeeder"),
    ]
    fx = np.arange(len(fams))
    w = 0.27
    cc_g, rp_g, sfm_g = [], [], []
    cc_e, rp_e, sfm_e = [], [], []
    for key, _ in fams:
        sub = dft[dft["family"] == key]
        m1, lo1, hi1 = boot_ci95(sub["CC_gapLB"].values * 100.0)
        m2, lo2, hi2 = boot_ci95(((sub["CCRePack_K"] - sub["lb_best_prec"]) / sub["lb_best_prec"]).values * 100.0)
        m3, lo3, hi3 = boot_ci95(sub["SFM_gapLB"].values * 100.0)
        cc_g.append(m1); cc_e.append([max(0.0, m1 - lo1), max(0.0, hi1 - m1)])
        rp_g.append(m2); rp_e.append([max(0.0, m2 - lo2), max(0.0, hi2 - m2)])
        sfm_g.append(m3); sfm_e.append([max(0.0, m3 - lo3), max(0.0, hi3 - m3)])

    ax2.bar(fx - w, cc_g, width=w, color=OI["grey"], edgecolor=OI["slate"], linewidth=0.75, label="Best-order CC-PDFS", zorder=3)
    ax2.errorbar(fx - w, cc_g, yerr=np.array(cc_e).T, fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.2, zorder=4)
    ax2.bar(fx, rp_g, width=w, color=OI["orange"], edgecolor=OI["slate"], linewidth=0.75, label="CC-RePack (NoSplit)", zorder=3)
    ax2.errorbar(fx, rp_g, yerr=np.array(rp_e).T, fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.2, zorder=4)
    ax2.bar(fx + w, sfm_g, width=w, color=OI["blue"], edgecolor=OI["slate"], linewidth=0.75, label="SFM-IDFS (Full)", zorder=3)
    ax2.errorbar(fx + w, sfm_g, yerr=np.array(sfm_e).T, fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.2, zorder=4)

    ax2.set_xticks(fx)
    ax2.set_xticklabels([lbl for _, lbl in fams], fontsize=8.0)
    ax2.set_ylabel(r"Mean gap to certified $\mathrm{LB}_{\mathrm{DFF}}$ (%)")
    ax2.set_title("(b) Topology & Municipal Feeder Benchmarks", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, fontsize=7.6, columnspacing=0.6)

    fig.tight_layout(w_pad=1.4)
    export_fig(fig, "fig5_budget_and_topology")


def make_fig6_adversarial_and_lambda() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.2, title_font=9.6, tick_font=8.6, legend_font=7.8)
    f2 = pd.read_csv(RES / "adversarial_factor_two.csv")
    lam_df = pd.read_csv(RES / "lambda_decision_demo.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.05, 3.10))

    # Panel (a): Factor-two family (clear non-overlapping visual encoding)
    N = f2["N"].values
    ax1.plot(N, f2["theory_bound"].values, color=OI["black"], linestyle="--", linewidth=1.3, label=r"Bound $2 - 2/N$", zorder=3)
    ax1.plot(
        N[::5], f2["ratio_old"].values[::5], color=OI["orange"], marker="s", markersize=4.8,
        linestyle="none", label="CC-PDFS / CB / B-IDFS", zorder=4
    )
    ax1.plot(N, f2["ratio_sfm"].values, color=OI["blue"], linewidth=2.0, label="SFM-IDFS (= opt.)", zorder=4)
    ax1.set_xlabel(r"Parameter $N$")
    ax1.set_ylabel(r"Route ratio $K / K^{\star}$")
    ax1.set_ylim(0.90, 2.10)
    ax1.set_title("(a) Factor-Two Separation", pad=7)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.5)

    # Panel (b): Generalized Split-Barrier Portal Threshold (delta = 0, 3, 6)
    lams = np.linspace(0, 22, 45)
    for delta, col, ls, mk in [
        (0, OI["blue"], "-", "o"),
        (3, OI["green"], "--", "s"),
        (6, OI["orange"], "-.", "^"),
    ]:
        net_saving = lams - (4.0 + 2.0 * delta)
        ax2.plot(lams, net_saving, color=col, linestyle=ls, linewidth=1.7, label=rf"$\delta={delta}$ ($\lambda^\star={4+2*delta}$)")
        ax2.scatter([4.0 + 2.0 * delta], [0.0], color=col, marker=mk, s=34, zorder=5, edgecolor="white", linewidth=0.5)
    ax2.axhline(0.0, color=OI["slate"], linestyle=":", linewidth=1.0)
    ax2.set_xlabel(r"Route overhead $\lambda$")
    ax2.set_ylabel(r"Net saving $(J^{\mathrm{ref}}_\lambda - J^{\mathrm{SFM}}_\lambda)/m$")
    ax2.set_title(r"(b) Portal Threshold $\lambda^\star = 4+2\delta$", pad=7)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.5)

    # Panel (c): Empirical Municipal Feeder lambda-decision curve
    ax3.plot(
        lam_df["lambda"].values, lam_df["rel_saving_SFM_vs_CC_pct"].values,
        color=OI["blue"], linewidth=1.9, label="SFM vs. CC-PDFS"
    )
    ax3.plot(
        lam_df["lambda"].values, lam_df["rel_saving_SFM_vs_BI_pct"].values,
        color=OI["green"], linestyle="--", linewidth=1.8, label="SFM vs. B-IDFS"
    )
    ax3.axhline(0.0, color=OI["slate"], linestyle=":", linewidth=1.0)
    ax3.set_xlabel(r"Per-route launch overhead $\lambda$")
    ax3.set_ylabel(r"Mean $J_\lambda$ saving (%)")
    ax3.set_title("(c) Municipal Feeder Policy Rule", pad=7)
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.5)

    fig.tight_layout(w_pad=1.2)
    export_fig(fig, "fig6_adversarial_and_lambda")


def make_fig7_scalability() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.0)
    df = pd.read_csv(RES / "scalability_large.csv")
    ns = sorted(df["n_comp"].unique())
    xs = np.arange(len(ns))
    v_labels = [f"{n}\n(~{int(round(df[df['n_comp']==n]['total_vertices'].mean()))} V)" for n in ns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.95, 3.55))

    # Panel (a): Clean discrete-x runtime scaling (log y, zero jagged x-clusters!)
    t_series = [
        ("DFF Lower Bound", "LB_t", OI["purple"], "v", ":"),
        ("Bicriteria B-IDFS", "BI_t", OI["green"], "D", "-."),
        ("Best-order CC-PDFS", "CC_t", OI["orange"], "s", "--"),
        ("SFM-IDFS (Full)", "SFM_t", OI["blue"], "o", "-"),
    ]
    for label, col, color, mk, ls in t_series:
        ys, ylo, yhi = [], [], []
        for n in ns:
            m, lo, hi = boot_ci95(df[df["n_comp"] == n][col].values)
            ys.append(m); ylo.append(max(1e-5, lo)); yhi.append(hi)
        ax1.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=1.75, markersize=5.2, label=label, zorder=4)
        ax1.fill_between(xs, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(v_labels, fontsize=8.0)
    ax1.set_xlabel("Components $n$ (mean total vertices)")
    ax1.set_ylabel("Planning runtime (s, log scale)")
    ax1.set_title("(a) Runtime Scaling up to $n=64$ Sectors", pad=8)
    ax1.grid(True, which="major", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=True, fontsize=7.8)

    # Panel (b): Certified Gap_LB (%) scaling up to n = 64
    g_series = [
        ("Best-order CC-PDFS", "CC_gapLB", OI["orange"], "s", "--"),
        ("Bicriteria B-IDFS", "BI_gapLB", OI["green"], "D", "-."),
        ("SFM-IDFS (Full)", "SFM_gapLB", OI["blue"], "o", "-"),
    ]
    for label, col, color, mk, ls in g_series:
        ys, ylo, yhi = [], [], []
        for n in ns:
            m, lo, hi = boot_ci95(df[df["n_comp"] == n][col].values * 100.0)
            ys.append(m); ylo.append(max(0.0, lo)); yhi.append(hi)
        ax2.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=1.75, markersize=5.2, label=label, zorder=4)
        ax2.fill_between(xs, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(v_labels, fontsize=8.0)
    ax2.set_xlabel("Components $n$ (mean total vertices)")
    ax2.set_ylabel(r"Certified gap to $\mathrm{LB}_{\mathrm{DFF}}$ (%)")
    ax2.set_title("(b) Certified Optimality Gap Scaling", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, frameon=True, fontsize=7.8)

    fig.tight_layout(w_pad=1.5)
    export_fig(fig, "fig7_scalability_large")


def main() -> None:
    make_fig3_exact_mip_and_pop()
    make_fig4_controlled_ablation()
    make_fig5_budget_and_topology()
    make_fig6_adversarial_and_lambda()
    make_fig7_scalability()
    print("All 5 Stage-6 data figures generated successfully.")


if __name__ == "__main__":
    main()
