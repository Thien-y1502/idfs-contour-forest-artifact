"""Generate Publication-Grade Pure-Vector Figures (Fig 3 - Fig 7) for 15_IDFS (Elsevier cas-sc).

Strictly enforces:
- Exact 1.0x Elsevier cas-sc print width (6.48 in, savefig.bbox='standard')
- STIXGeneral Type-42 serif typography + mathtext.fontset='stix'
- Okabe-Ito colorblind-safe palette with raw observation overlays (boxplots + all N paired points + route-ratio ECDF)
- Fail-closed CSV loading (zero silent .get(..., 0) / .fillna(0) / except: pass)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import q1_figure_kit as qk

RES = BASE / "results"
OUT = BASE / "figures" / "compiled"
PAPER = BASE / "paper"
OUT.mkdir(parents=True, exist_ok=True)

OI = qk.OI
CASSC_WIDTH = 6.48


def _require_csv(name: str, required_cols: Sequence[str]) -> pd.DataFrame:
    path = RES / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name} missing required columns: {missing}")
    if df.empty or df[list(required_cols)].isna().any().any():
        raise ValueError(f"{name} is empty or has NaNs in {required_cols}")
    return df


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


def export_fig(fig: plt.Figure, stem: str, paper_name: str, dpi: int = 300) -> None:
    mpl.rcParams["savefig.bbox"] = "standard"
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=dpi)
    if PAPER.exists():
        fig.savefig(PAPER / paper_name)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,svg,png}} -> {paper_name}")


def _draw_box_plus_raw(
    ax: plt.Axes,
    pos: float,
    vals: np.ndarray,
    color: str,
    width: float = 0.44,
    seed: int = 2026,
    marker: str = "o",
) -> None:
    bp = ax.boxplot(
        [vals],
        positions=[pos],
        widths=width,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": OI["black"], "linewidth": 1.3},
        whiskerprops={"color": color, "linewidth": 1.0},
        capprops={"color": color, "linewidth": 1.0},
        boxprops={"facecolor": color, "edgecolor": color, "linewidth": 1.0, "alpha": 0.22},
        zorder=2,
    )
    rng = np.random.default_rng(seed)
    jit = rng.uniform(-width * 0.30, width * 0.30, size=len(vals))
    ax.scatter(
        np.full(len(vals), pos) + jit,
        vals,
        color=color,
        marker=marker,
        s=11,
        alpha=0.48,
        edgecolors="none",
        zorder=3,
    )
    m, lo, hi = boot_ci95(vals)
    ax.errorbar(
        [pos],
        [m],
        yerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
        fmt="D",
        color=OI["black"],
        mfc=color,
        mec=OI["black"],
        markersize=4.5,
        elinewidth=1.2,
        capsize=2.4,
        zorder=5,
    )


def make_fig3_exact_mip_and_pop() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=8.6, legend_font=8.0)
    df = _require_csv(
        "exact_mip_benchmark.csv",
        ["tier", "mip_prec_status", "mip_noprec_status", "PoP_K_ratio", "gapK_CC", "gapK_RePack", "gapK_BI", "gapK_SFM"],
    )
    med = df[df["tier"] == "medium"].copy()
    if len(med) != 60:
        raise ValueError(f"Expected 60 medium forests, got {len(med)}")
    pop_star = _require_csv("price_of_precedence_star.csv", ["r", "PoP_ratio"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CASSC_WIDTH, 3.85), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.09, right=0.965, top=0.90, bottom=0.31, wspace=0.34)

    methods = [
        ("Best-order\nCC-PDFS", "gapK_CC", OI["grey"]),
        ("CC-RePack\n(NoSplit)", "gapK_RePack", OI["sky"]),
        ("Bicriteria\nB-IDFS", "gapK_BI", OI["orange"]),
        ("SFM-IDFS\n(Full)", "gapK_SFM", OI["blue"]),
    ]
    xs = np.arange(len(methods))
    max_gap = max(float(med[col].max() * 100.0) for _, col, _ in methods)
    y_top = max(32.0, max_gap + 5.5)
    for i, (_, col, c) in enumerate(methods):
        vals = med[col].to_numpy() * 100.0
        _draw_box_plus_raw(ax1, float(i), vals, c, width=0.46, seed=2026 + i)
        m = float(np.mean(vals))
        q95 = float(np.percentile(vals, 95))
        ax1.text(i, max(q95, float(np.max(vals))) + 1.0, f"{m:.2f}%", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color=OI["slate"])

    ax1.set_ylim(-1.2, y_top)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.3)
    ax1.set_ylabel("Route gap to HiGHS MIP (%)")
    ax1.set_title("(a) Optimality Gap (60 Medium Forests)", pad=10)
    qk.style_axes(ax1, grid="")
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    # Panel (b): Analytical Star Family vs 36 Certified Medium Forests (all 36 raw points overlaid)
    r_vals = pop_star["r"].to_numpy()
    pop_vals = pop_star["PoP_ratio"].to_numpy()
    med_both = med[(med["mip_prec_status"] == "OPTIMAL") & (med["mip_noprec_status"] == "OPTIMAL")].copy()
    emp_vals = med_both["PoP_K_ratio"].to_numpy()
    emp_mean = float(np.mean(emp_vals))
    emp_max = float(np.max(emp_vals))
    n_both = len(med_both)

    ax2.plot(
        r_vals, pop_vals, color=OI["blue"], marker="o", markersize=4.8, linewidth=1.75,
        label=r"Adversarial star ($K^{\star}_{\mathrm{Prec}}/K^{\star}_{\mathrm{NoPrec}}$)", zorder=4,
    )
    ax2.axhline(1.5, color=OI["orange"], linestyle="--", linewidth=1.35, label=r"Even-$r$ asymptote ($3/2$)", zorder=3)
    ax2.axhline(emp_mean, color=OI["green"], linestyle="-.", linewidth=1.5,
                label=f"36 opt. forests (mean {emp_mean:.3f}, max {emp_max:.3f})", zorder=3)

    # Overlay all 36 certified medium forest PoP ratios across a clean right-edge strip (x=12.9)
    rng = np.random.default_rng(15)
    rx = 12.9 + rng.uniform(-0.35, 0.35, size=n_both)
    ax2.scatter(rx, emp_vals, color=OI["green"], marker="s", s=13, alpha=0.55, edgecolors="none", zorder=4)
    ax2.text(12.9, 1.28, f"n={n_both}", ha="center", va="bottom", fontsize=7.8, color=OI["green"], fontweight="bold")

    ax2.set_xlabel(r"Star half-degree $r$ (right: 36 forests)")
    ax2.set_ylabel(r"Price of Precedence ($K^{\star}_{\mathrm{Prec}} / K^{\star}_{\mathrm{NoPrec}}$)")
    ax2.set_xticks([2, 4, 6, 8, 10, 12])
    ax2.set_xlim(1.3, 13.7)
    ax2.set_ylim(0.95, 1.62)
    ax2.set_title("(b) Star vs. Empirical Price of Precedence", pad=10)
    qk.style_axes(ax2, grid="major")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=True, fontsize=7.5, borderpad=0.3)

    export_fig(fig, "fig3_exact_mip_and_pop", "fig3.pdf")


def make_fig4_controlled_ablation() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=8.6, legend_font=7.8)
    df = _require_csv(
        "ablation_controlled.csv",
        ["n_comp", "portal_mode", "CCRePack_rhoK", "CCSplit_rhoK", "BI_rhoK", "RootSplit_rhoK", "NoMerge_rhoK", "SFM_rhoK"],
    )
    if len(df) != 96:
        raise ValueError(f"Expected 96 paired forests in ablation_controlled.csv, got {len(df)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CASSC_WIDTH, 4.10), gridspec_kw={"width_ratios": [0.96, 1.24]})
    fig.subplots_adjust(left=0.105, right=0.985, top=0.73, bottom=0.15, wspace=0.31)

    ns = sorted(df["n_comp"].unique())
    x_pos = np.arange(len(ns))
    series = [
        ("CC-RePack (Splits OFF)", "CCRePack_rhoK", OI["grey"], "s", "--"),
        ("CC-SFM (Same start, ON)", "CCSplit_rhoK", OI["purple"], "^", "-."),
        ("Bicriteria B-IDFS", "BI_rhoK", OI["orange"], "D", ":"),
        ("SFM-IDFS (Full)", "SFM_rhoK", OI["blue"], "o", "-"),
    ]
    ax1.axhline(1.0, color=OI["black"], linestyle=":", linewidth=1.0, alpha=0.65, zorder=1)
    rng = np.random.default_rng(42)
    for idx_n, n in enumerate(ns):
        sub_n = df[df["n_comp"] == n]
        ax1.scatter(np.full(len(sub_n), idx_n - 0.10) + rng.uniform(-0.04, 0.04, len(sub_n)),
                    sub_n["CCRePack_rhoK"].to_numpy(), color=OI["grey"], s=8, alpha=0.28, edgecolors="none", zorder=2)
        ax1.scatter(np.full(len(sub_n), idx_n + 0.10) + rng.uniform(-0.04, 0.04, len(sub_n)),
                    sub_n["SFM_rhoK"].to_numpy(), color=OI["blue"], s=8, alpha=0.30, edgecolors="none", zorder=2)

    for label, col, color, marker, ls in series:
        ys, ylo, yhi = [], [], []
        for n in ns:
            m, lo, hi = boot_ci95(df[df["n_comp"] == n][col].values)
            ys.append(m); ylo.append(lo); yhi.append(hi)
        ax1.plot(x_pos, ys, color=color, marker=marker, linestyle=ls, linewidth=1.7, markersize=4.8, label=label, zorder=4)
        ax1.fill_between(x_pos, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlabel(r"Number of forest components $n$")
    ax1.set_ylabel(r"Route ratio $\rho_K$ (vs. Best-order CC-PDFS)")
    ax1.set_title("(a) Controlled Split-OFF vs. Split-ON", pad=40)
    qk.style_axes(ax1, grid="major")
    ax1.set_ylim(0.75, 1.07)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=True, fontsize=6.9, columnspacing=0.55, labelspacing=0.45, borderpad=0.28)

    # Panel (b): Boxplot + all 96 paired forest points (48 zero + 48 positive portals)
    ab_methods = [
        ("CC-RePack\nNoSplit", "CCRePack_rhoK"),
        ("CC-SFM\nSplitOn", "CCSplit_rhoK"),
        ("SFM\nRootOnly", "RootSplit_rhoK"),
        ("SFM\nNoMerge", "NoMerge_rhoK"),
        ("SFM\nFull", "SFM_rhoK"),
    ]
    bx = np.arange(len(ab_methods))
    z_df = df[df["portal_mode"] == "zero"]
    p_df = df[df["portal_mode"] == "positive"]

    for i, (_, col) in enumerate(ab_methods):
        z_vals = (1.0 - z_df[col].to_numpy()) * 100.0
        p_vals = (1.0 - p_df[col].to_numpy()) * 100.0
        _draw_box_plus_raw(ax2, i - 0.18, z_vals, OI["blue"], width=0.28, seed=100 + i, marker="o")
        _draw_box_plus_raw(ax2, i + 0.18, p_vals, OI["green"], width=0.28, seed=200 + i, marker="s")

    ax2.axhline(0.0, color=OI["slate"], linestyle=":", linewidth=0.9, zorder=1)
    ax2.plot([], [], color=OI["blue"], marker="o", linestyle="-", linewidth=3.0, alpha=0.5, label=r"Zero portals ($\delta_i = 0$, $n=48$)")
    ax2.plot([], [], color=OI["green"], marker="s", linestyle="-", linewidth=3.0, alpha=0.5, label=r"Positive portals ($\delta_i > 0$, $n=48$)")
    ax2.set_ylim(-5.5, 21.0)
    ax2.set_xlim(-0.65, 4.65)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([m[0] for m in ab_methods], fontsize=7.1, linespacing=1.25)
    ax2.set_ylabel("Route reduction vs. CC-PDFS (%)")
    ax2.set_title("(b) Mechanism Isolation (All 96 Forests)", pad=40)
    qk.style_axes(ax2, grid="")
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=1, frameon=True, fontsize=7.2, labelspacing=0.45, borderpad=0.28)

    export_fig(fig, "fig4_controlled_ablation", "fig4.pdf")


def make_fig5_budget_and_topology() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.0, title_font=9.4, tick_font=8.0, legend_font=7.1)
    dfb = _require_csv("budget_sweep.csv", ["gamma", "CCRePack_rhoK", "CCSplit_rhoK", "BI_rhoK", "SFM_rhoK"])
    dft = _require_csv("topology_and_infra.csv", ["family", "lb_best_prec", "CC_gapLB", "CCRePack_K", "SFM_gapLB", "CCRePack_rhoK", "BI_rhoK", "SFM_rhoK"])
    dfa = _require_csv("ablation_controlled.csv", ["CCRePack_rhoK", "CCSplit_rhoK", "SFM_rhoK"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(CASSC_WIDTH, 4.30), gridspec_kw={"width_ratios": [0.92, 1.32, 0.96]})
    fig.subplots_adjust(left=0.095, right=0.968, top=0.66, bottom=0.14, wspace=0.38)

    # Panel (a): Budget tightness sweep on 48 fixed forests (192 paired runs)
    gammas = sorted(dfb["gamma"].unique())
    gx = np.arange(len(gammas))
    b_series = [
        ("CC-RePack", "CCRePack_rhoK", OI["grey"], "s", "--"),
        ("CC-SFM", "CCSplit_rhoK", OI["purple"], "^", "-."),
        ("B-IDFS", "BI_rhoK", OI["orange"], "D", ":"),
        ("SFM-IDFS", "SFM_rhoK", OI["blue"], "o", "-"),
    ]
    ax1.axhline(1.0, color=OI["black"], linestyle=":", linewidth=0.9, alpha=0.6)
    rng = np.random.default_rng(55)
    for gi, g in enumerate(gammas):
        sub_g = dfb[dfb["gamma"] == g]
        ax1.scatter(np.full(len(sub_g), gi) + rng.uniform(-0.08, 0.08, len(sub_g)),
                    sub_g["SFM_rhoK"].to_numpy(), color=OI["blue"], s=6, alpha=0.24, edgecolors="none", zorder=2)
    for label, col, color, marker, ls in b_series:
        ys, ylo, yhi = [], [], []
        for g in gammas:
            m, lo, hi = boot_ci95(dfb[dfb["gamma"] == g][col].values)
            ys.append(m); ylo.append(lo); yhi.append(hi)
        ax1.plot(gx, ys, color=color, marker=marker, linestyle=ls, linewidth=1.5, markersize=4.4, label=label, zorder=4)
        ax1.fill_between(gx, ylo, yhi, color=color, alpha=0.14, zorder=2)
    ax1.set_xticks(gx)
    ax1.set_xticklabels([f"{g:.2f}" for g in gammas])
    ax1.set_xlabel(r"Tightness $\gamma$")
    ax1.set_ylabel(r"Route ratio $\rho_K$")
    ax1.set_title("(a) Budget Sweep (48 Forests)", pad=62)
    qk.style_axes(ax1, grid="major")
    ax1.set_ylim(0.76, 1.04)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=True, fontsize=6.4, columnspacing=0.45, labelspacing=0.45, borderpad=0.26)

    # Panel (b): Topology & Municipal Feeder Benchmarks (Boxplot + all 120 forests)
    fams = [
        ("recursive", "Rec."),
        ("caterpillar", "Pipe."),
        ("hub_spoke", "Hub"),
        ("heavy_tail", "Heavy"),
        ("municipal_feeder", "Munic."),
    ]
    fx = np.arange(len(fams))
    for i, (key, _) in enumerate(fams):
        sub = dft[dft["family"] == key]
        if len(sub) != 24:
            raise ValueError(f"Expected 24 forests for family {key}, got {len(sub)}")
        cc_vals = sub["CC_gapLB"].to_numpy() * 100.0
        sf_vals = sub["SFM_gapLB"].to_numpy() * 100.0
        _draw_box_plus_raw(ax2, i - 0.17, cc_vals, OI["grey"], width=0.28, seed=300 + i, marker="s")
        _draw_box_plus_raw(ax2, i + 0.17, sf_vals, OI["blue"], width=0.28, seed=400 + i, marker="o")

    ax2.plot([], [], color=OI["grey"], marker="s", linestyle="-", linewidth=3.0, alpha=0.5, label="CC-PDFS")
    ax2.plot([], [], color=OI["blue"], marker="o", linestyle="-", linewidth=3.0, alpha=0.5, label="SFM-IDFS")
    ax2.set_xlim(-0.58, 4.58)
    ax2.set_xticks(fx)
    ax2.set_xticklabels([lbl for _, lbl in fams], fontsize=7.2)
    ax2.set_xlabel("Positive-portal family (24 each)")
    ax2.set_ylabel(r"Gap to certified $K_{\mathrm{LB}}$ (%)")
    ax2.set_title(r"(b) Topology $\mathrm{Gap}_{\mathrm{LB}}$ (120 Forests)", pad=62)
    qk.style_axes(ax2, grid="")
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=True, fontsize=6.9, borderpad=0.28)

    # Panel (c): Empirical CDF (ECDF) of Route Ratio rho_K across Block 6 (120 forests) & Block 4 (96 forests)
    for label, vals, col, ls in [
        ("SFM (Topo 120)", np.sort(dft["SFM_rhoK"].to_numpy()), OI["blue"], "-"),
        ("SFM (Abl. 96)", np.sort(dfa["SFM_rhoK"].to_numpy()), OI["green"], "-."),
        ("B-IDFS (Topo 120)", np.sort(dft["BI_rhoK"].to_numpy()), OI["orange"], ":"),
        ("CC-RePack (120)", np.sort(dft["CCRePack_rhoK"].to_numpy()), OI["grey"], "--"),
    ]:
        y_ecdf = np.arange(1, len(vals) + 1) / float(len(vals))
        ax3.step(vals, y_ecdf, where="post", color=col, linestyle=ls, linewidth=1.6, label=label)

    ax3.axvline(1.0, color=OI["black"], linestyle=":", linewidth=0.9, alpha=0.7)
    ax3.set_xlim(0.76, 1.08)
    ax3.set_ylim(0.0, 1.03)
    ax3.set_xlabel(r"Route ratio $\rho_K$ ($<1$ better)")
    ax3.set_ylabel("Empirical CDF")
    ax3.set_title(r"(c) $\rho_K$ ECDF (Blocks 4 & 6)", fontsize=8.8, pad=62)
    qk.style_axes(ax3, grid="major")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=1, frameon=True, fontsize=6.5, labelspacing=0.38, borderpad=0.24)

    export_fig(fig, "fig5_budget_and_topology", "fig5.pdf")


def make_fig6_adversarial_and_lambda() -> None:
    qk.apply_style("elsevier_cassc", base_font=8.8, title_font=9.2, tick_font=8.2, legend_font=7.4)
    f2 = _require_csv("adversarial_factor_two.csv", ["N", "theory_bound", "ratio_old", "ratio_sfm"])
    lam_df = _require_csv("lambda_decision_demo.csv", ["lambda", "rel_saving_SFM_vs_CC_pct", "rel_saving_SFM_vs_BI_pct"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(CASSC_WIDTH, 3.25))

    N = f2["N"].to_numpy()
    ax1.plot(N, f2["theory_bound"].to_numpy(), color=OI["black"], linestyle="--", linewidth=1.3, label=r"Bound $2 - 2/N$", zorder=3)
    ax1.plot(N[::5], f2["ratio_old"].to_numpy()[::5], color=OI["orange"], marker="s", markersize=4.6,
             linestyle="none", label="CC-PDFS / CB / B-IDFS", zorder=4)
    ax1.plot(N, f2["ratio_sfm"].to_numpy(), color=OI["blue"], linewidth=1.9, label="SFM-IDFS (= opt.)", zorder=4)
    ax1.set_xlabel(r"Parameter $N$", labelpad=6)
    ax1.set_ylabel(r"Route ratio $K / K^{\star}$")
    ax1.set_ylim(0.90, 2.10)
    ax1.set_title("(a) Factor-Two Separation", pad=7)
    qk.style_axes(ax1, grid="major")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.4)

    lams = np.linspace(0, 22, 45)
    for delta, col, ls, mk in [(0, OI["blue"], "-", "o"), (3, OI["green"], "--", "s"), (6, OI["orange"], "-.", "^")]:
        net_saving = lams - (4.0 + 2.0 * delta)
        ax2.plot(lams, net_saving, color=col, linestyle=ls, linewidth=1.7, label=rf"$\delta={delta}$ ($\lambda^\star={4+2*delta}$)")
        ax2.scatter([4.0 + 2.0 * delta], [0.0], color=col, marker=mk, s=34, zorder=5, edgecolor="white", linewidth=0.5)
    ax2.axhline(0.0, color=OI["slate"], linestyle=":", linewidth=1.0)
    ax2.set_xlabel(r"Route overhead $\lambda$")
    ax2.set_ylabel(r"Net saving $(J^{\mathrm{ref}}_\lambda - J^{\mathrm{SFM}}_\lambda)/m$")
    ax2.set_title(r"(b) Portal Threshold $\lambda^\star = 4+2\delta$", pad=7)
    qk.style_axes(ax2, grid="major")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.4)

    ax3.plot(lam_df["lambda"].to_numpy(), lam_df["rel_saving_SFM_vs_CC_pct"].to_numpy(),
             color=OI["blue"], linewidth=1.9, label="SFM vs. CC-PDFS")
    ax3.plot(lam_df["lambda"].to_numpy(), lam_df["rel_saving_SFM_vs_BI_pct"].to_numpy(),
             color=OI["green"], linestyle="--", linewidth=1.8, label="SFM vs. B-IDFS")
    ax3.axhline(0.0, color=OI["slate"], linestyle=":", linewidth=1.0)
    ax3.set_xlabel(r"Per-route launch overhead $\lambda$")
    ax3.set_ylabel(r"Mean $J_\lambda$ saving (%)")
    ax3.set_title("(c) Municipal Feeder Rule", pad=7)
    qk.style_axes(ax3, grid="major")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1, frameon=True, fontsize=7.4)

    fig.subplots_adjust(bottom=0.39, top=0.90, left=0.09, right=0.975, wspace=0.44)
    export_fig(fig, "fig6_adversarial_and_lambda", "fig6.pdf")


def make_fig7_scalability() -> None:
    qk.apply_style("elsevier_cassc", base_font=9.5, title_font=10.0, tick_font=8.6, legend_font=8.0)
    df = _require_csv("scalability_large.csv", ["n_comp", "total_vertices", "LB_t", "BI_t", "CC_t", "SFM_t", "CC_gapLB", "BI_gapLB", "SFM_gapLB"])
    if len(df) != 60:
        raise ValueError(f"Expected 60 forests in scalability_large.csv, got {len(df)}")
    ns = sorted(df["n_comp"].unique())
    xs = np.arange(len(ns))
    v_labels = [f"{n}\n(~{int(np.floor(df[df['n_comp']==n]['total_vertices'].mean() + 0.5))} V)" for n in ns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CASSC_WIDTH, 3.55))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.88, bottom=0.31, wspace=0.28)
    rng = np.random.default_rng(77)

    t_series = [
        ("DFF Lower Bound", "LB_t", OI["purple"], "v", ":"),
        ("Bicriteria B-IDFS", "BI_t", OI["green"], "D", "-."),
        ("Best-order CC-PDFS", "CC_t", OI["orange"], "s", "--"),
        ("SFM-IDFS (Full)", "SFM_t", OI["blue"], "o", "-"),
    ]
    for label, col, color, mk, ls in t_series:
        ys, ylo, yhi = [], [], []
        for idx_n, n in enumerate(ns):
            vals = df[df["n_comp"] == n][col].to_numpy()
            ax1.scatter(np.full(len(vals), idx_n) + rng.uniform(-0.10, 0.10, len(vals)),
                        vals, color=color, marker=mk, s=9, alpha=0.30, edgecolors="none", zorder=2)
            m, lo, hi = boot_ci95(vals)
            ys.append(m); ylo.append(max(1e-5, lo)); yhi.append(hi)
        ax1.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.8, label=label, zorder=4)
        ax1.fill_between(xs, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(v_labels, fontsize=8.2)
    ax1.set_xlabel("Components $n$ (mean total vertices)")
    ax1.set_ylabel("Planning runtime (s, log scale)")
    ax1.set_title("(a) Runtime Scaling up to $n=64$ Sectors", pad=8)
    qk.style_axes(ax1, grid="major")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True, fontsize=7.6)

    g_series = [
        ("Best-order CC-PDFS", "CC_gapLB", OI["orange"], "s", "--"),
        ("Bicriteria B-IDFS", "BI_gapLB", OI["green"], "D", "-."),
        ("SFM-IDFS (Full)", "SFM_gapLB", OI["blue"], "o", "-"),
    ]
    for label, col, color, mk, ls in g_series:
        ys, ylo, yhi = [], [], []
        for idx_n, n in enumerate(ns):
            vals = df[df["n_comp"] == n][col].to_numpy() * 100.0
            ax2.scatter(np.full(len(vals), idx_n) + rng.uniform(-0.10, 0.10, len(vals)),
                        vals, color=color, marker=mk, s=9, alpha=0.30, edgecolors="none", zorder=2)
            m, lo, hi = boot_ci95(vals)
            ys.append(m); ylo.append(max(0.0, lo)); yhi.append(hi)
        ax2.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.8, label=label, zorder=4)
        ax2.fill_between(xs, ylo, yhi, color=color, alpha=0.14, zorder=2)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(v_labels, fontsize=8.2)
    ax2.set_xlabel("Components $n$ (mean total vertices)")
    ax2.set_ylabel(r"Certified gap to $K_{\mathrm{LB}}$ (%)")
    ax2.set_title("(b) Certified Optimality Gap (60 Forests)", pad=8)
    qk.style_axes(ax2, grid="major")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True, fontsize=7.6)

    export_fig(fig, "fig7_scalability_large", "fig7.pdf")


def main() -> None:
    make_fig3_exact_mip_and_pop()
    make_fig4_controlled_ablation()
    make_fig5_budget_and_topology()
    make_fig6_adversarial_and_lambda()
    make_fig7_scalability()
    print("All 5 P15 pure-vector figures generated cleanly at 6.48 in.")


if __name__ == "__main__":
    main()
