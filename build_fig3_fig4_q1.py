#!/usr/bin/env python3
"""Q1 Pure-Vector Figure Generator for Paper #15 (Fig 3 & Fig 4, exact 6.48 in cas-sc width).

Enforces OUTSIDE-only legends (zero curve/CI overlap) and dynamic CSV-derived labels.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
COMP_DIR = ROOT / "figures" / "compiled"
PAPER_DIR = ROOT / "paper"
OVERLEAF_DIR = ROOT.parents[1] / "OVERLEAF_FINAL_26_STRICT_Q1" / ROOT.name

CASSC_W = 6.48

OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "ink": "#1E293B",
    "slate": "#64748B",
}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 6.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", color="#E2E8F0", linewidth=0.5, zorder=0)
    ax.tick_params(direction="out", length=2.8, pad=2.2)


def sync_pdf(src: Path, name: str) -> None:
    for dst in [PAPER_DIR / name, OVERLEAF_DIR / name]:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def build_fig3() -> Path:
    df_mip = pd.read_csv(RES_DIR / "mip_primal_dual_trace.csv")
    df_ex = pd.read_csv(RES_DIR / "exact_mip_benchmark.csv")
    if df_mip.empty or len(df_ex) != 84:
        raise RuntimeError(f"Unexpected P15 MIP counts: trace={len(df_mip)}, exact={len(df_ex)}")

    fig = plt.figure(figsize=(CASSC_W, 5.05))
    gs = GridSpec(
        2, 2, figure=fig, height_ratios=[1.05, 1.0],
        left=0.095, right=0.985, top=0.88, bottom=0.095,
        hspace=0.62, wspace=0.27,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    for ax in (ax_a, ax_b, ax_c):
        style_axes(ax)

    # Panel (a): Normalized HiGHS Primal UB & Dual LB over solver time
    p1 = df_mip[(df_mip["pass_idx"] == 1) & (df_mip["mip_prec_K"] > 0)].copy()
    p1["norm_ub"] = p1["best_sol"] / p1["mip_prec_K"]
    p1["norm_lb"] = p1["best_bound"] / p1["mip_prec_K"]
    for (_, _, _), grp in p1.groupby(["topology", "n_comp", "seed"]):
        g = grp.sort_values("time_sec")
        ax_a.step(g["time_sec"].to_numpy(), g["norm_lb"].to_numpy(), where="post", color=OKABE["blue"], lw=0.65, alpha=0.28, zorder=2)
        valid_ub = g.dropna(subset=["norm_ub"])
        if not valid_ub.empty:
            ax_a.step(valid_ub["time_sec"].to_numpy(), valid_ub["norm_ub"].to_numpy(), where="post", color=OKABE["vermillion"], lw=0.65, alpha=0.28, zorder=2)

    t_grid = np.array([0.05, 0.15, 0.3, 0.6, 1.2, 2.5, 5.0, 8.0, 12.0])
    med_lb, med_ub = [], []
    for tg in t_grid:
        lbs_t, ubs_t = [], []
        for (_, _, _), grp in p1.groupby(["topology", "n_comp", "seed"]):
            g = grp[grp["time_sec"] <= tg].sort_values("time_sec")
            if g.empty:
                g = grp.sort_values("time_sec").iloc[:1]
            lbs_t.append(float(g["norm_lb"].iloc[-1]))
            v_ub = g["norm_ub"].dropna()
            if not v_ub.empty:
                ubs_t.append(float(v_ub.iloc[-1]))
        med_lb.append(float(np.median(lbs_t)))
        med_ub.append(float(np.median(ubs_t)) if ubs_t else 1.0)

    ax_a.step(t_grid, med_ub, where="post", color=OKABE["vermillion"], lw=1.75, label="Median UB ($K/K_{\\mathrm{end}}$)", zorder=4)
    ax_a.step(t_grid, med_lb, where="post", color=OKABE["blue"], lw=1.75, label="Median LB ($\\mathrm{LB}/K_{\\mathrm{end}}$)", zorder=4)
    ax_a.axhline(1.0, color=OKABE["ink"], lw=0.85, ls=":", zorder=2)
    ax_a.set_xlim(0.0, 12.2)
    ax_a.set_ylim(0.76, 1.20)
    ax_a.set_xlabel("HiGHS Pass-1 wall-clock time (s)")
    ax_a.set_ylabel("Normalized route bound")
    ax_a.set_title("(a) Live HiGHS primal-dual convergence", loc="left", pad=24, fontweight="bold")
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4,
    )

    # Panel (b): Relative MIP gap (%) trajectory
    for st_val, col, ls, lab in [
        ("OPTIMAL", OKABE["green"], "-", "OPTIMAL ($n=15$)"),
        ("TIME_LIMIT", OKABE["orange"], "--", "TIME_LIMIT ($n=9$)"),
    ]:
        sub_s = p1[p1["expected_status"] == st_val].copy()
        for (_, _, _), grp in sub_s.groupby(["topology", "n_comp", "seed"]):
            gv = grp.dropna(subset=["gap_pct"]).sort_values("time_sec")
            if not gv.empty:
                ax_b.step(gv["time_sec"].to_numpy(), gv["gap_pct"].to_numpy(), where="post", color=col, lw=0.75, alpha=0.35, zorder=2)
        med_g = []
        for tg in t_grid:
            vals_g = []
            for (_, _, _), grp in sub_s.groupby(["topology", "n_comp", "seed"]):
                g = grp[grp["time_sec"] <= tg].dropna(subset=["gap_pct"]).sort_values("time_sec")
                if not g.empty:
                    vals_g.append(float(g["gap_pct"].iloc[-1]))
            med_g.append(float(np.median(vals_g)) if vals_g else 0.0)
        ax_b.step(t_grid, med_g, where="post", color=col, ls=ls, lw=1.75, label=lab, zorder=4)

    ax_b.set_xlim(0.0, 12.2)
    ax_b.set_ylim(-0.6, 20.0)
    ax_b.set_xlabel("HiGHS solver wall-clock time (s)")
    ax_b.set_ylabel("Relative MIP gap (%)")
    ax_b.set_title("(b) Optimality gap decay over solve time", loc="left", pad=24, fontweight="bold")
    ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4,
    )

    # Panel (c): Exact 84-instance SFM vs MIP gap ECDF
    sfm_exact_pct = 100.0 * float(np.mean(df_ex["gapK_SFM"].to_numpy(dtype=float) == 0.0))
    for col_name, col, ls, lab in [
        ("gapK_SFM", OKABE["blue"], "-", f"SFM-IDFS ({sfm_exact_pct:.1f}% exact)"),
        ("gapK_RePack", OKABE["green"], "--", "CC-RePack"),
        ("gapK_BI", OKABE["sky"], "-.", "Bicriteria-IDFS"),
        ("gapK_CC", OKABE["vermillion"], ":", "Component-CC"),
    ]:
        vals = np.sort(100.0 * df_ex[col_name].to_numpy(dtype=float))
        ys = np.arange(1, len(vals) + 1) / float(len(vals))
        ax_c.step(vals, ys, where="post", color=col, ls=ls, lw=1.55, label=lab, zorder=3)

    ax_c.axvline(0.0, color=OKABE["ink"], lw=0.85, ls=":", zorder=2)
    ax_c.set_xlim(-2.0, 62.0)
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xlabel("Relative route-count gap $(K - K_{\\mathrm{MIP}})/K_{\\mathrm{MIP}}$ (%) across 84 exact benchmarks")
    ax_c.set_ylabel("Empirical CDF (84 cases)")
    ax_c.set_title("(c) Exact 84-instance optimality gap distribution across small & medium benchmarks", loc="left", pad=22, fontweight="bold")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.7,
    )

    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = COMP_DIR / "fig3.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    sync_pdf(out_pdf, "fig3.pdf")
    return out_pdf


def build_fig4() -> Path:
    df_st = pd.read_csv(RES_DIR / "sfm_split_step_trace.csv")
    df_ab = pd.read_csv(RES_DIR / "ablation_controlled.csv")
    if len(df_ab) != 96 or df_st.empty:
        raise RuntimeError(f"Unexpected P15 ablation counts: st={len(df_st)}, ab={len(df_ab)}")

    fig = plt.figure(figsize=(CASSC_W, 5.15))
    gs = GridSpec(
        2, 2, figure=fig, height_ratios=[1.05, 1.0],
        left=0.095, right=0.985, top=0.825, bottom=0.095,
        hspace=0.58, wspace=0.27,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    for ax in (ax_a, ax_b, ax_c):
        style_axes(ax)

    # Panel (a): Ordered 96-forest trajectory
    bounds = [0.5, 24.5, 48.5, 72.5, 96.5]
    n_labs = ["$n_{\\mathrm{comp}}=4$", "$n_{\\mathrm{comp}}=8$", "$n_{\\mathrm{comp}}=16$", "$n_{\\mathrm{comp}}=32$"]
    for idx_b, b_lab in enumerate(n_labs):
        if idx_b % 2 == 1:
            ax_a.axvspan(bounds[idx_b], bounds[idx_b + 1], color="#F8FAFC", zorder=0)
        if idx_b > 0:
            ax_a.axvline(bounds[idx_b], color="#CBD5E1", lw=0.8, ls="--", zorder=1)
        ax_a.text(0.5 * (bounds[idx_b] + bounds[idx_b + 1]), 1.02, b_lab, transform=ax_a.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OKABE["ink"])

    ax_a.axhline(1.0, color=OKABE["slate"], lw=1.1, ls=":", label="CC baseline (1.000)", zorder=2)
    for m_name, col, ls, base_lab in [
        ("Ind", OKABE["vermillion"], ":", "Independent"),
        ("CCRePack", OKABE["orange"], "-.", "CC-RePack"),
        ("BI", OKABE["green"], "--", "Bicriteria"),
        ("SFM_Full", OKABE["blue"], "-", "SFM-Full"),
    ]:
        sub = df_st[df_st["method"] == m_name].sort_values("forest_idx")
        xs = sub["forest_idx"].to_numpy(dtype=float)
        ys = sub["rho_K"].to_numpy(dtype=float)
        roll = pd.Series(ys).rolling(window=10, min_periods=1, center=True).median().to_numpy()
        ax_a.plot(xs, ys, color=col, lw=0.55, alpha=0.25, zorder=2)
        ax_a.plot(xs, roll, color=col, lw=1.6, ls=ls, label=f"{base_lab} ({float(np.mean(ys)):.3f})", zorder=4)

    ax_a.set_xlim(1, 96)
    ax_a.set_ylim(0.75, 1.24)
    ax_a.set_xticks([1, 24, 48, 72, 96])
    ax_a.set_xlabel("Ordered benchmark forest index ($1\\ldots 96$ across zero & positive portals)")
    ax_a.set_ylabel(r"Route ratio $\rho_K = K / K_{\mathrm{CC}}$")
    ax_a.set_title("(a) Per-forest route ratio trajectory & 10-forest rolling median", loc="left", pad=15, fontweight="bold")

    # Shared figure legend cleanly OUTSIDE above Panel (a) (covers both Panel a and Panel b!)
    h_a, l_a = ax_a.get_legend_handles_labels()
    fig.legend(
        h_a, l_a, loc="upper center", bbox_to_anchor=(0.54, 0.992),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.8, handlelength=1.4, columnspacing=0.8,
    )

    # Panel (b): Cumulative running convergence + 95% bootstrap CI funnel across 96 forests (uses shared top legend)
    rng_b = np.random.default_rng(202615)
    f_xs = np.arange(1, 97)
    ax_b.axhline(1.0, color=OKABE["slate"], lw=0.9, ls=":", zorder=2)
    for m_name, col, ls in [
        ("Ind", OKABE["vermillion"], ":"),
        ("CCRePack", OKABE["orange"], "-."),
        ("BI", OKABE["green"], "--"),
        ("SFM_Full", OKABE["blue"], "-"),
    ]:
        vals = df_st[df_st["method"] == m_name].sort_values("forest_idx")["rho_K"].to_numpy(dtype=float)
        cum_m = np.cumsum(vals) / f_xs
        grid = np.unique(np.concatenate([np.arange(1, 16), np.arange(16, 97, 4), [96]]))
        lo_g, hi_g = [], []
        for gi in grid:
            sl = vals[:gi]
            if gi == 1:
                lo_g.append(float(sl[0])); hi_g.append(float(sl[0]))
            else:
                bs = rng_b.choice(sl, size=(500, gi), replace=True).mean(axis=1)
                lo_g.append(float(np.percentile(bs, 2.5)))
                hi_g.append(float(np.percentile(bs, 97.5)))
        ax_b.fill_between(grid, lo_g, hi_g, color=col, alpha=0.14, zorder=1)
        ax_b.plot(f_xs, cum_m, color=col, ls=ls, lw=1.55, zorder=3)

    ax_b.set_xlim(1, 96)
    ax_b.set_ylim(0.84, 1.18)
    ax_b.set_xlabel("Cumulative paired forests ($b = 1\\ldots 96$)")
    ax_b.set_ylabel(r"Cumulative mean $\rho_K$ (95% CI)")
    ax_b.set_title("(b) Cumulative route-ratio convergence", loc="left", pad=22, fontweight="bold")

    # Panel (c): Step-wise operator reduction trajectory with OUTSIDE legend
    step_labels = ["Ind", "CC", "RePack", "BI", "RootSpl", "NoMrg", "SFM"]
    step_idxs = np.arange(7)
    for pmode, col, ls, lab in [
        ("zero", OKABE["blue"], "-", "Zero portal ($n=48$)"),
        ("positive", OKABE["vermillion"], "--", "Positive portal ($n=48$)"),
    ]:
        sub_p = df_st[df_st["portal_mode"] == pmode]
        g = sub_p.groupby("step_idx")["gap_LB"]
        med = 100.0 * g.median().to_numpy()
        q25 = 100.0 * g.quantile(0.25).to_numpy()
        q75 = 100.0 * g.quantile(0.75).to_numpy()
        ax_c.fill_between(step_idxs, q25, q75, color=col, alpha=0.14, zorder=1)
        ax_c.plot(step_idxs, med, marker="o", ms=3.8, color=col, ls=ls, lw=1.6, label=lab, zorder=3)

    ax_c.set_xticks(step_idxs)
    ax_c.set_xticklabels(step_labels, fontsize=7.4)
    ax_c.set_xlabel("Successive operator ablation stage")
    ax_c.set_ylabel("DFF lower-bound gap (%)")
    ax_c.set_title("(c) Operator-by-operator gap reduction", loc="left", pad=22, fontweight="bold")
    ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.14),
        ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8,
    )

    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = COMP_DIR / "fig4.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    sync_pdf(out_pdf, "fig4.pdf")
    return out_pdf


def main() -> None:
    configure_style()
    p3 = build_fig3()
    p4 = build_fig4()
    print(f"Regenerated P15 {p3.name} & {p4.name} with outside legends & dynamic labels")


if __name__ == "__main__":
    main()
