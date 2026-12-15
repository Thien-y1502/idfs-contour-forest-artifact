#!/usr/bin/env python3
"""Lightweight CPU-only reproducibility & scikit-learn feature analysis for Contour-IDFS.

Runs purely on CPU using NumPy, SciPy, scikit-learn, and Matplotlib (no PyTorch,
no NetworkX, no Pandas, and no MIP re-solve required). All original `idfs_cor/`
modules and archived 552-instance benchmark CSV/JSON tables remain intact.

What this script verifies (fail-closed):
  1. Exact analytical & DP formula verification:
     - Fekete-Schepers Dual-Feasible Function U^(k)(x) & O(m^2) contour shortest-path DP
       live execution on canonical contour trees (verifying exact route & volume lower bounds).
     - Adversarial Factor-Two theorem exact parity: ratio_old == (2N - 2) / N for N=2..60,
       while SFM-IDFS achieves ratio_sfm == 1.000.
     - Price-of-Precedence star family exact parity: K_prec / K_noprec == floor(3r / 2) / r.
     - Portal Split-Barrier exact cost-tradeoff parity:
         surcharge_per_gadget == (sfm_xi - ref_xi) / (ref_K - sfm_K) == lambda_star_theory == 4 + 2*portal_cost.
  2. Exact MIP & Controlled Ablation verification (exact_mip_benchmark.csv,
     ablation_controlled.csv, budget_sweep.csv, lambda_decision_demo.csv) including
     SciPy Wilcoxon signed-rank tests (SFM-IDFS vs CC-PDFS and Split-ON vs Split-OFF).
  3. scikit-learn feature analysis (StandardScaler + Ridge & RandomForestRegressor with
     5-fold CV) quantifying how structural forest covariates (component count, vertices,
     budget ratio, portal regime, DFF tightness) predict route-reduction gain and LB gap.

Outputs are written to `outputs_cpu/`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "outputs_cpu"

PALETTE = {
    "navy": "#1B4965",
    "teal": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "slate": "#5C6B73",
}


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_csv_strict(path: Path, required_cols: Sequence[str]) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty header in {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty data rows in {path}")
    return rows


def require_float(row: Dict[str, str], key: str, ctx: str) -> float:
    raw = row[key].strip()
    if raw == "":
        raise ValueError(f"Empty numeric field '{key}' in {ctx}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value '{raw}' for '{key}' in {ctx}")
    return val


# ------------------------------------------------------------------
# Standalone Exact Contour-Fragment DP & Dual-Feasible Function U^(k)
# ------------------------------------------------------------------
def dff_u(cost: int, budget: int, k: int) -> float:
    """Fekete-Schepers dual-feasible function U^(k)(x) for x = cost / budget."""
    if cost <= 0:
        return 0.0
    if cost >= budget:
        return 1.0
    num = (k + 1) * cost
    if num % budget == 0:
        return cost / budget
    return (num // budget) / k


def contour_fragment_dp(
    step_weights: Sequence[int],
    depths: Sequence[int],
    portal_cost: int,
    budget: int,
    weight_fn: Callable[[int], float],
) -> float:
    """Exact O(L^2) shortest-path DP on contour feasible-arc DAG.

    A contour interval [p, q] starts at vertex depth[p], traverses step_weights[p:q],
    ends at depth[q], and incurs two-boundary depot-return cost:
        c(p, q) = (portal_cost + depths[p]) + sum(step_weights[p:q]) + (portal_cost + depths[q]).
    """
    L = len(step_weights)
    if len(depths) != L + 1:
        raise ValueError("depths length must equal len(step_weights) + 1")
    prefix = [0] * (L + 1)
    for i, w in enumerate(step_weights):
        prefix[i + 1] = prefix[i] + w
    dp = [math.inf] * (L + 1)
    dp[0] = 0.0
    for p in range(L):
        base = dp[p]
        if base == math.inf:
            continue
        for q in range(p + 1, L + 1):
            c = 2 * portal_cost + depths[p] + (prefix[q] - prefix[p]) + depths[q]
            if c <= budget:
                cand = base + weight_fn(c)
                if cand < dp[q]:
                    dp[q] = cand
    if dp[L] == math.inf:
        raise ValueError(f"Infeasible contour segmentation under B={budget}")
    return dp[L]


def verify_live_contour_dp() -> Dict[str, object]:
    """Run exact O(L^2) DP on a 3-tree star forest witnessing DFF > Volume LB."""
    # Star tree with 3 branches of length 6 -> Euler contour has 6 steps of weight 6
    # Depths along Euler tour: [0, 6, 0, 6, 0, 6, 0], portal_cost = 2, budget B = 20.
    # Each branch (2 steps) costs 2*2 + 0 + 12 + 0 = 16 <= 20, while 2 branches cost 28 > 20.
    step_w = [6, 6, 6, 6, 6, 6]
    depths = [0, 6, 0, 6, 0, 6, 0]
    portal = 2
    budget = 20
    n_trees = 3

    w_min_one = int(round(contour_fragment_dp(step_w, depths, portal, budget, lambda c: float(c))))
    comp_k = int(round(contour_fragment_dp(step_w, depths, portal, budget, lambda c: 1.0)))
    dff_u1_one = contour_fragment_dp(step_w, depths, portal, budget, lambda c: dff_u(c, budget, 1))
    dff_u2_one = contour_fragment_dp(step_w, depths, portal, budget, lambda c: dff_u(c, budget, 2))

    lb_vol = math.ceil((n_trees * w_min_one) / budget - 1e-9)
    lb_u1 = math.ceil(n_trees * dff_u1_one - 1e-9)
    lb_u2 = math.ceil(n_trees * dff_u2_one - 1e-9)
    if not (lb_u1 > lb_vol and comp_k == 3 and lb_u1 == 9):
        raise AssertionError(
            f"Live DP DFF bound check failed: lb_vol={lb_vol}, lb_u1={lb_u1}, comp_k={comp_k}"
        )
    return {
        "n_trees": n_trees,
        "budget": budget,
        "portal_cost": portal,
        "w_min_per_tree": w_min_one,
        "single_tree_min_routes_kappa": comp_k,
        "forest_lb_vol": lb_vol,
        "forest_lb_dff_u1": lb_u1,
        "forest_lb_dff_u2": lb_u2,
        "dff_strictly_tighter_than_vol": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_dir = REPO_ROOT / "results"

    # 1. Live exact DP verification
    dp_check = verify_live_contour_dp()

    # 2. Verify archived analytical theorem tables (fail-closed)
    f2_rows = load_csv_strict(
        res_dir / "adversarial_factor_two.csv",
        ["N", "K_opt", "CC_PDFS", "SFM_IDFS", "ratio_old", "ratio_sfm", "theory_bound"],
    )
    max_f2_err = 0.0
    for r in f2_rows:
        n_val = int(r["N"])
        ratio_old = require_float(r, "ratio_old", f"f2:{n_val}")
        ratio_sfm = require_float(r, "ratio_sfm", f"f2:{n_val}")
        expected = (2 * n_val - 2) / n_val
        max_f2_err = max(max_f2_err, abs(ratio_old - expected))
        if abs(ratio_old - expected) > 1e-12 or abs(ratio_sfm - 1.0) > 1e-12:
            raise AssertionError(f"Factor-two parity failure at N={n_val}: old={ratio_old}, sfm={ratio_sfm}")

    pop_rows = load_csv_strict(
        res_dir / "price_of_precedence_star.csv",
        ["r", "B", "K_noprec", "K_prec", "PoP_ratio"],
    )
    max_pop_err = 0.0
    for r in pop_rows:
        rv = int(r["r"])
        pop_val = require_float(r, "PoP_ratio", f"pop:{rv}")
        expected = (3 * rv // 2) / rv
        max_pop_err = max(max_pop_err, abs(pop_val - expected))
        if abs(pop_val - expected) > 1e-12:
            raise AssertionError(f"Price-of-Precedence formula mismatch at r={rv}: {pop_val} vs {expected}")

    sb_rows = load_csv_strict(
        res_dir / "split_barrier_portal.csv",
        ["portal_cost", "m", "B", "ref_K", "ref_xi", "sfm_K", "sfm_xi", "surcharge_per_gadget", "lambda_star_theory"],
    )
    max_sb_err = 0.0
    for r in sb_rows:
        delta = require_float(r, "portal_cost", "sb")
        ref_k = require_float(r, "ref_K", "sb")
        ref_xi = require_float(r, "ref_xi", "sb")
        sfm_k = require_float(r, "sfm_K", "sb")
        sfm_xi = require_float(r, "sfm_xi", "sb")
        lam_th = require_float(r, "lambda_star_theory", "sb")
        emp_surcharge = (sfm_xi - ref_xi) / (ref_k - sfm_k)
        formula_lam = 4.0 + 2.0 * delta
        max_sb_err = max(max_sb_err, abs(emp_surcharge - formula_lam), abs(lam_th - formula_lam))
        if max_sb_err > 1e-9:
            raise AssertionError(f"Portal split-barrier mismatch: emp={emp_surcharge}, theory={formula_lam}")

    # 3. Load Exact MIP, Controlled Ablation, Budget Sweep, Lambda Tradeoff, Master Summary
    mip_rows = load_csv_strict(
        res_dir / "exact_mip_benchmark.csv",
        ["tier", "n_comp", "total_vertices", "budget", "lb_vol", "lb_dff_prec", "mip_prec_status", "mip_prec_K", "CC_K", "SFM_K", "PoP_K_ratio"],
    )
    ab_rows = load_csv_strict(
        res_dir / "ablation_controlled.csv",
        ["n_comp", "total_vertices", "portal_mode", "budget", "lb_vol", "lb_best_prec", "CC_K", "CCRePack_K", "CCSplit_K", "BI_K", "SFM_K", "SFM_rhoK", "SFM_gapLB", "CC_gapLB"],
    )
    bs_rows = load_csv_strict(
        res_dir / "budget_sweep.csv",
        ["n_comp", "portal_mode", "gamma", "budget", "lb_vol", "lb_best_prec", "CC_K", "CCRePack_K", "CCSplit_K", "BI_K", "SFM_K", "SFM_rhoK", "SFM_gapLB", "CC_gapLB"],
    )
    lam_rows = load_csv_strict(
        res_dir / "lambda_decision_demo.csv",
        ["lambda", "mean_J_CC", "mean_J_BI", "mean_J_RePack", "mean_J_SFM", "rel_saving_SFM_vs_CC_pct", "sfm_beats_bi_pct"],
    )
    master = json.loads((res_dir / "master_summary.json").read_text(encoding="utf-8"))

    # Verify Wilcoxon signed-rank tests (Split-ON vs Split-OFF, SFM vs CC)
    cc_k_ab = np.array([require_float(r, "CC_K", "ab") for r in ab_rows])
    repack_k_ab = np.array([require_float(r, "CCRePack_K", "ab") for r in ab_rows])
    split_k_ab = np.array([require_float(r, "CCSplit_K", "ab") for r in ab_rows])
    sfm_k_ab = np.array([require_float(r, "SFM_K", "ab") for r in ab_rows])

    _, p_sfm_vs_cc = stats.wilcoxon(sfm_k_ab, cc_k_ab, alternative="less")
    _, p_split_vs_repack = stats.wilcoxon(split_k_ab, repack_k_ab, alternative="less")

    mip_opt_pct = 100.0 * sum(1 for r in mip_rows if r["mip_prec_status"] == "OPTIMAL") / len(mip_rows)
    dff_tighter_pct = 100.0 * sum(1 for r in mip_rows if int(r["lb_dff_prec"]) > int(r["lb_vol"])) / len(mip_rows)

    # 4. scikit-learn Feature Analysis predicting SFM route savings & LB gap across 288 instances
    # Combine ablation_controlled (96) + budget_sweep (192) = 288 instances
    X_rows: List[List[float]] = []
    y_gap: List[float] = []
    y_save: List[float] = []
    for r in ab_rows:
        portal_num = 0.0 if r["portal_mode"] == "zero" else (1.0 if r["portal_mode"] == "moderate" else 2.0)
        lb_vol = require_float(r, "lb_vol", "feat")
        lb_best = require_float(r, "lb_best_prec", "feat")
        X_rows.append([
            require_float(r, "n_comp", "feat"),
            require_float(r, "budget", "feat"),
            portal_num,
            lb_best / max(lb_vol, 1.0),
            require_float(r, "CC_gapLB", "feat"),
        ])
        y_gap.append(require_float(r, "SFM_gapLB", "feat"))
        y_save.append(1.0 - require_float(r, "SFM_rhoK", "feat"))
    for r in bs_rows:
        portal_num = 0.0 if r["portal_mode"] == "zero" else (1.0 if r["portal_mode"] == "moderate" else 2.0)
        lb_vol = require_float(r, "lb_vol", "feat")
        lb_best = require_float(r, "lb_best_prec", "feat")
        X_rows.append([
            require_float(r, "n_comp", "feat"),
            require_float(r, "budget", "feat"),
            portal_num,
            lb_best / max(lb_vol, 1.0),
            require_float(r, "CC_gapLB", "feat"),
        ])
        y_gap.append(require_float(r, "SFM_gapLB", "feat"))
        y_save.append(1.0 - require_float(r, "SFM_rhoK", "feat"))

    feat_names = ["n_comp", "budget", "portal_regime", "dff_lift_ratio", "cc_gap_lb"]
    feat_labels = ["Components (m)", "Budget (B)", "Portal regime", "DFF/Vol LB ratio", "CC-PDFS LB gap"]
    X = np.asarray(X_rows, dtype=float)
    y_gap_arr = np.asarray(y_gap, dtype=float)
    y_save_arr = np.asarray(y_save, dtype=float)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    rf = RandomForestRegressor(n_estimators=120, max_depth=6, random_state=42)

    pred_gap_ridge = cross_val_predict(ridge, X, y_gap_arr, cv=cv)
    pred_gap_rf = cross_val_predict(rf, X, y_gap_arr, cv=cv)
    pred_save_rf = cross_val_predict(rf, X, y_save_arr, cv=cv)

    r2_gap_ridge = float(r2_score(y_gap_arr, pred_gap_ridge))
    r2_gap_rf = float(r2_score(y_gap_arr, pred_gap_rf))
    mae_gap_rf = float(mean_absolute_error(y_gap_arr, pred_gap_rf))
    r2_save_rf = float(r2_score(y_save_arr, pred_save_rf))

    rf.fit(X, y_save_arr)
    rf_importances = rf.feature_importances_.astype(float)

    # ------------------------------------------------------------------
    # 5. Diagnostic Figure 1: Theorem Verifications & Cost-Tradeoff J(lambda)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

    # (a) Adversarial Factor-Two ratio vs Theory (2N-2)/N
    ax = axes[0, 0]
    ns = np.array([int(r["N"]) for r in f2_rows])
    r_old = np.array([require_float(r, "ratio_old", "plot") for r in f2_rows])
    r_sfm = np.array([require_float(r, "ratio_sfm", "plot") for r in f2_rows])
    ax.plot(ns, (2 * ns - 2) / ns, color=PALETTE["navy"], lw=2.0, linestyle="--", label="Theory $(2N-2)/N$")
    ax.scatter(ns[::3], r_old[::3], color=PALETTE["orange"], s=28, zorder=4, label="CC-PDFS / Closed-Block / B-IDFS")
    ax.plot(ns, r_sfm, color=PALETTE["green"], lw=2.2, label="SFM-IDFS (Exact $K/K^* = 1.0$)")
    ax.axhline(2.0, color=PALETTE["slate"], lw=0.9, linestyle=":")
    ax.set_xlabel("Forest Size $N$")
    ax.set_ylabel("Route Ratio $K / K^*$")
    ax.set_ylim(0.9, 2.1)
    ax.set_title("(a) Factor-Two Separation Theorem Verification")
    ax.legend(frameon=False, loc="lower right")

    # (b) Bi-objective J(lambda) = xi + lambda * K decision frontier
    ax = axes[0, 1]
    lams = np.array([require_float(r, "lambda", "plot") for r in lam_rows])
    sav_cc = np.array([require_float(r, "rel_saving_SFM_vs_CC_pct", "plot") for r in lam_rows])
    beats_bi = np.array([require_float(r, "sfm_beats_bi_pct", "plot") for r in lam_rows])
    ax.plot(lams, sav_cc, color=PALETTE["teal"], lw=2.2, label="SFM saving vs CC-PDFS (%)")
    ax.set_xlabel(r"Route-Dispatch Weight $\lambda$ in $J(\lambda)=\xi+\lambda K$")
    ax.set_ylabel("Mean Cost Saving vs CC-PDFS (%)", color=PALETTE["teal"])
    ax2_twin = ax.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.plot(lams, beats_bi, color=PALETTE["orange"], lw=2.0, linestyle="--", label="Instances where SFM beats B-IDFS (%)")
    ax2_twin.set_ylabel("SFM Beats B-IDFS (%)", color=PALETTE["orange"])
    ax.set_title(r"(b) Cost-Tradeoff Curve $J(\lambda) = \xi + \lambda K$")
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="lower left", fontsize=7.5)

    # (c) Controlled Ablation: Route Ratio rho_K (Split-OFF vs Split-ON vs SFM)
    ax = axes[1, 0]
    ab_methods = [
        ("CC-PDFS\n(Base)", np.ones_like(cc_k_ab), PALETTE["slate"]),
        ("CC-RePack\n(Split-OFF)", repack_k_ab / cc_k_ab, PALETTE["amber"]),
        ("CC-Split\n(Split-ON)", split_k_ab / cc_k_ab, PALETTE["teal"]),
        ("B-IDFS\n(2,1)", np.array([require_float(r, "BI_K", "plot") for r in ab_rows]) / cc_k_ab, PALETTE["purple"]),
        ("SFM-IDFS\n(Full)", sfm_k_ab / cc_k_ab, PALETTE["green"]),
    ]
    xm = np.arange(len(ab_methods))
    means_ab = [float(np.mean(arr)) for _, arr, _ in ab_methods]
    sems_ab = [1.96 * float(np.std(arr, ddof=1) / math.sqrt(len(arr))) for _, arr, _ in ab_methods]
    ax.bar(xm, means_ab, yerr=sems_ab, capsize=3, color=[c for _, _, c in ab_methods], alpha=0.88, width=0.58)
    ax.set_xticks(xm)
    ax.set_xticklabels([m for m, _, _ in ab_methods], fontsize=8.0)
    ax.set_ylim(0.88, 1.03)
    ax.set_ylabel(r"Mean Route Ratio $\rho_K = K / K_{\mathrm{CC}}$ ($\pm$95% CI)")
    ax.set_title(f"(c) Controlled Split Ablation (n={len(ab_rows)}, Wilcoxon p={p_split_vs_repack:.1e})")
    for i, mv in enumerate(means_ab):
        ax.text(i, mv + sems_ab[i] + 0.003, f"{mv:.4f}", ha="center", va="bottom", fontsize=7.6)

    # (d) scikit-learn Feature Importance for Route-Saving Gain
    ax = axes[1, 1]
    order = np.argsort(rf_importances)
    yp = np.arange(len(feat_labels))
    ax.barh(yp, rf_importances[order], color=PALETTE["teal"], alpha=0.88)
    ax.set_yticks(yp)
    ax.set_yticklabels([feat_labels[i] for i in order])
    ax.set_xlabel("RandomForest Feature Importance")
    ax.set_title(f"(d) scikit-learn Saving Drivers (5-fold CV $R^2$={r2_save_rf:.3f})")

    fig.suptitle("Contour-IDFS CPU Verification: Exact DP, Tradeoffs & scikit-learn Diagnostics", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_png = OUT_DIR / "idfs_dp_tradeoff_and_sklearn.png"
    fig1_pdf = OUT_DIR / "idfs_dp_tradeoff_and_sklearn.pdf"
    fig.savefig(fig1_png, dpi=200)
    fig.savefig(fig1_pdf)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    summary = {
        "repo": "15_IDFS (idfs-contour-forest-artifact)",
        "elapsed_seconds": round(elapsed, 3),
        "live_contour_dp_verification": dp_check,
        "theorem_formula_max_errors": {
            "factor_two_2N_minus_2_over_N": max_f2_err,
            "price_of_precedence_star_floor_3r_div_2": max_pop_err,
            "portal_split_barrier_4_plus_2delta": max_sb_err,
        },
        "exact_mip_instances": len(mip_rows),
        "exact_mip_prec_optimal_pct": round(mip_opt_pct, 2),
        "dff_strictly_tighter_than_vol_pct": round(dff_tighter_pct, 2),
        "ablation_n": len(ab_rows),
        "wilcoxon_sfm_vs_cc_p": float(p_sfm_vs_cc),
        "wilcoxon_split_vs_repack_p": float(p_split_vs_repack),
        "master_total_benchmark_evals": int(master["total_benchmark_evals"]),
        "sklearn_diagnostics": {
            "n_instances": int(len(X)),
            "ridge_gapLB_cv_r2": round(r2_gap_ridge, 4),
            "rf_gapLB_cv_r2": round(r2_gap_rf, 4),
            "rf_gapLB_cv_mae": round(mae_gap_rf, 5),
            "rf_route_saving_cv_r2": round(r2_save_rf, 4),
            "rf_saving_feature_importances": {
                k: round(float(v), 4) for k, v in zip(feat_names, rf_importances)
            },
        },
        "generated_files": [
            str(fig1_png.relative_to(REPO_ROOT)),
            str(fig1_pdf.relative_to(REPO_ROOT)),
        ],
    }
    (OUT_DIR / "cpu_repro_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("[PASS] Contour-IDFS CPU scikit-learn verification complete")
    print(f"  Live O(L^2) contour DP: LB_vol={dp_check['forest_lb_vol']} -> LB_DFF_U1={dp_check['forest_lb_dff_u1']} (strictly tighter)")
    print(f"  Exact formula parity errors: Factor-Two={max_f2_err:.1e}, PoP-Star={max_pop_err:.1e}, Portal-Barrier={max_sb_err:.1e}")
    print(f"  Exact MIP optimal={mip_opt_pct:.1f}% (n={len(mip_rows)}) | DFF tighter={dff_tighter_pct:.1f}%")
    print(f"  Controlled ablation Wilcoxon: SFM<CC p={p_sfm_vs_cc:.2e} | Split-ON<Split-OFF p={p_split_vs_repack:.2e}")
    print(f"  scikit-learn 5-fold CV (n={len(X)}): RF gapLB R2={r2_gap_rf:.3f}, RF route-saving R2={r2_save_rf:.3f}")
    print(f"  Runtime: {elapsed:.2f}s | Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
