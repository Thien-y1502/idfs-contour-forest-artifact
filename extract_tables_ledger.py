"""Compute every exact table number, bootstrap CI95, Wilcoxon p-value, and effect size
for Paper 40 (40_IDFS_COR) from verified CSV outputs, saving tables_ledger.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parent / "results"


def bci(arr: Sequence[float], seed: int = 2026) -> Dict[str, float]:
    x = np.asarray(arr, dtype=float)
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(2000, len(x)))
    bs = np.mean(x[idx], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": round(m, 6), "sd": round(sd, 6), "ci_lo": round(float(lo), 6), "ci_hi": round(float(hi), 6), "max": round(float(np.max(x)), 6), "min": round(float(np.min(x)), 6)}


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[np.abs(diff) > 1e-12]
    wins_a_less = int(np.sum(diff < -1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff > 1e-12))
    p = float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue) if len(nz) else 1.0
    # Paired Cohen's d_z
    dz = float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 1e-12 else 0.0
    return {"p": p, "wins": wins_a_less, "ties": ties, "losses": losses, "n": len(diff), "cohen_dz": round(dz, 4)}


def main() -> None:
    ledger: Dict[str, object] = {}

    # Block 1
    alg = pd.read_csv(RES / "algebra_verification_summary.csv").iloc[0].to_dict()
    red = pd.read_csv(RES / "reduction_checks.csv")
    ledger["block1"] = {
        **{k: int(v) for k, v in alg.items()},
        "partition_checks": int((red["problem"] == "PARTITION").sum()),
        "threepart_checks": int((red["problem"] == "3-PARTITION").sum()),
        "reduction_mismatches": int((~red["match"]).sum()),
    }

    # Block 2
    f2 = pd.read_csv(RES / "adversarial_factor_two.csv")
    sb = pd.read_csv(RES / "split_barrier_portal.csv")
    pop = pd.read_csv(RES / "price_of_precedence_star.csv")
    ledger["block2"] = {
        "f2_N60": f2[f2["N"] == 60].iloc[0].to_dict(),
        "sb_m20": sb[sb["m"] == 20].to_dict(orient="records"),
        "pop_star": pop.to_dict(orient="records"),
    }

    # Block 3: Exact MIP
    df3 = pd.read_csv(RES / "exact_mip_benchmark.csv")
    sm = df3[df3["tier"] == "small"]
    med = df3[df3["tier"] == "medium"]
    med_opt_p = med[med["mip_prec_status"] == "OPTIMAL"]
    med_both = med[(med["mip_prec_status"] == "OPTIMAL") & (med["mip_noprec_status"] == "OPTIMAL")]
    sm_both = sm[(sm["mip_prec_status"] == "OPTIMAL") & (sm["mip_noprec_status"] == "OPTIMAL")]

    b3_by_n = {}
    for nc, grp in med.groupby("n_comp"):
        gb = grp[(grp["mip_prec_status"] == "OPTIMAL") & (grp["mip_noprec_status"] == "OPTIMAL")]
        b3_by_n[str(int(nc))] = {
            "count": int(len(grp)),
            "mean_V": round(float(grp["total_vertices"].mean()), 1),
            "prec_opt_pct": round(float(100.0 * (grp["mip_prec_status"] == "OPTIMAL").mean()), 1),
            "noprec_opt_pct": round(float(100.0 * (grp["mip_noprec_status"] == "OPTIMAL").mean()), 1),
            "prec_time_mean": round(float(grp["mip_prec_time"].mean()), 3),
            "noprec_time_mean": round(float(grp["mip_noprec_time"].mean()), 3),
            "prec_vars_mean": round(float(grp["mip_prec_vars"].mean()), 0),
            "dff_gt_vol_pct": round(float(100.0 * grp["dff_tighter_than_vol"].mean()), 1),
            "both_opt_count": int(len(gb)),
            "pop_mean_both_opt": round(float(gb["PoP_K_ratio"].mean()), 4) if len(gb) else None,
            "pop_max_both_opt": round(float(gb["PoP_K_ratio"].max()), 4) if len(gb) else None,
            "pop_strict_count": int((gb["PoP_K_diff"] > 0).sum()),
            "gapK_CC_pct": round(float(grp["gapK_CC"].mean() * 100.0), 2),
            "gapK_RePack_pct": round(float(grp["gapK_RePack"].mean() * 100.0), 2),
            "gapK_BI_pct": round(float(grp["gapK_BI"].mean() * 100.0), 2),
            "gapK_SFM_pct": round(float(grp["gapK_SFM"].mean() * 100.0), 2),
        }

    ledger["block3"] = {
        "small_count": int(len(sm)),
        "small_dag_mip_exact_matches": int(((sm["dag_K"] == sm["mip_prec_K"]) & (sm["dag_xi"] == sm["mip_prec_xi"])).sum()),
        "small_gapK_CC_pct": round(float(sm["gapK_CC"].mean() * 100.0), 2),
        "small_gapK_BI_pct": round(float(sm["gapK_BI"].mean() * 100.0), 2),
        "small_gapK_SFM_pct": round(float(sm["gapK_SFM"].mean() * 100.0), 2),
        "small_gapXi_SFM_pct": round(float(sm["gapXi_SFM"].mean() * 100.0), 2),
        "small_pop_strict_count": int((sm_both["PoP_K_diff"] > 0).sum()),
        "small_pop_max": round(float(sm_both["PoP_K_ratio"].max()), 4),
        "medium_count": int(len(med)),
        "medium_prec_opt_count": int(len(med_opt_p)),
        "medium_prec_opt_pct": round(float(100.0 * len(med_opt_p) / len(med)), 1),
        "medium_noprec_opt_count": int((med["mip_noprec_status"] == "OPTIMAL").sum()),
        "medium_noprec_opt_pct": round(float(100.0 * (med["mip_noprec_status"] == "OPTIMAL").mean()), 1),
        "medium_both_opt_count": int(len(med_both)),
        "medium_pop_both_opt_mean": round(float(med_both["PoP_K_ratio"].mean()), 4),
        "medium_pop_both_opt_max": round(float(med_both["PoP_K_ratio"].max()), 4),
        "medium_pop_both_opt_strict_count": int((med_both["PoP_K_diff"] > 0).sum()),
        "medium_dff_gt_vol_count": int(med["dff_tighter_than_vol"].sum()),
        "medium_dff_gt_vol_pct": round(float(100.0 * med["dff_tighter_than_vol"].mean()), 1),
        "medium_gapK_CC": bci(med["gapK_CC"] * 100.0),
        "medium_gapK_RePack": bci(med["gapK_RePack"] * 100.0),
        "medium_gapK_BI": bci(med["gapK_BI"] * 100.0),
        "medium_gapK_SFM": bci(med["gapK_SFM"] * 100.0),
        "medium_sfm_matches_mip_pct": round(float(100.0 * (med["SFM_K"] == med["mip_prec_K"]).mean()), 1),
        "by_n": b3_by_n,
    }

    # Block 4: Controlled Ablation (96 forests)
    df4 = pd.read_csv(RES / "ablation_controlled.csv")
    b4_methods = {}
    for name, kcol, xicol, gcol in [
        ("Independent-PDFS", "Ind_rhoK", "Ind_rhoXi", None),
        ("Best-order CC-PDFS", None, None, "CC_gapLB"),
        ("Closed-block IDFS", "CB_rhoK", None, None),
        ("CC-RePack-NoSplit", "CCRePack_rhoK", "CCRePack_rhoXi", "CCRePack_gapLB"),
        ("CC-SFM-SplitOn", "CCSplit_rhoK", "CCSplit_rhoXi", "CCSplit_gapLB"),
        ("Bicriteria B-IDFS", "BI_rhoK", "BI_rhoXi", "BI_gapLB"),
        ("SFM-RootSplit", "RootSplit_rhoK", "RootSplit_rhoXi", "RootSplit_gapLB"),
        ("SFM-NoMerge", "NoMerge_rhoK", "NoMerge_rhoXi", "NoMerge_gapLB"),
        ("SFM-Full", "SFM_rhoK", "SFM_rhoXi", "SFM_gapLB"),
    ]:
        rec: Dict[str, object] = {}
        if kcol:
            rec["overall_rhoK"] = bci(df4[kcol])
            rec["zero_rhoK"] = bci(df4[df4["portal_mode"] == "zero"][kcol])
            rec["pos_rhoK"] = bci(df4[df4["portal_mode"] == "positive"][kcol])
            for nc in (4, 8, 16, 32):
                rec[f"n{nc}_rhoK"] = round(float(df4[df4["n_comp"] == nc][kcol].mean()), 4)
        if xicol:
            rec["overall_rhoXi"] = bci(df4[xicol])
            rec["zero_rhoXi"] = bci(df4[df4["portal_mode"] == "zero"][xicol])
            rec["pos_rhoXi"] = bci(df4[df4["portal_mode"] == "positive"][xicol])
        if gcol:
            rec["overall_gapLB_pct"] = bci(df4[gcol] * 100.0)
        b4_methods[name] = rec

    ledger["block4"] = {
        "count": int(len(df4)),
        "methods": b4_methods,
        "tests": {
            "CCSplit_vs_CCRePack": wilcoxon_paired(df4["CCSplit_K"], df4["CCRePack_K"]),
            "SFM_vs_CC": wilcoxon_paired(df4["SFM_K"], df4["CC_K"]),
            "SFM_vs_BI": wilcoxon_paired(df4["SFM_K"], df4["BI_K"]),
            "SFM_vs_RootSplit": wilcoxon_paired(df4["SFM_K"], df4["RootSplit_K"]),
            "SFM_vs_NoMerge_K": wilcoxon_paired(df4["SFM_K"], df4["NoMerge_K"]),
            "SFM_vs_NoMerge_xi": wilcoxon_paired(df4["SFM_xi"], df4["NoMerge_xi"]),
            "SFM_vs_CC_zero": wilcoxon_paired(df4[df4["portal_mode"] == "zero"]["SFM_K"], df4[df4["portal_mode"] == "zero"]["CC_K"]),
            "SFM_vs_CC_pos": wilcoxon_paired(df4[df4["portal_mode"] == "positive"]["SFM_K"], df4[df4["portal_mode"] == "positive"]["CC_K"]),
        },
        "sfm_ops": {
            "n4_splits": round(float(df4[df4["n_comp"] == 4]["SFM_splits"].mean()), 2),
            "n32_splits": round(float(df4[df4["n_comp"] == 32]["SFM_splits"].mean()), 2),
            "n4_merges": round(float(df4[df4["n_comp"] == 4]["SFM_merges"].mean()), 2),
            "n32_merges": round(float(df4[df4["n_comp"] == 32]["SFM_merges"].mean()), 2),
            "mean_flips": round(float(df4["SFM_flips"].mean()), 2),
        },
    }

    # Block 5: Budget Sweep (48 x 4 = 192)
    df5 = pd.read_csv(RES / "budget_sweep.csv")
    b5 = {}
    for g, grp in df5.groupby("gamma"):
        b5[f"{g:.2f}"] = {
            "count": int(len(grp)),
            "CCRePack_rhoK": bci(grp["CCRePack_rhoK"]),
            "CCSplit_rhoK": bci(grp["CCSplit_rhoK"]),
            "BI_rhoK": bci(grp["BI_rhoK"]),
            "SFM_rhoK": bci(grp["SFM_rhoK"]),
            "SFM_rhoXi": bci(grp["SFM_rhoXi"]),
            "CC_gapLB_pct": bci(grp["CC_gapLB"] * 100.0),
            "SFM_gapLB_pct": bci(grp["SFM_gapLB"] * 100.0),
            "SFM_zero_rhoK": round(float(grp[grp["portal_mode"] == "zero"]["SFM_rhoK"].mean()), 4),
            "SFM_pos_rhoK": round(float(grp[grp["portal_mode"] == "positive"]["SFM_rhoK"].mean()), 4),
            "wilcoxon_CCSplit_vs_CCRePack": wilcoxon_paired(grp["CCSplit_K"], grp["CCRePack_K"]),
        }
    ledger["block5"] = b5

    # Block 6: Multi-topology & Municipal Feeder (120)
    df6 = pd.read_csv(RES / "topology_and_infra.csv")
    b6 = {}
    for fam, grp in df6.groupby("family"):
        b6[fam] = {
            "count": int(len(grp)),
            "mean_V": round(float(grp["total_vertices"].mean()), 1),
            "mean_portal": round(float(grp["mean_portal"].mean()), 2),
            "CCRePack_rhoK": bci(grp["CCRePack_rhoK"]),
            "CCSplit_rhoK": bci(grp["CCSplit_rhoK"]),
            "BI_rhoK": bci(grp["BI_rhoK"]),
            "SFM_rhoK": bci(grp["SFM_rhoK"]),
            "SFM_rhoXi": bci(grp["SFM_rhoXi"]),
            "CC_gapLB_pct": bci(grp["CC_gapLB"] * 100.0),
            "SFM_gapLB_pct": bci(grp["SFM_gapLB"] * 100.0),
            "wilcoxon_SFM_vs_CC": wilcoxon_paired(grp["SFM_K"], grp["CC_K"]),
        }
    lam_df = pd.read_csv(RES / "lambda_decision_demo.csv")
    ledger["block6"] = {
        "families": b6,
        "lambda_samples": lam_df[lam_df["lambda"].isin([0.0, 10.0, 20.0, 40.0, 60.0, 100.0])].to_dict(orient="records"),
    }

    # Block 7: Large-scale Scalability (60)
    df7 = pd.read_csv(RES / "scalability_large.csv")
    b7 = {}
    for nc, grp in df7.groupby("n_comp"):
        b7[str(int(nc))] = {
            "count": int(len(grp)),
            "mean_V": round(float(grp["total_vertices"].mean()), 1),
            "mean_steps": round(float(grp["total_contour_steps"].mean()), 1),
            "LB_t": round(float(grp["LB_t"].mean()), 4),
            "Ind_t": round(float(grp["Ind_t"].mean()), 4),
            "CC_t": round(float(grp["CC_t"].mean()), 4),
            "BI_t": round(float(grp["BI_t"].mean()), 4),
            "SFM_t": round(float(grp["SFM_t"].mean()), 3),
            "BI_rhoK": round(float(grp["BI_rhoK"].mean()), 4),
            "SFM_rhoK": round(float(grp["SFM_rhoK"].mean()), 4),
            "CC_gapLB_pct": round(float(grp["CC_gapLB"].mean() * 100.0), 2),
            "BI_gapLB_pct": round(float(grp["BI_gapLB"].mean() * 100.0), 2),
            "SFM_gapLB_pct": round(float(grp["SFM_gapLB"].mean() * 100.0), 2),
        }
    ledger["block7"] = b7

    out_path = RES / "tables_ledger.json"
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Wrote verified tables_ledger.json ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
