from __future__ import annotations

import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from idfs_cor import (
    Schedule,
    WeightedRootedTree,
    best_order_component_pdfs,
    bicriteria_idfs,
    brute_force_open_postman,
    build_infrastructure_feeder_forest,
    build_topology_forest,
    certified_block_idfs,
    component_contiguous_pdfs,
    compute_lower_bounds,
    exact_product_dag,
    factor_two_atomic_forest,
    independent_pdfs,
    interval_multiplicities,
    make_tree,
    noprec_ffd,
    price_of_precedence_star,
    repack_no_split_from_schedule,
    sfm_from_same_start_split_on,
    sfm_idfs,
    split_barrier_gadgets,
    solve_idfs_mip,
    solve_noprec_mip,
    verify_interval_formula,
    verify_schedule,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


def bootstrap_ci95(values: Sequence[float], seed: int = 2026, n_boot: int = 2000) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def paired_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return float(res.pvalue)


def random_orders_for(trees: Sequence[WeightedRootedTree], seed: int, count: int = 12) -> List[List[int]]:
    rng = random.Random(seed + 7777)
    ids = [t.tree_id for t in trees]
    return [rng.sample(ids, len(ids)) for _ in range(count)]


# ---------------------------------------------------------------------------
# Block 1: Generalized Algebra (delta = 0 and delta > 0) & Reductions
# ---------------------------------------------------------------------------
def run_block1_algebra_and_reductions() -> Dict[str, int]:
    failures = 0
    intervals = 0
    brute_checks = 0
    split_checks = 0
    merge_checks = 0
    tree_count = 0

    for n in range(2, 7):
        for gidx, graph in enumerate(nx.generators.nonisomorphic_trees(n)):
            for wmode in (0, 1):
                edge_tuples = [
                    (u, v, 1 if wmode == 0 else 1 + ((eid + 2 * n + gidx) % 3))
                    for eid, (u, v) in enumerate(sorted(graph.edges()))
                ]
                for delta in (0, 3, 7):
                    tree = make_tree(tree_count, n, edge_tuples, root=0, portal_cost=delta)
                    tree_count += 1
                    contour = tree.contour()
                    for p in range(contour.steps):
                        for q in range(p + 1, contour.steps + 1):
                            intervals += 1
                            if verify_interval_formula(tree, p, q):
                                failures += 1
                            support = list(interval_multiplicities(tree, p, q))
                            if len(support) <= 6:
                                obs = brute_force_open_postman(
                                    tree, support, contour.vertices[p], contour.vertices[q]
                                )
                                brute_checks += 1
                                if obs != contour.interval_length(p, q):
                                    failures += 1
                            for x in range(p + 1, q):
                                split_checks += 1
                                lhs = tree.module_cost(p, x) + tree.module_cost(x, q)
                                rhs = tree.module_cost(p, q) + tree.split_surcharge(x)
                                if lhs != rhs:
                                    failures += 1
                                merge_checks += 1

    pd.DataFrame(
        [
            {
                "trees": tree_count,
                "portal_levels": 3,
                "intervals": intervals,
                "brute_force_checks": brute_checks,
                "split_checks": split_checks,
                "merge_checks": merge_checks,
                "failures": failures,
            }
        ]
    ).to_csv(RESULTS / "algebra_verification_summary.csv", index=False)

    # Reduction fidelity checks (60 PARTITION + 60 3-PARTITION)
    def subset_partition_exists(values: Sequence[int], target: int) -> bool:
        reachable = 1
        for value in values:
            reachable |= reachable << value
        return bool((reachable >> target) & 1)

    def three_partition_exists(values: Sequence[int], Q: int) -> bool:
        values = tuple(sorted(values, reverse=True))
        m = len(values) // 3
        bins = [0] * m

        def search(idx: int) -> bool:
            if idx == len(values):
                return all(load == Q for load in bins)
            val = values[idx]
            seen = set()
            for b in range(m):
                if bins[b] in seen or bins[b] + val > Q:
                    continue
                seen.add(bins[b])
                bins[b] += val
                if search(idx + 1):
                    return True
                bins[b] -= val
                if bins[b] == 0:
                    break
            return False

        return search(0)

    def bin_packing_min_bins(sizes: Sequence[int], capacity: int) -> int:
        sizes = tuple(sorted(sizes, reverse=True))
        best = len(sizes)
        loads: List[int] = []

        def search(idx: int) -> None:
            nonlocal best
            if len(loads) >= best:
                return
            if idx == len(sizes):
                best = min(best, len(loads))
                return
            sz = sizes[idx]
            seen = set()
            for b in range(len(loads)):
                if loads[b] in seen or loads[b] + sz > capacity:
                    continue
                seen.add(loads[b])
                loads[b] += sz
                search(idx + 1)
                loads[b] -= sz
            loads.append(sz)
            search(idx + 1)
            loads.pop()

        search(0)
        return best

    rng = random.Random(20260718)
    red_rows = []
    for sample in range(120):
        if sample % 2 == 0:
            cnt = rng.randint(5, 11)
            vals = [rng.randint(1, 12) for _ in range(cnt)]
            tot = sum(vals)
            if tot % 2:
                vals[-1] += 1
                tot += 1
            Q = tot // 2
            yes = subset_partition_exists(vals, Q)
            kopt = bin_packing_min_bins([2 * v for v in vals], 2 * Q)
            red_rows.append({"problem": "PARTITION", "sample": sample, "yes": yes, "match": yes == (kopt <= 2)})
        else:
            m = rng.choice([2, 3])
            Q = rng.choice([16, 20, 24])
            vals = []
            if sample % 4 == 1:
                for _ in range(m):
                    while True:
                        a = rng.randint(Q // 4 + 1, Q // 2 - 2)
                        b = rng.randint(Q // 4 + 1, Q // 2 - 2)
                        c = Q - a - b
                        if Q / 4 < c < Q / 2:
                            vals.extend([a, b, c])
                            break
                rng.shuffle(vals)
            else:
                lo, hi = Q // 4 + 1, Q // 2 - 1
                vals = [rng.randint(lo, hi) for _ in range(3 * m - 1)]
                fin = m * Q - sum(vals)
                if lo <= fin <= hi:
                    vals.append(fin)
                else:
                    vals = [lo] * (3 * m)
                    d = m * Q - sum(vals)
                    i = 0
                    while d > 0:
                        add = min(hi - vals[i], d)
                        vals[i] += add
                        d -= add
                        i = (i + 1) % len(vals)
                rng.shuffle(vals)
            yes = three_partition_exists(vals, Q)
            kopt = bin_packing_min_bins([2 * v for v in vals], 2 * Q)
            red_rows.append({"problem": "3-PARTITION", "sample": sample, "yes": yes, "match": yes == (kopt <= m)})
    red_df = pd.DataFrame(red_rows)
    red_df.to_csv(RESULTS / "reduction_checks.csv", index=False)
    red_mismatches = int((~red_df["match"]).sum())
    assert failures == 0 and red_mismatches == 0
    return {
        "algebra_trees": tree_count,
        "algebra_intervals": intervals,
        "algebra_splits": split_checks,
        "algebra_failures": failures,
        "reduction_checks": len(red_df),
        "reduction_mismatches": red_mismatches,
    }


# ---------------------------------------------------------------------------
# Block 2: Analytical & Adversarial Separations (Factor-2, Split-Barrier+Portal, PoP Star)
# ---------------------------------------------------------------------------
def run_block2_analytical() -> Dict[str, object]:
    f2_rows = []
    for N in range(2, 61):
        trees, B = factor_two_atomic_forest(N)
        cc = component_contiguous_pdfs(trees, B)
        cb = certified_block_idfs(cc)
        bi = bicriteria_idfs(trees, B)
        sfm = sfm_idfs(trees, B, max_rounds=0, max_candidates=50)
        for sc in (cc, cb, bi, sfm):
            assert verify_schedule(trees, sc, B, True).valid
        f2_rows.append(
            {
                "N": N,
                "K_opt": N,
                "CC_PDFS": cc.route_count,
                "Closed_Block": cb.route_count,
                "B_IDFS": bi.route_count,
                "SFM_IDFS": sfm.route_count,
                "ratio_old": cc.route_count / N,
                "ratio_sfm": sfm.route_count / N,
                "theory_bound": 2.0 - 2.0 / N,
            }
        )
    pd.DataFrame(f2_rows).to_csv(RESULTS / "adversarial_factor_two.csv", index=False)

    sb_rows = []
    for delta in (0, 3, 6):
        for m in range(1, 21):
            trees, B, ref = split_barrier_gadgets(m, portal_cost=delta)
            cb = certified_block_idfs(ref)
            sfm = sfm_idfs(trees, B, max_rounds=0, max_candidates=100)
            assert verify_schedule(trees, ref, B, True).valid
            assert verify_schedule(trees, cb, B, True).valid
            assert verify_schedule(trees, sfm, B, True).valid
            surcharge_per_gadget = (sfm.traversal_cost - ref.traversal_cost) / m
            sb_rows.append(
                {
                    "portal_cost": delta,
                    "m": m,
                    "B": B,
                    "ref_K": ref.route_count,
                    "ref_xi": ref.traversal_cost,
                    "cb_K": cb.route_count,
                    "sfm_K": sfm.route_count,
                    "sfm_xi": sfm.traversal_cost,
                    "surcharge_per_gadget": surcharge_per_gadget,
                    "lambda_star_theory": 4 + 2 * delta,
                }
            )
    pd.DataFrame(sb_rows).to_csv(RESULTS / "split_barrier_portal.csv", index=False)

    pop_rows = []
    for r in range(2, 13):
        trees, B = price_of_precedence_star(r, t=4)
        mip_p = solve_idfs_mip(trees, B, time_limit=10.0)
        mip_n = solve_noprec_mip(trees, B, time_limit=10.0)
        lbs = compute_lower_bounds(trees, B)
        assert mip_p.status == "OPTIMAL" and mip_n.status == "OPTIMAL"
        exp_p = r + (r // 2)
        assert mip_n.k_opt == r and mip_p.k_opt == exp_p
        pop_rows.append(
            {
                "r": r,
                "B": B,
                "K_noprec": mip_n.k_opt,
                "K_prec": mip_p.k_opt,
                "PoP_ratio": mip_p.k_opt / mip_n.k_opt,
                "LB_prec": lbs.lb_best_prec,
                "LB_noprec": lbs.lb_best_noprec,
            }
        )
    pd.DataFrame(pop_rows).to_csv(RESULTS / "price_of_precedence_star.csv", index=False)
    return {"f2_N60_ratio": f2_rows[-1]["ratio_old"], "pop_max_ratio": max(r["PoP_ratio"] for r in pop_rows)}


# ---------------------------------------------------------------------------
# Block 3: Exact Optimality (24 Small Cross-Val + 60 Medium HiGHS MIP & PoP)
# ---------------------------------------------------------------------------
def _eval_exact_case(args: Tuple[str, str, int, int, int, str, float, float]) -> Dict[str, object]:
    tier, topo, n_comp, n_nodes, seed, pmode, bfac, tlim = args
    trees, B = build_topology_forest(topo, n_comp, n_nodes, seed, budget_factor=bfac, portal_mode=pmode)
    rorders = random_orders_for(trees, seed, 12)
    lbs = compute_lower_bounds(trees, B)

    t0 = time.perf_counter()
    cc = best_order_component_pdfs(trees, B, rorders)
    repack = repack_no_split_from_schedule(trees, B, cc)
    cc_split = sfm_from_same_start_split_on(trees, B, cc, max_rounds=2, max_candidates=120)
    bi = bicriteria_idfs(trees, B)
    sfm = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, extra_init_schedule=cc)
    np_ffd = noprec_ffd(trees, B)
    t_heur = time.perf_counter() - t0

    for sc in (cc, repack, cc_split, bi, sfm):
        assert verify_schedule(trees, sc, B, True).valid
    assert verify_schedule(trees, np_ffd, B, False).valid

    k_dag, xi_dag, t_dag = None, None, None
    if tier == "small":
        td0 = time.perf_counter()
        k_dag, xi_dag, s_dag = exact_product_dag(trees, B, return_schedule=True)
        t_dag = time.perf_counter() - td0
        assert s_dag is not None and verify_schedule(trees, s_dag, B, True).valid

    mip_p = solve_idfs_mip(trees, B, time_limit=tlim, ub_schedule=sfm)
    mip_n = solve_noprec_mip(trees, B, time_limit=tlim, ub_schedule=np_ffd)

    if tier == "small":
        assert mip_p.status == "OPTIMAL" and (mip_p.k_opt, mip_p.xi_opt) == (k_dag, xi_dag)
    assert mip_p.k_opt is not None and mip_n.k_opt is not None
    assert lbs.lb_best_prec <= mip_p.k_opt
    assert lbs.lb_best_noprec <= mip_n.k_opt
    if mip_p.status == "OPTIMAL" and mip_n.status == "OPTIMAL":
        assert mip_n.k_opt <= mip_p.k_opt

    k_ref = mip_p.k_opt
    xi_ref = mip_p.xi_opt if mip_p.xi_opt is not None else sfm.traversal_cost
    return {
        "tier": tier,
        "topology": topo,
        "n_comp": n_comp,
        "total_vertices": sum(t.n for t in trees),
        "portal_mode": pmode,
        "seed": seed,
        "budget": B,
        "w_min": lbs.w_min,
        "lb_vol": lbs.lb_vol,
        "lb_comp": lbs.lb_comp,
        "lb_dff_prec": lbs.lb_best_prec,
        "lb_dff_noprec": lbs.lb_best_noprec,
        "dff_tighter_than_vol": int(lbs.lb_best_prec > lbs.lb_vol),
        "dag_K": k_dag,
        "dag_xi": xi_dag,
        "dag_time": t_dag,
        "mip_prec_status": mip_p.status,
        "mip_prec_K": mip_p.k_opt,
        "mip_prec_lb": mip_p.k_lb,
        "mip_prec_xi": mip_p.xi_opt,
        "mip_prec_time": mip_p.solve_time_sec,
        "mip_prec_vars": mip_p.num_vars,
        "mip_prec_constrs": mip_p.num_constrs,
        "mip_noprec_status": mip_n.status,
        "mip_noprec_K": mip_n.k_opt,
        "mip_noprec_lb": mip_n.k_lb,
        "mip_noprec_xi": mip_n.xi_opt,
        "mip_noprec_time": mip_n.solve_time_sec,
        "PoP_K_ratio": mip_p.k_opt / mip_n.k_opt,
        "PoP_K_diff": mip_p.k_opt - mip_n.k_opt,
        "CC_K": cc.route_count,
        "CC_xi": cc.traversal_cost,
        "RePack_K": repack.route_count,
        "CCSplit_K": cc_split.route_count,
        "BI_K": bi.route_count,
        "BI_xi": bi.traversal_cost,
        "SFM_K": sfm.route_count,
        "SFM_xi": sfm.traversal_cost,
        "NoPrecFFD_K": np_ffd.route_count,
        "heur_time": t_heur,
        "gapK_CC": (cc.route_count - k_ref) / k_ref,
        "gapK_BI": (bi.route_count - k_ref) / k_ref,
        "gapK_RePack": (repack.route_count - k_ref) / k_ref,
        "gapK_SFM": (sfm.route_count - k_ref) / k_ref,
        "gapXi_SFM": (sfm.traversal_cost - xi_ref) / xi_ref,
    }


def run_block3_exact_mip(workers: int) -> pd.DataFrame:
    tasks: List[Tuple[str, str, int, int, int, str, float, float]] = []
    # 24 small instances (cross-validating MIP vs Product-DAG)
    for idx in range(24):
        n_comp = 2 if idx < 12 else 3
        pmode = "zero" if idx % 2 == 0 else "positive"
        tasks.append(("small", "recursive", n_comp, 5, 20000 + idx, pmode, 2.25, 15.0))
    # 60 medium instances (n in {4, 6, 8}, 4 topologies, zero + positive portals)
    topos = ["recursive", "caterpillar", "hub_spoke", "heavy_tail"]
    idx = 0
    for n_comp, n_nodes in [(4, 7), (6, 7), (8, 6)]:
        for rep in range(20):
            topo = topos[rep % 4]
            pmode = "zero" if (rep // 4) % 2 == 0 else "positive"
            tasks.append(("medium", topo, n_comp, n_nodes, 30000 + idx, pmode, 2.25, 12.0))
            idx += 1

    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_exact_case, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exact_mip_benchmark.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Block 4: Controlled Ablation (96 Forests: Split-ON vs Split-OFF & Component Isolation)
# ---------------------------------------------------------------------------
def _eval_ablation_case(args: Tuple[int, int, str, int]) -> Dict[str, object]:
    n_comp, n_nodes, pmode, seed = args
    trees, B = build_topology_forest("recursive", n_comp, n_nodes, seed, budget_factor=2.25, portal_mode=pmode)
    rorders = random_orders_for(trees, seed, 12)
    lbs = compute_lower_bounds(trees, B)

    t0 = time.perf_counter()
    ind = independent_pdfs(trees, B)
    t_ind = time.perf_counter() - t0

    t0 = time.perf_counter()
    cc = best_order_component_pdfs(trees, B, rorders)
    t_cc = time.perf_counter() - t0

    cb = certified_block_idfs(cc)
    cc_repack = repack_no_split_from_schedule(trees, B, cc, name="CC-RePack-NoSplit")
    cc_split = sfm_from_same_start_split_on(trees, B, cc, max_rounds=2, max_candidates=120, name="CC-SFM-SplitOn")

    t0 = time.perf_counter()
    bi = bicriteria_idfs(trees, B)
    t_bi = time.perf_counter() - t0

    sfm_root = sfm_idfs(trees, B, max_rounds=0, allow_nonroot_splits=False, allow_merge=True, name="SFM-RootSplit")
    sfm_nomerge = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, allow_nonroot_splits=True, allow_merge=False, name="SFM-NoMerge")

    t0 = time.perf_counter()
    sfm_full = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, allow_nonroot_splits=True, allow_merge=True, extra_init_schedule=cc, name="SFM-Full")
    t_sfm = time.perf_counter() - t0

    np_ffd = noprec_ffd(trees, B)

    for sc in (ind, cc, cb, cc_repack, cc_split, bi, sfm_root, sfm_nomerge, sfm_full):
        assert verify_schedule(trees, sc, B, True).valid
        assert sc.route_count >= lbs.lb_best_prec
    assert verify_schedule(trees, np_ffd, B, False).valid
    assert np_ffd.route_count >= lbs.lb_best_noprec

    ccK, ccXi = cc.route_count, cc.traversal_cost
    lbK = lbs.lb_best_prec
    return {
        "n_comp": n_comp,
        "total_vertices": sum(t.n for t in trees),
        "portal_mode": pmode,
        "seed": seed,
        "budget": B,
        "lb_vol": lbs.lb_vol,
        "lb_best_prec": lbK,
        "lb_best_noprec": lbs.lb_best_noprec,
        "Ind_K": ind.route_count, "Ind_xi": ind.traversal_cost, "Ind_rhoK": ind.route_count / ccK, "Ind_rhoXi": ind.traversal_cost / ccXi, "Ind_t": t_ind,
        "CC_K": ccK, "CC_xi": ccXi, "CC_gapLB": (ccK - lbK) / lbK, "CC_t": t_cc,
        "CB_K": cb.route_count, "CB_rhoK": cb.route_count / ccK,
        "CCRePack_K": cc_repack.route_count, "CCRePack_xi": cc_repack.traversal_cost, "CCRePack_rhoK": cc_repack.route_count / ccK, "CCRePack_rhoXi": cc_repack.traversal_cost / ccXi, "CCRePack_gapLB": (cc_repack.route_count - lbK) / lbK,
        "CCSplit_K": cc_split.route_count, "CCSplit_xi": cc_split.traversal_cost, "CCSplit_rhoK": cc_split.route_count / ccK, "CCSplit_rhoXi": cc_split.traversal_cost / ccXi, "CCSplit_gapLB": (cc_split.route_count - lbK) / lbK,
        "BI_K": bi.route_count, "BI_xi": bi.traversal_cost, "BI_rhoK": bi.route_count / ccK, "BI_rhoXi": bi.traversal_cost / ccXi, "BI_gapLB": (bi.route_count - lbK) / lbK, "BI_t": t_bi,
        "RootSplit_K": sfm_root.route_count, "RootSplit_xi": sfm_root.traversal_cost, "RootSplit_rhoK": sfm_root.route_count / ccK, "RootSplit_rhoXi": sfm_root.traversal_cost / ccXi, "RootSplit_gapLB": (sfm_root.route_count - lbK) / lbK,
        "NoMerge_K": sfm_nomerge.route_count, "NoMerge_xi": sfm_nomerge.traversal_cost, "NoMerge_rhoK": sfm_nomerge.route_count / ccK, "NoMerge_rhoXi": sfm_nomerge.traversal_cost / ccXi, "NoMerge_gapLB": (sfm_nomerge.route_count - lbK) / lbK,
        "SFM_K": sfm_full.route_count, "SFM_xi": sfm_full.traversal_cost, "SFM_rhoK": sfm_full.route_count / ccK, "SFM_rhoXi": sfm_full.traversal_cost / ccXi, "SFM_gapLB": (sfm_full.route_count - lbK) / lbK, "SFM_t": t_sfm,
        "SFM_splits": sfm_full.split_count, "SFM_flips": sfm_full.flip_count, "SFM_merges": sfm_full.merge_count,
        "NoPrecFFD_K": np_ffd.route_count, "NoPrecFFD_rhoK": np_ffd.route_count / ccK,
    }


def run_block4_ablation(workers: int) -> pd.DataFrame:
    tasks = []
    for n_comp in (4, 8, 16, 32):
        for pmode in ("zero", "positive"):
            for s in range(12):
                seed = 400000 + 1000 * n_comp + (0 if pmode == "zero" else 500) + s
                tasks.append((n_comp, 12, pmode, seed))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_ablation_case, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ablation_controlled.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Block 5: Multi-Budget Tightness Sweep on EXACT SAME Forests (48 x 4 = 192 evals)
# ---------------------------------------------------------------------------
def _eval_budget_sweep_forest(args: Tuple[int, str, int]) -> List[Dict[str, object]]:
    n_comp, pmode, seed = args
    # Build forest ONCE, then sweep 4 budget tightness factors on the EXACT SAME trees!
    trees, _ = build_topology_forest("recursive", n_comp, 14, seed, budget_factor=2.25, portal_mode=pmode)
    max_dep = max(t.max_depot_depth for t in trees)
    rorders = random_orders_for(trees, seed, 12)
    out = []
    for gamma in (2.05, 2.25, 2.60, 3.20):
        B = max(2 * max_dep, int(math.ceil(gamma * max_dep)))
        lbs = compute_lower_bounds(trees, B)
        cc = best_order_component_pdfs(trees, B, rorders)
        cc_repack = repack_no_split_from_schedule(trees, B, cc)
        cc_split = sfm_from_same_start_split_on(trees, B, cc, max_rounds=2, max_candidates=120)
        bi = bicriteria_idfs(trees, B)
        sfm = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, extra_init_schedule=cc)
        for sc in (cc, cc_repack, cc_split, bi, sfm):
            assert verify_schedule(trees, sc, B, True).valid
        ccK, ccXi, lbK = cc.route_count, cc.traversal_cost, lbs.lb_best_prec
        out.append(
            {
                "forest_id": f"{n_comp}_{pmode}_{seed}",
                "n_comp": n_comp,
                "portal_mode": pmode,
                "seed": seed,
                "gamma": gamma,
                "budget": B,
                "lb_vol": lbs.lb_vol,
                "lb_best_prec": lbK,
                "CC_K": ccK,
                "CCRePack_K": cc_repack.route_count, "CCRePack_rhoK": cc_repack.route_count / ccK,
                "CCSplit_K": cc_split.route_count, "CCSplit_rhoK": cc_split.route_count / ccK,
                "BI_K": bi.route_count, "BI_rhoK": bi.route_count / ccK,
                "SFM_K": sfm.route_count, "SFM_xi": sfm.traversal_cost,
                "SFM_rhoK": sfm.route_count / ccK, "SFM_rhoXi": sfm.traversal_cost / ccXi,
                "SFM_gapLB": (sfm.route_count - lbK) / lbK,
                "CC_gapLB": (ccK - lbK) / lbK,
                "split_gain_vs_repack": (cc_repack.route_count - cc_split.route_count) / ccK,
            }
        )
    return out


def run_block5_budget_sweep(workers: int) -> pd.DataFrame:
    tasks = []
    for n_comp in (8, 16, 32):
        for pmode in ("zero", "positive"):
            for s in range(8):
                seed = 500000 + 1000 * n_comp + (0 if pmode == "zero" else 500) + s
                tasks.append((n_comp, pmode, seed))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        nested = list(ex.map(_eval_budget_sweep_forest, tasks))
    rows = [r for sub in nested for r in sub]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "budget_sweep.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Block 6: Multi-Topology + Realistic Municipal Utility Feeder Forests (120 instances)
# ---------------------------------------------------------------------------
def _eval_topo_infra_case(args: Tuple[str, int, int, int]) -> Dict[str, object]:
    family, n_comp, n_nodes, seed = args
    if family == "municipal_feeder":
        trees, B = build_infrastructure_feeder_forest(n_comp, n_nodes, seed, budget_factor=2.35)
    else:
        trees, B = build_topology_forest(family, n_comp, n_nodes, seed, budget_factor=2.25, portal_mode="positive")
    rorders = random_orders_for(trees, seed, 12)
    lbs = compute_lower_bounds(trees, B)
    cc = best_order_component_pdfs(trees, B, rorders)
    cc_repack = repack_no_split_from_schedule(trees, B, cc)
    cc_split = sfm_from_same_start_split_on(trees, B, cc, max_rounds=2, max_candidates=120)
    bi = bicriteria_idfs(trees, B)
    sfm = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, extra_init_schedule=cc)
    np_ffd = noprec_ffd(trees, B)
    for sc in (cc, cc_repack, cc_split, bi, sfm):
        assert verify_schedule(trees, sc, B, True).valid
    assert verify_schedule(trees, np_ffd, B, False).valid

    ccK, ccXi, lbK = cc.route_count, cc.traversal_cost, lbs.lb_best_prec
    return {
        "family": family,
        "n_comp": n_comp,
        "total_vertices": sum(t.n for t in trees),
        "mean_portal": float(np.mean([t.portal_cost for t in trees])),
        "seed": seed,
        "budget": B,
        "lb_vol": lbs.lb_vol,
        "lb_best_prec": lbK,
        "CC_K": ccK, "CC_xi": ccXi, "CC_gapLB": (ccK - lbK) / lbK,
        "CCRePack_K": cc_repack.route_count, "CCRePack_xi": cc_repack.traversal_cost, "CCRePack_rhoK": cc_repack.route_count / ccK,
        "CCSplit_K": cc_split.route_count, "CCSplit_xi": cc_split.traversal_cost, "CCSplit_rhoK": cc_split.route_count / ccK,
        "BI_K": bi.route_count, "BI_xi": bi.traversal_cost, "BI_rhoK": bi.route_count / ccK, "BI_rhoXi": bi.traversal_cost / ccXi,
        "SFM_K": sfm.route_count, "SFM_xi": sfm.traversal_cost,
        "SFM_rhoK": sfm.route_count / ccK, "SFM_rhoXi": sfm.traversal_cost / ccXi,
        "SFM_gapLB": (sfm.route_count - lbK) / lbK,
        "NoPrecFFD_K": np_ffd.route_count, "NoPrecFFD_rhoK": np_ffd.route_count / ccK,
    }


def run_block6_topology_and_infra(workers: int) -> pd.DataFrame:
    tasks = []
    families = ["recursive", "caterpillar", "hub_spoke", "heavy_tail", "municipal_feeder"]
    for fidx, fam in enumerate(families):
        for n_comp, n_nodes in [(8, 16), (16, 18), (32, 20)]:
            for s in range(8):
                seed = 600000 + 10000 * fidx + 100 * n_comp + s
                tasks.append((fam, n_comp, n_nodes, seed))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_topo_infra_case, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "topology_and_infra.csv", index=False)

    # Empirical lambda operational decision demo on municipal_feeder instances
    mf = df[df["family"] == "municipal_feeder"]
    lam_rows = []
    for lam in np.linspace(0, 100, 41):
        j_cc = mf["CC_xi"] + lam * mf["CC_K"]
        j_bi = mf["BI_xi"] + lam * mf["BI_K"]
        j_rp = mf["CCRePack_xi"] + lam * mf["CCRePack_K"]
        j_sfm = mf["SFM_xi"] + lam * mf["SFM_K"]
        lam_rows.append(
            {
                "lambda": float(lam),
                "mean_J_CC": float(j_cc.mean()),
                "mean_J_BI": float(j_bi.mean()),
                "mean_J_RePack": float(j_rp.mean()),
                "mean_J_SFM": float(j_sfm.mean()),
                "rel_saving_SFM_vs_CC_pct": float(100.0 * (1.0 - (j_sfm / j_cc).mean())),
                "rel_saving_SFM_vs_BI_pct": float(100.0 * (1.0 - (j_sfm / j_bi).mean())),
                "sfm_beats_bi_pct": float(100.0 * (j_sfm < j_bi).mean()),
            }
        )
    pd.DataFrame(lam_rows).to_csv(RESULTS / "lambda_decision_demo.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Block 7: Large-Scale Scalability up to n = 64 Components (~1,600 vertices)
# ---------------------------------------------------------------------------
def _eval_scale_case(args: Tuple[int, int, int]) -> Dict[str, object]:
    n_comp, n_nodes, seed = args
    trees, B = build_infrastructure_feeder_forest(n_comp, n_nodes, seed, budget_factor=2.35)
    rorders = random_orders_for(trees, seed, 12)

    t0 = time.perf_counter()
    lbs = compute_lower_bounds(trees, B)
    t_lb = time.perf_counter() - t0

    t0 = time.perf_counter()
    ind = independent_pdfs(trees, B)
    t_ind = time.perf_counter() - t0

    t0 = time.perf_counter()
    cc = best_order_component_pdfs(trees, B, rorders)
    t_cc = time.perf_counter() - t0

    t0 = time.perf_counter()
    bi = bicriteria_idfs(trees, B)
    t_bi = time.perf_counter() - t0

    t0 = time.perf_counter()
    sfm = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, extra_init_schedule=cc)
    t_sfm = time.perf_counter() - t0

    for sc in (ind, cc, bi, sfm):
        assert verify_schedule(trees, sc, B, True).valid

    ccK, lbK = cc.route_count, lbs.lb_best_prec
    return {
        "n_comp": n_comp,
        "total_vertices": sum(t.n for t in trees),
        "total_contour_steps": sum(t.contour().steps for t in trees),
        "seed": seed,
        "budget": B,
        "lb_best_prec": lbK,
        "Ind_K": ind.route_count, "Ind_t": t_ind,
        "CC_K": ccK, "CC_t": t_cc, "CC_gapLB": (ccK - lbK) / lbK,
        "BI_K": bi.route_count, "BI_t": t_bi, "BI_rhoK": bi.route_count / ccK, "BI_gapLB": (bi.route_count - lbK) / lbK,
        "SFM_K": sfm.route_count, "SFM_t": t_sfm, "SFM_rhoK": sfm.route_count / ccK, "SFM_gapLB": (sfm.route_count - lbK) / lbK,
        "LB_t": t_lb,
    }


def run_block7_scalability(workers: int) -> pd.DataFrame:
    tasks = []
    for n_comp in (4, 8, 16, 32, 64):
        for s in range(12):
            tasks.append((n_comp, 24, 700000 + 100 * n_comp + s))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_eval_scale_case, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "scalability_large.csv", index=False)
    return df


def main() -> None:
    t_start = time.perf_counter()
    workers = max(1, min(6, (os.cpu_count() or 4) - 1))
    print(f"Starting full COR Q1 benchmark suite with {workers} workers...", flush=True)

    b1 = run_block1_algebra_and_reductions()
    print(f"[Block 1] Done: {b1}", flush=True)

    b2 = run_block2_analytical()
    print(f"[Block 2] Done: {b2}", flush=True)

    df3 = run_block3_exact_mip(workers)
    med3 = df3[df3["tier"] == "medium"]
    print(
        f"[Block 3] Done: 24 small (100% DAG==MIP) + {len(med3)} medium | "
        f"IDFS-MIP opt={100*(med3['mip_prec_status']=='OPTIMAL').mean():.1f}%, "
        f"NoPrec-MIP opt={100*(med3['mip_noprec_status']=='OPTIMAL').mean():.1f}%, "
        f"mean PoP={med3['PoP_K_ratio'].mean():.4f} (max={med3['PoP_K_ratio'].max():.4f}), "
        f"SFM mean GapK={med3['gapK_SFM'].mean():.4f}, DFF>Vol={(med3['dff_tighter_than_vol'].mean()*100):.1f}%",
        flush=True,
    )

    df4 = run_block4_ablation(workers)
    print(
        f"[Block 4] Done: {len(df4)} ablation instances | "
        f"rhoK: CCRePack={df4['CCRePack_rhoK'].mean():.4f}, CCSplit={df4['CCSplit_rhoK'].mean():.4f}, "
        f"BI={df4['BI_rhoK'].mean():.4f}, RootSplit={df4['RootSplit_rhoK'].mean():.4f}, "
        f"NoMerge={df4['NoMerge_rhoK'].mean():.4f}, SFM={df4['SFM_rhoK'].mean():.4f} | "
        f"Wilcoxon(CCSplit vs CCRePack) p={paired_wilcoxon_p(df4['CCSplit_K'], df4['CCRePack_K']):.3e}",
        flush=True,
    )

    df5 = run_block5_budget_sweep(workers)
    for g, grp in df5.groupby("gamma"):
        print(
            f"  [Block 5] gamma={g:.2f}: CCRePack={grp['CCRePack_rhoK'].mean():.4f}, "
            f"CCSplit={grp['CCSplit_rhoK'].mean():.4f}, SFM={grp['SFM_rhoK'].mean():.4f}, "
            f"SFM_gapLB={grp['SFM_gapLB'].mean():.4f}",
            flush=True,
        )

    df6 = run_block6_topology_and_infra(workers)
    for fam, grp in df6.groupby("family"):
        print(
            f"  [Block 6] {fam:16s}: CCRePack={grp['CCRePack_rhoK'].mean():.4f}, "
            f"CCSplit={grp['CCSplit_rhoK'].mean():.4f}, BI={grp['BI_rhoK'].mean():.4f}, "
            f"SFM={grp['SFM_rhoK'].mean():.4f}, SFM_gapLB={grp['SFM_gapLB'].mean():.4f}",
            flush=True,
        )

    df7 = run_block7_scalability(workers)
    for nc, grp in df7.groupby("n_comp"):
        print(
            f"  [Block 7] n={nc:2d} (V~{grp['total_vertices'].mean():.0f}): "
            f"SFM_rhoK={grp['SFM_rhoK'].mean():.4f}, SFM_gapLB={grp['SFM_gapLB'].mean():.4f}, "
            f"t_LB={grp['LB_t'].mean():.4f}s, t_BI={grp['BI_t'].mean():.4f}s, t_SFM={grp['SFM_t'].mean():.3f}s",
            flush=True,
        )

    # Save master JSON summary for exact LaTeX verification
    summary = {
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "total_benchmark_evals": int(len(df3) + len(df4) + len(df5) + len(df6) + len(df7)),
        "block1": b1,
        "block2": b2,
        "block3_small_count": int((df3["tier"] == "small").sum()),
        "block3_medium_count": int(len(med3)),
        "block3_mip_prec_opt_pct": float(100.0 * (med3["mip_prec_status"] == "OPTIMAL").mean()),
        "block3_mip_noprec_opt_pct": float(100.0 * (med3["mip_noprec_status"] == "OPTIMAL").mean()),
        "block3_pop_mean": float(med3["PoP_K_ratio"].mean()),
        "block3_pop_max": float(med3["PoP_K_ratio"].max()),
        "block3_pop_strict_gt1_pct": float(100.0 * (med3["PoP_K_diff"] > 0).mean()),
        "block3_dff_tighter_pct": float(100.0 * med3["dff_tighter_than_vol"].mean()),
        "block4_count": int(len(df4)),
        "block4_wilcoxon_ccsplit_vs_ccrepack_p": paired_wilcoxon_p(df4["CCSplit_K"], df4["CCRePack_K"]),
        "block4_wilcoxon_sfm_vs_cc_p": paired_wilcoxon_p(df4["SFM_K"], df4["CC_K"]),
        "block5_count": int(len(df5)),
        "block6_count": int(len(df6)),
        "block7_count": int(len(df7)),
    }
    with open(RESULTS / "master_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"ALL 7 BLOCKS COMPLETE in {summary['total_runtime_sec']}s! Total benchmark evals: {summary['total_benchmark_evals']}", flush=True)


if __name__ == "__main__":
    main()
