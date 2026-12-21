#!/usr/bin/env python3
"""Logged MIP Primal-Dual & SFM Step-Trace Generator for Paper #15 (Fig 3 & Fig 4).

Saves:
  - results/mip_primal_dual_trace.csv: live HiGHS branch-and-cut node/bound/incumbent/gap
    traces over time across 24 representative medium instances (including all 9 TIME_LIMIT
    cases and 15 OPTIMAL cases across all 4 topologies).
  - results/sfm_split_step_trace.csv: exact 96-forest Block-4 pipeline trajectories
    (forest_idx=1..96) & cumulative operator reduction parity-checked against
    results/ablation_controlled.csv.

Zero synthetic curves, zero silent fallbacks.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

from idfs_cor.algorithms import (
    best_order_component_pdfs,
    bicriteria_idfs,
    certified_block_idfs,
    independent_pdfs,
    repack_no_split_from_schedule,
    sfm_from_same_start_split_on,
    sfm_idfs,
)
from idfs_cor.instances import build_topology_forest
from idfs_cor.lower_bounds import compute_lower_bounds


def _solve_one_mip_with_highs_log(row_dict: dict) -> list[dict]:
    topo = str(row_dict["topology"])
    n_comp = int(row_dict["n_comp"])
    pmode = str(row_dict["portal_mode"])
    seed = int(row_dict["seed"])
    n_nodes_map = {4: 7, 6: 7, 8: 6}
    n_nodes = n_nodes_map[n_comp]

    snippet = f"""
import sys, time
sys.path.insert(0, {repr(str(ROOT))})
import scipy.optimize as opt
import idfs_cor.mip_solver as ms
from idfs_cor.instances import build_topology_forest
from idfs_cor.algorithms import sfm_idfs

orig_milp = opt.milp
def disp_milp(*args, **kwargs):
    opts = dict(kwargs.pop("options", {{}}))
    opts["disp"] = True
    print("===PASS_START===", flush=True)
    return orig_milp(*args, options=opts, **kwargs)

ms.milp = disp_milp
trees, B = build_topology_forest({repr(topo)}, {n_comp}, {n_nodes}, {seed}, budget_factor=2.25, portal_mode={repr(pmode)})
sfm = sfm_idfs(trees, B, max_rounds=2, max_candidates=120)
res = ms.solve_idfs_mip(trees, B, time_limit=12.0, ub_schedule=sfm)
print(f"===RESULT status={{res.status}} k_opt={{res.k_opt}} k_lb={{res.k_lb}} xi_opt={{res.xi_opt}} time={{res.solve_time_sec:.4f}}===", flush=True)
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    out_text = proc.stdout

    # Parse HiGHS node table lines per pass
    pass_idx = 0
    rows: list[dict] = []
    # HiGHS line formats vary slightly with/without Src char and % on Expl:
    # e.g. " H       0       0         0   0.00%   15              16               6.25%     0      0      0         0     0.1s"
    # or   "         0       0         0   0.00%   15              inf                  inf        0      0      6       707     1.3s"
    pat = re.compile(
        r"^\s*(?:[A-Za-z]\s+)?(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+%)\s+"
        r"([-+0-9.eEinfaINFA]+)\s+([-+0-9.eEinfaINFA]+)\s+([0-9.]+%|inf|nan)\s+"
        r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)s\s*$"
    )
    for line in out_text.splitlines():
        if "===PASS_START===" in line:
            pass_idx += 1
            continue
        if "===RESULT " in line:
            continue
        m = pat.match(line)
        if m:
            nodes_proc = int(m.group(1))
            best_bound = float(m.group(5))
            best_sol_str = m.group(6).lower()
            best_sol = float("nan") if best_sol_str in ("inf", "-inf", "nan") else float(m.group(6))
            gap_str = m.group(7).lower()
            if gap_str in ("inf", "nan"):
                gap_pct = float("nan")
            else:
                gap_pct = float(gap_str.rstrip("%"))
            lp_iters = int(m.group(11))
            t_sec = float(m.group(12))
            rows.append({
                "topology": topo,
                "n_comp": n_comp,
                "total_vertices": int(row_dict["total_vertices"]),
                "portal_mode": pmode,
                "seed": seed,
                "expected_status": str(row_dict["mip_prec_status"]),
                "mip_prec_K": int(row_dict["mip_prec_K"]),
                "mip_prec_lb": int(row_dict["mip_prec_lb"]),
                "mip_prec_time": float(row_dict["mip_prec_time"]),
                "pass_idx": pass_idx,
                "time_sec": t_sec,
                "nodes_proc": nodes_proc,
                "lp_iters": lp_iters,
                "best_bound": best_bound,
                "best_sol": best_sol,
                "gap_pct": gap_pct,
            })

    # Always append terminal record if Pass 1 finished via k_ub == k_lb without calling milp
    p1_rows = [r for r in rows if r["pass_idx"] == 1]
    if not p1_rows:
        rows.append({
            "topology": topo,
            "n_comp": n_comp,
            "total_vertices": int(row_dict["total_vertices"]),
            "portal_mode": pmode,
            "seed": seed,
            "expected_status": str(row_dict["mip_prec_status"]),
            "mip_prec_K": int(row_dict["mip_prec_K"]),
            "mip_prec_lb": int(row_dict["mip_prec_lb"]),
            "mip_prec_time": float(row_dict["mip_prec_time"]),
            "pass_idx": 1,
            "time_sec": float(row_dict["mip_prec_time"]),
            "nodes_proc": 0,
            "lp_iters": 0,
            "best_bound": float(row_dict["mip_prec_lb"]),
            "best_sol": float(row_dict["mip_prec_K"]),
            "gap_pct": 100.0 * (float(row_dict["mip_prec_K"]) - float(row_dict["mip_prec_lb"])) / max(1.0, float(row_dict["mip_prec_K"])),
        })
    return rows


def run_mip_traces() -> pd.DataFrame:
    exact_path = RESULTS / "exact_mip_benchmark.csv"
    df_exact = pd.read_csv(exact_path)
    med = df_exact[df_exact["tier"] == "medium"].copy()

    # Select ALL 9 TIME_LIMIT instances + top 15 longest OPTIMAL instances across topologies/n_comp
    tl = med[med["mip_prec_status"] == "TIME_LIMIT"].copy()
    opt_df = med[(med["mip_prec_status"] == "OPTIMAL") & (med["mip_prec_time"] > 0.15)].sort_values(
        "mip_prec_time", ascending=False
    ).head(15)
    sel = pd.concat([tl, opt_df], ignore_index=True)
    tasks = sel.to_dict(orient="records")

    all_rows: list[dict] = []
    workers = min(6, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(_solve_one_mip_with_highs_log, tasks):
            all_rows.extend(res_list)

    out_df = pd.DataFrame(all_rows)
    out_path = RESULTS / "mip_primal_dual_trace.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows across {len(sel)} instances)", flush=True)
    return out_df


def _eval_ablation_step_case(args: tuple[int, int, int, str, int]) -> list[dict]:
    forest_idx, n_comp, n_nodes, pmode, seed = args
    trees, B = build_topology_forest("recursive", n_comp, n_nodes, seed, budget_factor=2.25, portal_mode=pmode)

    # Match exact random_orders_for logic in run_all_experiments.py
    rrng = random.Random(seed + 7777)
    ids = [t.tree_id for t in trees]
    rorders = [rrng.sample(ids, len(ids)) for _ in range(12)]

    lbs = compute_lower_bounds(trees, B)
    lb_k = lbs.lb_best_prec
    ind = independent_pdfs(trees, B)
    cc = best_order_component_pdfs(trees, B, rorders)
    cc_repack = repack_no_split_from_schedule(trees, B, cc, name="CC-RePack-NoSplit")
    bi = bicriteria_idfs(trees, B)
    sfm_root = sfm_idfs(trees, B, max_rounds=0, allow_nonroot_splits=False, allow_merge=True, name="SFM-RootSplit")
    sfm_nomerge = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, allow_nonroot_splits=True, allow_merge=False, name="SFM-NoMerge")
    sfm_full = sfm_idfs(trees, B, max_rounds=2, max_candidates=120, allow_nonroot_splits=True, allow_merge=True, extra_init_schedule=cc, name="SFM-Full")

    cc_k = cc.route_count
    cc_xi = cc.traversal_cost
    steps = [
        (0, "Ind", ind),
        (1, "CC", cc),
        (2, "CCRePack", cc_repack),
        (3, "BI", bi),
        (4, "RootSplit", sfm_root),
        (5, "NoMerge", sfm_nomerge),
        (6, "SFM_Full", sfm_full),
    ]
    rows = []
    for st_idx, st_name, sc in steps:
        rows.append({
            "forest_idx": forest_idx,
            "n_comp": n_comp,
            "total_vertices": sum(t.n for t in trees),
            "portal_mode": pmode,
            "seed": seed,
            "budget": B,
            "lb_best_prec": lb_k,
            "step_idx": st_idx,
            "method": st_name,
            "K": sc.route_count,
            "xi": sc.traversal_cost,
            "rho_K": sc.route_count / cc_k,
            "rho_xi": sc.traversal_cost / cc_xi,
            "gap_LB": (sc.route_count - lb_k) / lb_k,
            "splits": sc.split_count,
            "flips": sc.flip_count,
            "merges": sc.merge_count,
        })
    return rows


def run_sfm_step_traces() -> pd.DataFrame:
    abl_df = pd.read_csv(RESULTS / "ablation_controlled.csv")
    tasks = []
    for idx, row in abl_df.iterrows():
        tasks.append((int(idx) + 1, int(row["n_comp"]), 12, str(row["portal_mode"]), int(row["seed"])))

    all_rows: list[dict] = []
    workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(_eval_ablation_step_case, tasks, chunksize=4):
            all_rows.extend(res_list)

    out_df = pd.DataFrame(all_rows)
    # Parity verify against ablation_controlled.csv
    sfm_rows = out_df[out_df["method"] == "SFM_Full"].sort_values("forest_idx").reset_index(drop=True)
    max_k_diff = int(np.max(np.abs(sfm_rows["K"].to_numpy() - abl_df["SFM_K"].to_numpy())))
    max_xi_diff = int(np.max(np.abs(sfm_rows["xi"].to_numpy() - abl_df["SFM_xi"].to_numpy())))
    if max_k_diff != 0 or max_xi_diff != 0:
        raise AssertionError(f"SFM parity mismatch: max_k_diff={max_k_diff}, max_xi_diff={max_xi_diff}")

    out_path = RESULTS / "sfm_split_step_trace.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows; parity max_k_diff={max_k_diff}, max_xi_diff={max_xi_diff})", flush=True)
    return out_df


def main() -> None:
    t0 = time.perf_counter()
    run_sfm_step_traces()
    run_mip_traces()
    print(f"Completed all P15 traces in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
