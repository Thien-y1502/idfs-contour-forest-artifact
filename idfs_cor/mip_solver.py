from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .algorithms import assign_ranks, bicriteria_idfs, noprec_ffd, sfm_idfs
from .lower_bounds import compute_lower_bounds
from .model import Module, Route, Schedule, WeightedRootedTree
from .verify import verify_schedule


@dataclass
class MIPResult:
    status: str  # "OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "ERROR"
    k_opt: Optional[int]
    k_lb: int
    xi_opt: Optional[int]
    solve_time_sec: float
    pass1_time_sec: float
    pass2_time_sec: float
    num_vars: int
    num_constrs: int
    schedule: Optional[Schedule]


def _feasible_arcs(tree: WeightedRootedTree, budget: int) -> List[Tuple[int, int, int]]:
    L = tree.contour().steps
    arcs: List[Tuple[int, int, int]] = []
    for p in range(L):
        for q in range(p + 1, L + 1):
            c = tree.module_cost(p, q)
            if c <= budget:
                arcs.append((p, q, c))
    return arcs


def _min_steps_bounds(L: int, arcs: Sequence[Tuple[int, int, int]]) -> Tuple[List[int], List[int]]:
    """Shortest hop distance from 0 to v, and from v to L, in component feasible arc DAG."""
    fwd = [10**9] * (L + 1)
    fwd[0] = 0
    by_p: Dict[int, List[int]] = {v: [] for v in range(L + 1)}
    by_q: Dict[int, List[int]] = {v: [] for v in range(L + 1)}
    for p, q, _ in arcs:
        by_p[p].append(q)
        by_q[q].append(p)
    for p in range(L):
        if fwd[p] < 10**9:
            for q in by_p[p]:
                if fwd[p] + 1 < fwd[q]:
                    fwd[q] = fwd[p] + 1
    bwd = [10**9] * (L + 1)
    bwd[L] = 0
    for q in range(L, 0, -1):
        if bwd[q] < 10**9:
            for p in by_q[q]:
                if bwd[q] + 1 < bwd[p]:
                    bwd[p] = bwd[q] + 1
    return fwd, bwd


def _build_layered_precedence_mip(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    k_ub: int,
    k_lb: int,
    fix_all_routes: bool = False,
):
    """Build exact route-layered network-flow MIP with contour precedence (Canonical Route Theorem)."""
    # Variable ordering:
    #   [0 .. k_ub-1]: y_k in {0, 1} for route layer k = 1..k_ub
    #   followed by active arc vars x_{i,p,q,k} and idle vars z_{i,v,k}
    y_idx = list(range(k_ub))
    var_count = k_ub
    x_vars: List[Tuple[int, int, int, int, int, int]] = []  # (var_id, tree_idx, p, q, cost, k)
    z_vars: List[Tuple[int, int, int, int]] = []  # (var_id, tree_idx, v, k)

    # Track incoming / outgoing variables at each reachable state (tree_idx, v, layer_after_k)
    in_vars: Dict[Tuple[int, int, int], List[int]] = {}
    out_vars: Dict[Tuple[int, int, int], List[int]] = {}

    for ti, tree in enumerate(trees):
        L = tree.contour().steps
        arcs = _feasible_arcs(tree, budget)
        fwd, bwd = _min_steps_bounds(L, arcs)
        if fwd[L] > k_ub:
            raise ValueError(f"k_ub={k_ub} is infeasible for tree {tree.tree_id} (needs {fwd[L]})")

        def state_ok(v: int, layer: int) -> bool:
            return fwd[v] <= layer and layer + bwd[v] <= k_ub

        for k in range(1, k_ub + 1):
            # Active arcs from (v=p, layer=k-1) to (v=q, layer=k)
            for p, q, c in arcs:
                if state_ok(p, k - 1) and state_ok(q, k):
                    vid = var_count
                    var_count += 1
                    x_vars.append((vid, ti, p, q, c, k))
                    out_vars.setdefault((ti, p, k - 1), []).append(vid)
                    in_vars.setdefault((ti, q, k), []).append(vid)
            # Idle arcs from (v, layer=k-1) to (v, layer=k)
            for v in range(L + 1):
                if state_ok(v, k - 1) and state_ok(v, k):
                    vid = var_count
                    var_count += 1
                    z_vars.append((vid, ti, v, k))
                    out_vars.setdefault((ti, v, k - 1), []).append(vid)
                    in_vars.setdefault((ti, v, k), []).append(vid)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    lb_c: List[float] = []
    ub_c: List[float] = []
    row_id = 0

    # 1. Flow conservation for every component
    for ti, tree in enumerate(trees):
        L = tree.contour().steps
        # Source (ti, 0, 0): out == 1
        for vid in out_vars.get((ti, 0, 0), []):
            rows.append(row_id)
            cols.append(vid)
            vals.append(1.0)
        lb_c.append(1.0)
        ub_c.append(1.0)
        row_id += 1

        # Intermediate layers k = 1 .. k_ub - 1
        for k in range(1, k_ub):
            for v in range(L + 1):
                ins = in_vars.get((ti, v, k), [])
                outs = out_vars.get((ti, v, k), [])
                if not ins and not outs:
                    continue
                for vid in ins:
                    rows.append(row_id)
                    cols.append(vid)
                    vals.append(1.0)
                for vid in outs:
                    rows.append(row_id)
                    cols.append(vid)
                    vals.append(-1.0)
                lb_c.append(0.0)
                ub_c.append(0.0)
                row_id += 1

        # Sink (ti, L, k_ub): in == 1
        for vid in in_vars.get((ti, L, k_ub), []):
            rows.append(row_id)
            cols.append(vid)
            vals.append(1.0)
        lb_c.append(1.0)
        ub_c.append(1.0)
        row_id += 1

    # 2. Route capacity constraints: sum c*x - B*y_k <= 0
    x_by_k: Dict[int, List[Tuple[int, int]]] = {k: [] for k in range(1, k_ub + 1)}
    for vid, ti, p, q, c, k in x_vars:
        x_by_k[k].append((vid, c))
    for k in range(1, k_ub + 1):
        for vid, c in x_by_k[k]:
            rows.append(row_id)
            cols.append(vid)
            vals.append(float(c))
        rows.append(row_id)
        cols.append(y_idx[k - 1])
        vals.append(float(-budget))
        lb_c.append(-np.inf)
        ub_c.append(0.0)
        row_id += 1

    # 3. Symmetry breaking on routes: y_k - y_{k+1} >= 0
    if not fix_all_routes:
        for k in range(1, k_ub):
            rows.append(row_id)
            cols.append(y_idx[k - 1])
            vals.append(1.0)
            rows.append(row_id)
            cols.append(y_idx[k])
            vals.append(-1.0)
            lb_c.append(0.0)
            ub_c.append(np.inf)
            row_id += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, var_count))
    lb_v = np.zeros(var_count, dtype=float)
    ub_v = np.ones(var_count, dtype=float)
    if fix_all_routes:
        for k in range(k_ub):
            lb_v[y_idx[k]] = 1.0
            ub_v[y_idx[k]] = 1.0
    else:
        for k in range(min(k_lb, k_ub)):
            lb_v[y_idx[k]] = 1.0

    integrality = np.ones(var_count, dtype=int)
    return A, lb_c, ub_c, lb_v, ub_v, integrality, y_idx, x_vars


def _reconstruct_schedule_from_x(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    k_ub: int,
    sol_x: np.ndarray,
    x_vars: Sequence[Tuple[int, int, int, int, int, int]],
    name: str,
    precedence_enforced: bool,
) -> Schedule:
    by_route: Dict[int, List[Module]] = {k: [] for k in range(1, k_ub + 1)}
    for vid, ti, p, q, c, k in x_vars:
        if sol_x[vid] > 0.5:
            by_route[k].append(Module(trees[ti].tree_id, p, q, c, source="mip"))
    routes: List[Route] = []
    for k in range(1, k_ub + 1):
        if by_route[k]:
            routes.append(Route(by_route[k], budget))
    assign_ranks(routes)
    return Schedule(routes, name=name, precedence_enforced=precedence_enforced)


def solve_idfs_mip(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    time_limit: float = 20.0,
    ub_schedule: Schedule | None = None,
) -> MIPResult:
    """Exact Two-Pass Lexicographic HiGHS MIP for Precedence-Constrained Contour-IDFS."""
    t0 = time.perf_counter()
    lbs = compute_lower_bounds(trees, budget)
    k_lb = lbs.lb_best_prec
    if ub_schedule is None:
        ub_schedule = sfm_idfs(trees, budget, max_rounds=2, max_candidates=120)
    k_ub = ub_schedule.route_count

    # Pass 1: Minimize route count K
    t1 = time.perf_counter()
    if k_ub == k_lb:
        k_star = k_lb
        pass1_status = "OPTIMAL"
        p1_vars = 0
        p1_constrs = 0
        pass1_time = time.perf_counter() - t1
        k_lb_proved = k_lb
    else:
        A, lb_c, ub_c, lb_v, ub_v, integrality, y_idx, x_vars = _build_layered_precedence_mip(
            trees, budget, k_ub=k_ub, k_lb=k_lb, fix_all_routes=False
        )
        p1_vars = A.shape[1]
        p1_constrs = A.shape[0]
        c_obj = np.zeros(p1_vars, dtype=float)
        for k in range(k_ub):
            c_obj[y_idx[k]] = 1.0
        res1 = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb_v, ub_v),
            constraints=LinearConstraint(A, lb_c, ub_c),
            options={"time_limit": float(time_limit) * 0.65, "mip_rel_gap": 0.0},
        )
        pass1_time = time.perf_counter() - t1
        if res1.status == 0 and res1.x is not None:
            k_star = int(round(res1.fun))
            k_lb_proved = k_star
            pass1_status = "OPTIMAL"
        elif res1.x is not None:
            k_star = min(k_ub, int(round(res1.fun)))
            k_lb_proved = max(k_lb, int(math.ceil(getattr(res1, "mip_dual_bound", k_lb) - 1e-6)))
            pass1_status = "TIME_LIMIT"
        else:
            k_star = k_ub
            k_lb_proved = k_lb
            pass1_status = "TIME_LIMIT"

    # Pass 2: Fix K = k_star and minimize traversal cost xi
    t2 = time.perf_counter()
    rem_time = max(1.0, float(time_limit) - (time.perf_counter() - t0))
    A2, lb_c2, ub_c2, lb_v2, ub_v2, integrality2, y_idx2, x_vars2 = _build_layered_precedence_mip(
        trees, budget, k_ub=k_star, k_lb=k_star, fix_all_routes=True
    )
    c_obj2 = np.zeros(A2.shape[1], dtype=float)
    for vid, ti, p, q, cost, k in x_vars2:
        c_obj2[vid] = float(cost)

    res2 = milp(
        c=c_obj2,
        integrality=integrality2,
        bounds=Bounds(lb_v2, ub_v2),
        constraints=LinearConstraint(A2, lb_c2, ub_c2),
        options={"time_limit": rem_time, "mip_rel_gap": 0.0},
    )
    pass2_time = time.perf_counter() - t2
    total_time = time.perf_counter() - t0

    sched: Optional[Schedule] = None
    xi_opt: Optional[int] = None
    if res2.x is not None:
        sched = _reconstruct_schedule_from_x(
            trees, budget, k_star, res2.x, x_vars2, name="IDFS-MIP", precedence_enforced=True
        )
        rep = verify_schedule(trees, sched, budget, require_precedence=True)
        if not rep.valid:
            raise AssertionError(f"IDFS-MIP returned invalid schedule: {rep.errors}")
        xi_opt = sched.traversal_cost
        k_star = sched.route_count
    elif ub_schedule.route_count == k_star:
        sched = ub_schedule.copy(name="IDFS-MIP-fallback")
        xi_opt = sched.traversal_cost

    final_status = "OPTIMAL" if (pass1_status == "OPTIMAL" and res2.status == 0) else "TIME_LIMIT"
    return MIPResult(
        status=final_status,
        k_opt=k_star,
        k_lb=k_lb_proved,
        xi_opt=xi_opt,
        solve_time_sec=total_time,
        pass1_time_sec=pass1_time,
        pass2_time_sec=pass2_time,
        num_vars=max(p1_vars, A2.shape[1]),
        num_constrs=max(p1_constrs, A2.shape[0]),
        schedule=sched,
    )


def _build_noprec_mip(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    k_ub: int,
    k_lb: int,
    fix_all_routes: bool = False,
):
    """Exact Fragment-Flow Bin-Assignment MIP WITHOUT contour precedence constraints."""
    # Variables:
    #   y_k (k=1..k_ub)
    #   u_{i,p,q} (component flow arc selected)
    #   x_{i,p,q,k} (selected arc assigned to bin k)
    y_idx = list(range(k_ub))
    var_count = k_ub
    u_vars: List[Tuple[int, int, int, int, int]] = []  # (vid, ti, p, q, c)
    x_vars: List[Tuple[int, int, int, int, int, int]] = []  # (vid, ti, p, q, c, k)

    u_out: Dict[Tuple[int, int], List[int]] = {}
    u_in: Dict[Tuple[int, int], List[int]] = {}
    u_to_x: Dict[int, List[int]] = {}

    for ti, tree in enumerate(trees):
        arcs = _feasible_arcs(tree, budget)
        for p, q, c in arcs:
            uid = var_count
            var_count += 1
            u_vars.append((uid, ti, p, q, c))
            u_out.setdefault((ti, p), []).append(uid)
            u_in.setdefault((ti, q), []).append(uid)
            x_list = []
            for k in range(1, k_ub + 1):
                xid = var_count
                var_count += 1
                x_vars.append((xid, ti, p, q, c, k))
                x_list.append(xid)
            u_to_x[uid] = x_list

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    lb_c: List[float] = []
    ub_c: List[float] = []
    row_id = 0

    # 1. Component 1D flow conservation on u_{i,p,q}
    for ti, tree in enumerate(trees):
        L = tree.contour().steps
        for v in range(L + 1):
            ins = u_in.get((ti, v), [])
            outs = u_out.get((ti, v), [])
            for vid in outs:
                rows.append(row_id)
                cols.append(vid)
                vals.append(1.0)
            for vid in ins:
                rows.append(row_id)
                cols.append(vid)
                vals.append(-1.0)
            rhs = 1.0 if v == 0 else (-1.0 if v == L else 0.0)
            lb_c.append(rhs)
            ub_c.append(rhs)
            row_id += 1

    # 2. Linking sum_k x_{i,p,q,k} - u_{i,p,q} == 0
    for uid, _, _, _, _ in u_vars:
        for xid in u_to_x[uid]:
            rows.append(row_id)
            cols.append(xid)
            vals.append(1.0)
        rows.append(row_id)
        cols.append(uid)
        vals.append(-1.0)
        lb_c.append(0.0)
        ub_c.append(0.0)
        row_id += 1

    # 3. Bin capacities: sum c*x_{.,k} - B*y_k <= 0
    x_by_k: Dict[int, List[Tuple[int, int]]] = {k: [] for k in range(1, k_ub + 1)}
    for xid, ti, p, q, c, k in x_vars:
        x_by_k[k].append((xid, c))
    for k in range(1, k_ub + 1):
        for xid, c in x_by_k[k]:
            rows.append(row_id)
            cols.append(xid)
            vals.append(float(c))
        rows.append(row_id)
        cols.append(y_idx[k - 1])
        vals.append(float(-budget))
        lb_c.append(-np.inf)
        ub_c.append(0.0)
        row_id += 1

    # 4. Symmetry breaking: y_k >= y_{k+1} and route load_k >= load_{k+1}
    if not fix_all_routes:
        for k in range(1, k_ub):
            rows.append(row_id)
            cols.append(y_idx[k - 1])
            vals.append(1.0)
            rows.append(row_id)
            cols.append(y_idx[k])
            vals.append(-1.0)
            lb_c.append(0.0)
            ub_c.append(np.inf)
            row_id += 1
    for k in range(1, k_ub):
        for xid, c in x_by_k[k]:
            rows.append(row_id)
            cols.append(xid)
            vals.append(float(c))
        for xid, c in x_by_k[k + 1]:
            rows.append(row_id)
            cols.append(xid)
            vals.append(float(-c))
        lb_c.append(0.0)
        ub_c.append(np.inf)
        row_id += 1

    A = csc_matrix((vals, (rows, cols)), shape=(row_id, var_count))
    lb_v = np.zeros(var_count, dtype=float)
    ub_v = np.ones(var_count, dtype=float)
    if fix_all_routes:
        for k in range(k_ub):
            lb_v[y_idx[k]] = 1.0
            ub_v[y_idx[k]] = 1.0
    else:
        for k in range(min(k_lb, k_ub)):
            lb_v[y_idx[k]] = 1.0

    integrality = np.ones(var_count, dtype=int)
    return A, lb_c, ub_c, lb_v, ub_v, integrality, y_idx, u_vars, x_vars


def solve_noprec_mip(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    time_limit: float = 20.0,
    ub_schedule: Schedule | None = None,
) -> MIPResult:
    """Exact Two-Pass Lexicographic HiGHS MIP WITHOUT Precedence (Price-of-Precedence benchmark)."""
    t0 = time.perf_counter()
    lbs = compute_lower_bounds(trees, budget)
    k_lb = lbs.lb_best_noprec
    if ub_schedule is None:
        ub_schedule = noprec_ffd(trees, budget)
    k_ub = ub_schedule.route_count

    t1 = time.perf_counter()
    if k_ub == k_lb:
        k_star = k_lb
        k_lb_proved = k_lb
        pass1_status = "OPTIMAL"
        p1_vars = 0
        p1_constrs = 0
        pass1_time = time.perf_counter() - t1
    else:
        A, lb_c, ub_c, lb_v, ub_v, integrality, y_idx, u_vars, x_vars = _build_noprec_mip(
            trees, budget, k_ub=k_ub, k_lb=k_lb, fix_all_routes=False
        )
        p1_vars = A.shape[1]
        p1_constrs = A.shape[0]
        c_obj = np.zeros(p1_vars, dtype=float)
        for k in range(k_ub):
            c_obj[y_idx[k]] = 1.0
        res1 = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb_v, ub_v),
            constraints=LinearConstraint(A, lb_c, ub_c),
            options={"time_limit": float(time_limit) * 0.65, "mip_rel_gap": 0.0},
        )
        pass1_time = time.perf_counter() - t1
        if res1.status == 0 and res1.x is not None:
            k_star = int(round(res1.fun))
            k_lb_proved = k_star
            pass1_status = "OPTIMAL"
        elif res1.x is not None:
            k_star = min(k_ub, int(round(res1.fun)))
            k_lb_proved = max(k_lb, int(math.ceil(getattr(res1, "mip_dual_bound", k_lb) - 1e-6)))
            pass1_status = "TIME_LIMIT"
        else:
            k_star = k_ub
            k_lb_proved = k_lb
            pass1_status = "TIME_LIMIT"

    t2 = time.perf_counter()
    rem_time = max(1.0, float(time_limit) - (time.perf_counter() - t0))
    A2, lb_c2, ub_c2, lb_v2, ub_v2, integrality2, y_idx2, u_vars2, x_vars2 = _build_noprec_mip(
        trees, budget, k_ub=k_star, k_lb=k_star, fix_all_routes=True
    )
    c_obj2 = np.zeros(A2.shape[1], dtype=float)
    for uid, _, _, _, cost in u_vars2:
        c_obj2[uid] = float(cost)
    res2 = milp(
        c=c_obj2,
        integrality=integrality2,
        bounds=Bounds(lb_v2, ub_v2),
        constraints=LinearConstraint(A2, lb_c2, ub_c2),
        options={"time_limit": rem_time, "mip_rel_gap": 0.0},
    )
    pass2_time = time.perf_counter() - t2
    total_time = time.perf_counter() - t0

    sched: Optional[Schedule] = None
    xi_opt: Optional[int] = None
    if res2.x is not None:
        sched = _reconstruct_schedule_from_x(
            trees, budget, k_star, res2.x, x_vars2, name="NoPrec-MIP", precedence_enforced=False
        )
        rep = verify_schedule(trees, sched, budget, require_precedence=False)
        if not rep.valid:
            raise AssertionError(f"NoPrec-MIP returned invalid schedule: {rep.errors}")
        xi_opt = sched.traversal_cost
        k_star = sched.route_count
    elif ub_schedule.route_count == k_star:
        sched = ub_schedule.copy(name="NoPrec-MIP-fallback")
        xi_opt = sched.traversal_cost

    final_status = "OPTIMAL" if (pass1_status == "OPTIMAL" and res2.status == 0) else "TIME_LIMIT"
    return MIPResult(
        status=final_status,
        k_opt=k_star,
        k_lb=k_lb_proved,
        xi_opt=xi_opt,
        solve_time_sec=total_time,
        pass1_time_sec=pass1_time,
        pass2_time_sec=pass2_time,
        num_vars=max(p1_vars, A2.shape[1]),
        num_constrs=max(p1_constrs, A2.shape[0]),
        schedule=sched,
    )
