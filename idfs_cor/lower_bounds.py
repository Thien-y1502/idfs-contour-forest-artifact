from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from .model import WeightedRootedTree


@dataclass(frozen=True)
class LowerBoundResult:
    w_min: int
    lb_vol: int
    lb_comp: int
    lb_dff_u1: int
    lb_dff_u2: int
    lb_dff_u3: int
    lb_dff_u4: int
    lb_best_prec: int
    lb_best_noprec: int


def dff_u(cost: int, budget: int, k: int) -> float:
    """Fekete-Schepers dual-feasible function U^(k)(x) on x = cost / budget in [0, 1]."""
    if cost <= 0:
        return 0.0
    if cost >= budget:
        return 1.0
    # Exact integer divisibility check avoids floating-point rounding bugs at boundaries.
    num = (k + 1) * cost
    if num % budget == 0:
        return cost / budget
    return (num // budget) / k


def _min_transformed_chain_weight(
    tree: WeightedRootedTree, budget: int, weight_fn
) -> float:
    """Shortest path on component feasible arc DAG under arbitrary arc weight_fn(cost)."""
    L = tree.contour().steps
    dp: List[float] = [math.inf] * (L + 1)
    dp[0] = 0.0
    for p in range(L):
        base = dp[p]
        if base == math.inf:
            continue
        for q in range(p + 1, L + 1):
            c = tree.module_cost(p, q)
            if c <= budget:
                val = base + weight_fn(c)
                if val < dp[q]:
                    dp[q] = val
    if dp[L] == math.inf:
        raise ValueError(f"tree {tree.tree_id} has no feasible contour segmentation under B={budget}")
    return dp[L]


def compute_lower_bounds(
    trees: Sequence[WeightedRootedTree], budget: int
) -> LowerBoundResult:
    """Certified polynomial-time lower bounds for contour-IDFS (with and without precedence).

    Valid for both precedence-constrained and precedence-relaxed models:
      - lb_vol  = ceil(W_min / B)
      - lb_dff  = ceil(sum_i min_seg sum_{M} U^(k)(c(M)) ) for k in {1, 2, 3, 4}
    Valid additionally for precedence-constrained model (by Canonical Route Theorem):
      - lb_comp = max_i kappa_i^* (exact minimum routes to traverse T_i alone)
    """
    w_min = 0
    max_comp_routes = 0
    dff_sums: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    for tree in trees:
        w_min += int(round(_min_transformed_chain_weight(tree, budget, lambda c: float(c))))
        comp_k = int(round(_min_transformed_chain_weight(tree, budget, lambda c: 1.0)))
        if comp_k > max_comp_routes:
            max_comp_routes = comp_k
        for k in (1, 2, 3, 4):
            dff_sums[k] += _min_transformed_chain_weight(
                tree, budget, lambda c, kk=k: dff_u(c, budget, kk)
            )

    eps = 1e-9
    lb_vol = math.ceil(w_min / budget - eps)
    lb_u1 = math.ceil(dff_sums[1] - eps)
    lb_u2 = math.ceil(dff_sums[2] - eps)
    lb_u3 = math.ceil(dff_sums[3] - eps)
    lb_u4 = math.ceil(dff_sums[4] - eps)
    lb_noprec = max(lb_vol, lb_u1, lb_u2, lb_u3, lb_u4)
    lb_prec = max(lb_noprec, max_comp_routes)

    return LowerBoundResult(
        w_min=w_min,
        lb_vol=lb_vol,
        lb_comp=max_comp_routes,
        lb_dff_u1=lb_u1,
        lb_dff_u2=lb_u2,
        lb_dff_u3=lb_u3,
        lb_dff_u4=lb_u4,
        lb_best_prec=lb_prec,
        lb_best_noprec=lb_noprec,
    )
