from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Dict, List, Sequence, Tuple

from .model import Schedule, WeightedRootedTree


@dataclass
class VerificationReport:
    valid: bool
    errors: List[str]


def verify_schedule(
    trees: Sequence[WeightedRootedTree],
    schedule: Schedule,
    budget: int,
    require_precedence: bool = True,
) -> VerificationReport:
    """Independent schedule verifier for generalized portal-cost contour IDFS."""
    errors: List[str] = []
    tree_map = {tree.tree_id: tree for tree in trees}
    intervals: Dict[int, List[Tuple[int, int, int]]] = {tree.tree_id: [] for tree in trees}

    for ri, route in enumerate(schedule.routes):
        if not route.modules:
            errors.append(f"route {ri}: empty route in schedule")
            continue
        computed = 0
        for module in route.modules:
            tree = tree_map.get(module.tree_id)
            if tree is None:
                errors.append(f"route {ri}: unknown tree {module.tree_id}")
                continue
            if not (0 <= module.p < module.q <= tree.contour().steps):
                errors.append(f"route {ri}: invalid interval [{module.p},{module.q}]")
                continue
            expected = tree.module_cost(module.p, module.q)
            if expected != module.cost:
                errors.append(
                    f"route {ri}: module cost mismatch {module.cost} != {expected}"
                )
            computed += expected
            intervals[module.tree_id].append((module.p, module.q, ri))
        if computed > budget:
            errors.append(f"route {ri}: load {computed} exceeds budget {budget}")
        if computed != route.load:
            errors.append(f"route {ri}: stored load mismatch {route.load} != {computed}")

    for tree in trees:
        ordered = sorted(intervals[tree.tree_id], key=lambda item: (item[0], item[1]))
        cursor = 0
        previous_route = -1
        for p, q, route_index in ordered:
            if p != cursor:
                errors.append(
                    f"tree {tree.tree_id}: contour gap or overlap at {cursor}, got [{p},{q}]"
                )
                break
            if require_precedence and route_index < previous_route:
                errors.append(
                    f"tree {tree.tree_id}: local contour order reversed between routes "
                    f"{previous_route} and {route_index}"
                )
                break
            cursor = q
            previous_route = route_index
        if cursor != tree.contour().steps:
            errors.append(
                f"tree {tree.tree_id}: contour coverage ends at {cursor}, expected {tree.contour().steps}"
            )

    return VerificationReport(not errors, errors)


def interval_multiplicities(tree: WeightedRootedTree, p: int, q: int) -> Counter[int]:
    contour = tree.contour()
    return Counter(contour.edge_ids[p:q])


def verify_interval_formula(tree: WeightedRootedTree, p: int, q: int) -> List[str]:
    errors: List[str] = []
    contour = tree.contour()
    mult = interval_multiplicities(tree, p, q)
    if any(value not in (1, 2) for value in mult.values()):
        errors.append("an interval edge multiplicity is not one or two")
    a = contour.vertices[p]
    b = contour.vertices[q]
    path = set(tree.path_edge_ids(a, b))
    once = {eid for eid, count in mult.items() if count == 1}
    if once != path:
        errors.append(f"single-traversal edges {once} differ from boundary path {path}")
    support_weight = sum(tree.edge_weight(eid) for eid in mult)
    expected_internal = 2 * support_weight - tree.distance(a, b)
    observed_internal = contour.interval_length(p, q)
    if expected_internal != observed_internal:
        errors.append(f"two-boundary formula mismatch {expected_internal} != {observed_internal}")
    reverse_expected = tree.depot_depth(b) + observed_internal + tree.depot_depth(a)
    if reverse_expected != tree.module_cost(p, q):
        errors.append("flip symmetry failed under portal cost")
    return errors


def brute_force_open_postman(
    tree: WeightedRootedTree, edge_ids: Sequence[int], start: int, end: int
) -> int:
    edge_ids = list(edge_ids)
    index = {eid: bit for bit, eid in enumerate(edge_ids)}
    target = (1 << len(edge_ids)) - 1
    adjacency: Dict[int, List[Tuple[int, int, int]]] = {v: [] for v in range(tree.n)}
    for eid in edge_ids:
        u, v = tree.edge_endpoints(eid)
        w = tree.edge_weight(eid)
        adjacency[u].append((v, eid, w))
        adjacency[v].append((u, eid, w))
    queue: List[Tuple[int, int, int]] = [(0, start, 0)]
    dist = {(start, 0): 0}
    while queue:
        cost, v, mask = heappop(queue)
        if cost != dist[(v, mask)]:
            continue
        if v == end and mask == target:
            return cost
        for u, eid, w in adjacency[v]:
            next_mask = mask | (1 << index[eid])
            candidate = cost + w
            state = (u, next_mask)
            if candidate < dist.get(state, 10**18):
                dist[state] = candidate
                heappush(queue, (candidate, u, next_mask))
    raise ValueError("no open postman walk exists")
