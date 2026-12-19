from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import inf
from typing import Dict, List, Sequence, Tuple

from .model import Module, Route, Schedule, WeightedRootedTree


def assign_ranks(routes: List[Route]) -> None:
    by_tree: Dict[int, List[Module]] = {}
    for route in routes:
        for module in route.modules:
            by_tree.setdefault(module.tree_id, []).append(module)
    for modules in by_tree.values():
        modules.sort(key=lambda m: (m.p, m.q))
        for rank, module in enumerate(modules):
            module.rank = rank


def extract_chains_from_schedule(schedule: Schedule) -> Dict[int, List[Module]]:
    """Extract ordered component chains from any feasible schedule without splitting."""
    by_tree: Dict[int, List[Module]] = {}
    for route in schedule.routes:
        for m in route.modules:
            by_tree.setdefault(m.tree_id, []).append(m.copy())
    for tid in by_tree:
        by_tree[tid].sort(key=lambda m: (m.p, m.q))
        for r, m in enumerate(by_tree[tid]):
            m.rank = r
    return by_tree


def local_pdfs_modules(tree: WeightedRootedTree, budget: int) -> List[Module]:
    contour = tree.contour()
    p = 0
    modules: List[Module] = []
    rank = 0
    while p < contour.steps:
        best = p
        for q in range(p + 1, contour.steps + 1):
            if tree.module_cost(p, q) <= budget:
                best = q
        if best == p:
            raise ValueError(
                f"height condition violated for tree {tree.tree_id}: B={budget}, 2*(delta+h)={2*tree.max_depot_depth}"
            )
        modules.append(Module(tree.tree_id, p, best, tree.module_cost(p, best), rank=rank, source="pdfs"))
        rank += 1
        p = best
    return modules


def local_min_cost_modules(tree: WeightedRootedTree, budget: int) -> List[Module]:
    contour = tree.contour()
    L = contour.steps
    best: List[Tuple[float, int]] = [(inf, 10**9)] * (L + 1)
    parent = [-1] * (L + 1)
    best[0] = (0.0, 0)
    for p in range(L):
        if best[p][0] == inf:
            continue
        for q in range(p + 1, L + 1):
            cost = tree.module_cost(p, q)
            if cost > budget:
                continue
            candidate = (best[p][0] + cost, best[p][1] + 1)
            if candidate < best[q]:
                best[q] = candidate
                parent[q] = p
    if parent[L] < 0:
        raise ValueError(f"no feasible contour segmentation for tree {tree.tree_id}")
    cuts = [L]
    q = L
    while q > 0:
        q = parent[q]
        cuts.append(q)
    cuts.reverse()
    modules: List[Module] = []
    for rank, (p, q) in enumerate(zip(cuts, cuts[1:])):
        modules.append(Module(tree.tree_id, p, q, tree.module_cost(p, q), rank=rank, source="mincost"))
    return modules


def independent_pdfs(trees: Sequence[WeightedRootedTree], budget: int) -> Schedule:
    routes: List[Route] = []
    for tree in trees:
        for module in local_pdfs_modules(tree, budget):
            routes.append(Route([module], budget))
    assign_ranks(routes)
    return Schedule(routes, "Independent-PDFS")


def component_contiguous_pdfs(
    trees: Sequence[WeightedRootedTree], budget: int, order: Sequence[int] | None = None
) -> Schedule:
    if order is None:
        order = [t.tree_id for t in trees]
    tree_map = {tree.tree_id: tree for tree in trees}
    ordered = [tree_map[i] for i in order]
    positions = {tree.tree_id: 0 for tree in ordered}
    routes: List[Route] = []
    component_index = 0
    while component_index < len(ordered):
        route_modules: List[Module] = []
        load = 0
        while component_index < len(ordered):
            tree = ordered[component_index]
            p = positions[tree.tree_id]
            L = tree.contour().steps
            if p == L:
                component_index += 1
                continue
            best_q = p
            best_cost = 0
            for q in range(p + 1, L + 1):
                cost = tree.module_cost(p, q)
                if load + cost <= budget:
                    best_q = q
                    best_cost = cost
            if best_q == p:
                break
            route_modules.append(Module(tree.tree_id, p, best_q, best_cost, source="cc-pdfs"))
            load += best_cost
            positions[tree.tree_id] = best_q
            if best_q < L:
                break
            component_index += 1
        if not route_modules:
            raise ValueError("no feasible progress in component-contiguous PDFS")
        routes.append(Route(route_modules, budget))
    assign_ranks(routes)
    return Schedule(routes, "CC-PDFS")


def best_order_component_pdfs(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    random_orders: Sequence[Sequence[int]],
) -> Schedule:
    ids = [tree.tree_id for tree in trees]
    tree_map = {t.tree_id: t for t in trees}
    orders: List[List[int]] = [
        ids,
        sorted(ids, key=lambda i: tree_map[i].mandatory_work, reverse=True),
        sorted(ids, key=lambda i: tree_map[i].max_depot_depth, reverse=True),
        sorted(ids, key=lambda i: tree_map[i].mandatory_work),
    ]
    orders.extend([list(o) for o in random_orders])
    best_schedule: Schedule | None = None
    for order in orders:
        schedule = component_contiguous_pdfs(trees, budget, order)
        if best_schedule is None or (schedule.route_count, schedule.traversal_cost) < (
            best_schedule.route_count,
            best_schedule.traversal_cost,
        ):
            best_schedule = schedule
    assert best_schedule is not None
    best_schedule.name = "Best-order CC-PDFS"
    return best_schedule


def _positions(routes: List[Route]) -> Dict[Tuple[int, int], Tuple[int, int]]:
    pos: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for ri, route in enumerate(routes):
        for mi, module in enumerate(route.modules):
            pos[(module.tree_id, module.rank)] = (ri, mi)
    return pos


def certified_block_idfs(reference: Schedule) -> Schedule:
    routes = [route.copy() for route in reference.routes]
    assign_ranks(routes)
    a = 0
    while a < len(routes):
        while True:
            pos = _positions(routes)
            max_ranks: Dict[int, int] = {}
            for tid, r in pos:
                if r > max_ranks.get(tid, -1):
                    max_ranks[tid] = r
            candidates: List[Tuple[int, int, int, int, Module]] = []
            residual = routes[a].residual
            for b in range(a + 1, len(routes)):
                for module in routes[b].modules:
                    if module.cost > residual:
                        continue
                    new_position = (a, len(routes[a].modules))
                    valid = True
                    rank = module.rank
                    for r in range(rank):
                        if pos[(module.tree_id, r)] >= new_position:
                            valid = False
                            break
                    if not valid:
                        continue
                    for r in range(rank + 1, max_ranks[module.tree_id] + 1):
                        if pos[(module.tree_id, r)] <= new_position:
                            valid = False
                            break
                    if not valid:
                        continue
                    deletion = 1 if len(routes[b].modules) == 1 else 0
                    candidates.append((deletion, module.cost, -b, -module.tree_id, module))
            if not candidates:
                break
            candidates.sort(reverse=True, key=lambda x: x[:4])
            module = candidates[0][4]
            source_index = next(
                i for i, route in enumerate(routes) if any(m is module for m in route.modules)
            )
            routes[a].modules.append(module)
            routes[source_index].modules.remove(module)
            if not routes[source_index].modules:
                del routes[source_index]
                if source_index < a:
                    a -= 1
            assign_ranks(routes)
        a += 1
    return Schedule(routes, "Closed-block IDFS")


def _ready_modules(chains: Dict[int, List[Module]], pointers: Dict[int, int]) -> List[Module]:
    ready: List[Module] = []
    for tree_id, modules in chains.items():
        p = pointers[tree_id]
        if p < len(modules):
            ready.append(modules[p])
    return ready


def ready_next_fit(chains: Dict[int, List[Module]], budget: int, name: str = "Bicriteria IDFS") -> Schedule:
    pointers = {tree_id: 0 for tree_id in chains}
    routes: List[Route] = []
    current: List[Module] = []
    load = 0
    remaining = sum(len(v) for v in chains.values())
    while remaining:
        ready = _ready_modules(chains, pointers)
        fitting = [m for m in ready if m.cost <= budget - load]
        if fitting:
            module = max(fitting, key=lambda m: (m.cost, -m.tree_id))
            current.append(module.copy())
            load += module.cost
            pointers[module.tree_id] += 1
            remaining -= 1
            continue
        if not current:
            raise ValueError("a module exceeds the route budget")
        routes.append(Route(current, budget))
        current = []
        load = 0
    if current:
        routes.append(Route(current, budget))
    assign_ranks(routes)
    return Schedule(routes, name)


def bicriteria_idfs(trees: Sequence[WeightedRootedTree], budget: int) -> Schedule:
    chains = {tree.tree_id: local_min_cost_modules(tree, budget) for tree in trees}
    return ready_next_fit(chains, budget, "Bicriteria IDFS")


def _canonical_merge_route(route: Route, tree_map: Dict[int, WeightedRootedTree]) -> int:
    by_tree: Dict[int, List[Module]] = {}
    for module in route.modules:
        by_tree.setdefault(module.tree_id, []).append(module)
    merged_modules: List[Module] = []
    merge_count = 0
    for tree_id in sorted(by_tree):
        modules = sorted(by_tree[tree_id], key=lambda m: (m.p, m.q))
        current = modules[0].copy()
        for nxt in modules[1:]:
            if current.q == nxt.p:
                tree = tree_map[tree_id]
                current.q = nxt.q
                current.cost = tree.module_cost(current.p, current.q)
                merge_count += 1
            else:
                merged_modules.append(current)
                current = nxt.copy()
        merged_modules.append(current)
    route.modules = merged_modules
    return merge_count


def ready_pack_with_merge(
    chains: Dict[int, List[Module]],
    trees: Sequence[WeightedRootedTree],
    budget: int,
    name: str = "SFM-IDFS",
    allow_merge: bool = True,
    priority_rule: str = "max_load",
) -> Schedule:
    """Precedence-ready cross-component packing with optional canonical same-tree merge."""
    tree_map = {tree.tree_id: tree for tree in trees}
    pointers = {tree_id: 0 for tree_id in chains}
    routes: List[Route] = []
    current = Route([], budget)
    remaining = sum(len(v) for v in chains.values())
    rem_work = {tid: sum(m.cost for m in mods) for tid, mods in chains.items()}
    merges = 0
    while remaining:
        ready = _ready_modules(chains, pointers)
        feasible_choices: List[Tuple[Tuple[float, ...], Module, Route, int]] = []
        for module in ready:
            trial = current.copy()
            trial.modules.append(module.copy())
            trial_merges = _canonical_merge_route(trial, tree_map) if allow_merge else 0
            if trial.load <= budget:
                if priority_rule == "max_load":
                    score = (float(trial.load), float(module.cost), float(-module.tree_id))
                elif priority_rule == "deepest_chain":
                    score = (float(rem_work[module.tree_id]), float(trial.load), float(-module.tree_id))
                elif priority_rule == "merge_first":
                    score = (float(trial_merges), float(trial.load), float(module.cost), float(-module.tree_id))
                else:
                    score = (float(module.cost), float(trial.load), float(-module.tree_id))
                feasible_choices.append((score, module, trial, trial_merges))
        if feasible_choices:
            _, module, trial, trial_merges = max(feasible_choices, key=lambda x: x[0])
            current = trial
            merges += trial_merges
            pointers[module.tree_id] += 1
            rem_work[module.tree_id] -= module.cost
            remaining -= 1
            continue
        if not current.modules:
            raise ValueError("no ready module fits an empty route")
        routes.append(current)
        current = Route([], budget)
    if current.modules:
        routes.append(current)
    assign_ranks(routes)
    return Schedule(routes, name, merge_count=merges)


def _best_repack(
    chains: Dict[int, List[Module]],
    trees: Sequence[WeightedRootedTree],
    budget: int,
    name: str,
    allow_merge: bool = True,
) -> Schedule:
    """Pack fixed chains under three precedence-ready rules (no splitting)."""
    best: Schedule | None = None
    for rule in ("max_load", "deepest_chain", "merge_first"):
        cand = ready_pack_with_merge(chains, trees, budget, name=name, allow_merge=allow_merge, priority_rule=rule)
        if best is None or (cand.route_count, cand.traversal_cost) < (best.route_count, best.traversal_cost):
            best = cand
    assert best is not None
    return best


def _root_return_chains(
    trees: Sequence[WeightedRootedTree], budget: int
) -> Dict[int, List[Module]]:
    chains: Dict[int, List[Module]] = {}
    for tree in trees:
        contour = tree.contour()
        cuts = [0]
        for p in range(1, contour.steps):
            if contour.vertices[p] == tree.root:
                cuts.append(p)
        cuts.append(contour.steps)
        modules: List[Module] = []
        feasible = True
        for p, q in zip(cuts, cuts[1:]):
            cost = tree.module_cost(p, q)
            if cost > budget:
                feasible = False
                break
            modules.append(Module(tree.tree_id, p, q, cost, source="root-return-split"))
        chains[tree.tree_id] = modules if feasible else local_min_cost_modules(tree, budget)
    return chains


def _balanced_split_chains(
    trees: Sequence[WeightedRootedTree], budget: int
) -> Tuple[Dict[int, List[Module]], int]:
    tree_map = {tree.tree_id: tree for tree in trees}
    chains: Dict[int, List[Module]] = {
        tree.tree_id: [m.copy() for m in local_min_cost_modules(tree, budget)] for tree in trees
    }
    split_count = 0
    changed = True
    while changed:
        changed = False
        for tree_id in list(chains):
            tree = tree_map[tree_id]
            rebuilt: List[Module] = []
            for module in chains[tree_id]:
                if module.cost <= budget / 2 or module.q - module.p <= 1:
                    rebuilt.append(module)
                    continue
                candidates: List[Tuple[int, int, int, int]] = []
                for x in range(module.p + 1, module.q):
                    c1 = tree.module_cost(module.p, x)
                    c2 = tree.module_cost(x, module.q)
                    if c1 <= budget and c2 <= budget:
                        candidates.append((max(c1, c2), abs(c1 - c2), x, c1 + c2))
                if not candidates:
                    rebuilt.append(module)
                    continue
                _, _, x, _ = min(candidates)
                left = Module(tree_id, module.p, x, tree.module_cost(module.p, x), orientation=1, source="balanced-split")
                right = Module(tree_id, x, module.q, tree.module_cost(x, module.q), orientation=-1, source="balanced-split-flip")
                rebuilt.extend([left, right])
                split_count += 1
                changed = True
            chains[tree_id] = rebuilt
    return chains, split_count


def _local_split_search(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    start_chains: Dict[int, List[Module]],
    start_schedule: Schedule,
    max_rounds: int,
    max_candidates: int,
    allow_merge: bool,
    name: str,
) -> Schedule:
    """Iterative steepest-descent split-flip-merge search from a specified starting state."""
    tree_map = {tree.tree_id: tree for tree in trees}
    chains = {k: [m.copy() for m in v] for k, v in start_chains.items()}
    best = start_schedule.copy(name=name)
    for _ in range(max_rounds):
        candidate_records: List[Tuple[int, int, int]] = []
        for tree_id, modules in chains.items():
            tree = tree_map[tree_id]
            for index, module in enumerate(modules):
                for x in range(module.p + 1, module.q):
                    c1 = tree.module_cost(module.p, x)
                    c2 = tree.module_cost(x, module.q)
                    if c1 <= budget and c2 <= budget:
                        candidate_records.append((tree_id, index, x))
        if len(candidate_records) > max_candidates:
            stride = max(1, len(candidate_records) // max_candidates)
            candidate_records = candidate_records[::stride][:max_candidates]
        best_candidate = None
        best_key = (best.route_count, best.traversal_cost)
        for tree_id, index, x in candidate_records:
            trial_chains = {k: [m.copy() for m in v] for k, v in chains.items()}
            original = trial_chains[tree_id][index]
            tree = tree_map[tree_id]
            left = Module(tree_id, original.p, x, tree.module_cost(original.p, x), orientation=1, source="split")
            right = Module(tree_id, x, original.q, tree.module_cost(x, original.q), orientation=-1, source="split-flip")
            trial_chains[tree_id][index : index + 1] = [left, right]
            trial = ready_pack_with_merge(trial_chains, trees, budget, name=name, allow_merge=allow_merge)
            key = (trial.route_count, trial.traversal_cost)
            if key < best_key:
                best_key = key
                best_candidate = (trial_chains, trial)
        if best_candidate is None:
            break
        chains, best = best_candidate

    module_counts: Dict[int, int] = {}
    flip_count = 0
    for route in best.routes:
        for module in route.modules:
            if module.tree_id in module_counts:
                module_counts[module.tree_id] += 1
            else:
                module_counts[module.tree_id] = 1
            if module.orientation < 0:
                flip_count += 1
    best.split_count = sum(max(0, count - 1) for count in module_counts.values())
    best.flip_count = flip_count
    best.name = name
    return best


def repack_no_split_from_schedule(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    start_schedule: Schedule,
    name: str = "CC-RePack-NoSplit",
) -> Schedule:
    """Controlled ablation (Splits DISABLED): repack fixed chains from start_schedule with merge."""
    chains = extract_chains_from_schedule(start_schedule)
    best = _best_repack(chains, trees, budget, name=name, allow_merge=True)
    if (start_schedule.route_count, start_schedule.traversal_cost) < (best.route_count, best.traversal_cost):
        return start_schedule.copy(name=name)
    return best


def sfm_from_same_start_split_on(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    start_schedule: Schedule,
    max_rounds: int = 2,
    max_candidates: int = 120,
    name: str = "CC-SFM-SplitOn",
) -> Schedule:
    """Controlled ablation (Splits ENABLED): exact same start_schedule chains, enabling splits + merge."""
    chains = extract_chains_from_schedule(start_schedule)
    base = repack_no_split_from_schedule(trees, budget, start_schedule, name=name)
    # Also permit balanced refinement of the starting chains if strictly improving
    tree_map = {t.tree_id: t for t in trees}
    bal_chains: Dict[int, List[Module]] = {}
    for tid, mods in chains.items():
        tree = tree_map[tid]
        rebuilt: List[Module] = []
        for m in mods:
            if m.cost <= budget / 2 or m.q - m.p <= 1:
                rebuilt.append(m.copy())
                continue
            cands = []
            for x in range(m.p + 1, m.q):
                c1, c2 = tree.module_cost(m.p, x), tree.module_cost(x, m.q)
                if c1 <= budget and c2 <= budget:
                    cands.append((max(c1, c2), abs(c1 - c2), x))
            if cands:
                _, _, x = min(cands)
                rebuilt.append(Module(tid, m.p, x, tree.module_cost(m.p, x), orientation=1, source="bal"))
                rebuilt.append(Module(tid, x, m.q, tree.module_cost(x, m.q), orientation=-1, source="bal-flip"))
            else:
                rebuilt.append(m.copy())
        bal_chains[tid] = rebuilt
    bal_sched = _best_repack(bal_chains, trees, budget, name=name, allow_merge=True)
    if (bal_sched.route_count, bal_sched.traversal_cost) < (base.route_count, base.traversal_cost):
        chains, base = bal_chains, bal_sched
    return _local_split_search(
        trees, budget, chains, base, max_rounds=max_rounds, max_candidates=max_candidates, allow_merge=True, name=name
    )


def sfm_idfs(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    max_rounds: int = 2,
    max_candidates: int = 120,
    allow_nonroot_splits: bool = True,
    allow_merge: bool = True,
    extra_init_schedule: Schedule | None = None,
    name: str = "SFM-IDFS",
) -> Schedule:
    """Split-flip-merge IDFS with configurable ablation flags."""
    mincost_chains = {tree.tree_id: local_min_cost_modules(tree, budget) for tree in trees}
    initial_candidates: List[Dict[int, List[Module]]] = [mincost_chains]
    root_chains = _root_return_chains(trees, budget)
    initial_candidates.append(root_chains)
    if allow_nonroot_splits:
        balanced_chains, _ = _balanced_split_chains(trees, budget)
        initial_candidates.append(balanced_chains)
    if extra_init_schedule is not None:
        initial_candidates.append(extract_chains_from_schedule(extra_init_schedule))

    best = ready_next_fit(mincost_chains, budget, name=name)
    best_chains: Dict[int, List[Module]] = {k: [m.copy() for m in v] for k, v in mincost_chains.items()}
    for cand_chains in initial_candidates:
        trial = _best_repack(cand_chains, trees, budget, name=name, allow_merge=allow_merge)
        if (trial.route_count, trial.traversal_cost) < (best.route_count, best.traversal_cost):
            best = trial
            best_chains = {k: [m.copy() for m in v] for k, v in cand_chains.items()}

    if not allow_nonroot_splits or max_rounds <= 0:
        module_counts: Dict[int, int] = {}
        flip_count = 0
        for route in best.routes:
            for module in route.modules:
                if module.tree_id in module_counts:
                    module_counts[module.tree_id] += 1
                else:
                    module_counts[module.tree_id] = 1
                if module.orientation < 0:
                    flip_count += 1
        best.split_count = sum(max(0, count - 1) for count in module_counts.values())
        best.flip_count = flip_count
        return best

    return _local_split_search(
        trees,
        budget,
        best_chains,
        best,
        max_rounds=max_rounds,
        max_candidates=max_candidates,
        allow_merge=allow_merge,
        name=name,
    )


def noprec_ffd(
    trees: Sequence[WeightedRootedTree],
    budget: int,
    name: str = "NoPrec-FFD",
) -> Schedule:
    """Precedence-relaxed heuristic: First-Fit / Best-Fit Decreasing over candidate contour fragments."""
    tree_map = {t.tree_id: t for t in trees}
    mincost_chains = {t.tree_id: local_min_cost_modules(t, budget) for t in trees}
    root_chains = _root_return_chains(trees, budget)
    bal_chains, _ = _balanced_split_chains(trees, budget)

    best: Schedule | None = None
    for chains in (mincost_chains, root_chains, bal_chains):
        items = [m.copy() for mods in chains.values() for m in mods]
        items.sort(key=lambda m: (-m.cost, m.tree_id, m.p))
        for mode in ("ffd", "bfd"):
            routes: List[Route] = []
            for mod in items:
                placed = False
                if mode == "ffd":
                    for r in routes:
                        trial = r.copy()
                        trial.modules.append(mod.copy())
                        _canonical_merge_route(trial, tree_map)
                        if trial.load <= budget:
                            r.modules = trial.modules
                            placed = True
                            break
                else:
                    best_idx = -1
                    best_res = budget + 1
                    best_mods = None
                    for idx, r in enumerate(routes):
                        trial = r.copy()
                        trial.modules.append(mod.copy())
                        _canonical_merge_route(trial, tree_map)
                        if trial.load <= budget and trial.residual < best_res:
                            best_res = trial.residual
                            best_idx = idx
                            best_mods = trial.modules
                    if best_idx >= 0 and best_mods is not None:
                        routes[best_idx].modules = best_mods
                        placed = True
                if not placed:
                    routes.append(Route([mod.copy()], budget))
            assign_ranks(routes)
            sched = Schedule(routes, name=name, precedence_enforced=False)
            if best is None or (sched.route_count, sched.traversal_cost) < (best.route_count, best.traversal_cost):
                best = sched
    assert best is not None
    return best


def exact_product_dag(
    trees: Sequence[WeightedRootedTree], budget: int, return_schedule: bool = False
) -> Tuple[int, int, Schedule | None]:
    positions = tuple(0 for _ in trees)
    finals = tuple(tree.contour().steps for tree in trees)

    @lru_cache(maxsize=None)
    def solve(state: Tuple[int, ...]) -> Tuple[int, int, Tuple[int, ...] | None]:
        if state == finals:
            return 0, 0, None
        options: List[List[Tuple[int, int]]] = []
        for idx, tree in enumerate(trees):
            p = state[idx]
            local = [(p, 0)]
            for q in range(p + 1, finals[idx] + 1):
                cost = tree.module_cost(p, q)
                if cost <= budget:
                    local.append((q, cost))
            options.append(local)
        best_routes = 10**9
        best_cost = 10**18
        best_next: Tuple[int, ...] | None = None
        for choice in product(*options):
            next_state = tuple(q for q, _ in choice)
            if next_state == state:
                continue
            load = sum(c for _, c in choice)
            if load > budget:
                continue
            sub_routes, sub_cost, _ = solve(next_state)
            candidate = (1 + sub_routes, load + sub_cost)
            if candidate < (best_routes, best_cost):
                best_routes, best_cost = candidate
                best_next = next_state
        if best_next is None:
            raise ValueError(f"state {state} has no feasible outgoing route")
        return best_routes, best_cost, best_next

    k, xi, _ = solve(positions)
    if not return_schedule:
        return k, xi, None
    routes: List[Route] = []
    state = positions
    while state != finals:
        _, _, next_state = solve(state)
        assert next_state is not None
        modules: List[Module] = []
        for idx, tree in enumerate(trees):
            if next_state[idx] > state[idx]:
                modules.append(
                    Module(
                        tree.tree_id,
                        state[idx],
                        next_state[idx],
                        tree.module_cost(state[idx], next_state[idx]),
                        source="exact-dag",
                    )
                )
        routes.append(Route(modules, budget))
        state = next_state
    assign_ranks(routes)
    return k, xi, Schedule(routes, "Exact product-DAG")
