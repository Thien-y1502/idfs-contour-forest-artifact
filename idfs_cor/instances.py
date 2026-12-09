from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

import networkx as nx

from .model import Module, Route, Schedule, WeightedRootedTree, make_tree, random_recursive_tree


def factor_two_atomic_forest(N: int) -> Tuple[List[WeightedRootedTree], int]:
    if N < 2:
        raise ValueError("N must be at least two")
    M = 2 * (N - 1)
    budget = 4 * (N - 1)
    trees: List[WeightedRootedTree] = []
    for i in range(M):
        trees.append(
            make_tree(
                i,
                3,
                [(0, 1, N - 1), (0, 2, 1)],
                root=0,
                child_order={0: [1, 2], 1: [], 2: []},
            )
        )
    return trees, budget


def split_barrier_gadgets(m: int, portal_cost: int = 0) -> Tuple[List[WeightedRootedTree], int, Schedule]:
    """Generalized split-barrier family with optional positive portal cost delta >= 0."""
    delta = int(portal_cost)
    budget = 40 + 4 * delta
    trees: List[WeightedRootedTree] = []
    routes: List[Route] = []
    tid = 0
    for _ in range(m):
        host_a = make_tree(tid, 2, [(0, 1, 12)], portal_cost=delta)  # cost 24 + 2*delta
        tid += 1
        host_b = make_tree(tid, 2, [(0, 1, 11)], portal_cost=delta)  # cost 22 + 2*delta
        tid += 1
        source = make_tree(
            tid,
            4,
            [(0, 1, 2), (1, 2, 6), (1, 3, 7)],
            root=0,
            child_order={0: [1], 1: [2, 3], 2: [], 3: []},
            portal_cost=delta,
        )  # unsplit cost 30 + 2*delta; split at v=1 gives (16+2*delta) and (18+2*delta)
        tid += 1
        trees.extend([host_a, host_b, source])
        routes.append(Route([Module(host_a.tree_id, 0, host_a.contour().steps, host_a.module_cost(0, host_a.contour().steps), source="host")], budget))
        routes.append(Route([Module(host_b.tree_id, 0, host_b.contour().steps, host_b.module_cost(0, host_b.contour().steps), source="host")], budget))
        routes.append(Route([Module(source.tree_id, 0, source.contour().steps, source.module_cost(0, source.contour().steps), source="source")], budget))
    return trees, budget, Schedule(routes, "Split-barrier reference")


def price_of_precedence_star(r: int, t: int = 4) -> Tuple[List[WeightedRootedTree], int]:
    """Single-tree rooted star with r leaves of weight (t+1) preceding r leaves of weight (t-1).

    For budget B = 4*t (t >= 4):
      - K*_NoPrec = r
      - K*_Prec   = r + ceil((r - 1) / 2)
      - Exact Price of Precedence = 3/2 for every even r >= 2.
    """
    if r < 2 or t < 4:
        raise ValueError("requires r >= 2 and t >= 4")
    edges: List[Tuple[int, int, int]] = []
    children = {0: list(range(1, 2 * r + 1))}
    for i in range(1, r + 1):
        edges.append((0, i, t + 1))
        children[i] = []
    for i in range(r + 1, 2 * r + 1):
        edges.append((0, i, t - 1))
        children[i] = []
    tree = make_tree(0, 2 * r + 1, edges, root=0, child_order=children, portal_cost=0)
    return [tree], 4 * t


def three_partition_path_forest(values: Sequence[int], Q: int) -> Tuple[List[WeightedRootedTree], int]:
    trees: List[WeightedRootedTree] = []
    for tid, value in enumerate(values):
        edges = [(v, v + 1, 1) for v in range(value)]
        trees.append(make_tree(tid, value + 1, edges))
    return trees, 2 * Q


def random_caterpillar_tree(
    tree_id: int,
    n: int,
    rng: random.Random,
    weight_low: int = 1,
    weight_high: int = 9,
    portal_cost: int = 0,
) -> WeightedRootedTree:
    """Deep pipeline/corridor topology: long spine with lateral service spurs."""
    spine_len = max(2, int(round(0.55 * n)))
    edges: List[Tuple[int, int, int]] = []
    children: Dict[int, List[int]] = {v: [] for v in range(n)}
    for v in range(1, spine_len):
        w = rng.randint(weight_low, weight_high)
        edges.append((v - 1, v, w))
        children[v - 1].append(v)
    for v in range(spine_len, n):
        parent = rng.randrange(spine_len)
        w = rng.randint(weight_low, max(weight_low, weight_high // 2 + 1))
        edges.append((parent, v, w))
        children[parent].append(v)
    for u in children:
        rng.shuffle(children[u])
    return make_tree(tree_id, n, edges, root=0, child_order=children, portal_cost=portal_cost)


def random_hub_spoke_tree(
    tree_id: int,
    n: int,
    rng: random.Random,
    weight_low: int = 1,
    weight_high: int = 9,
    portal_cost: int = 0,
) -> WeightedRootedTree:
    """Cable-feeder hub-and-spoke topology: root feeds 2-4 hubs with short leaf clusters."""
    num_hubs = min(max(2, n // 4), max(2, n - 1))
    edges: List[Tuple[int, int, int]] = []
    children: Dict[int, List[int]] = {v: [] for v in range(n)}
    for h in range(1, num_hubs + 1):
        w = rng.randint(max(weight_low, weight_high // 2), weight_high)
        edges.append((0, h, w))
        children[0].append(h)
    for v in range(num_hubs + 1, n):
        parent = rng.randint(1, num_hubs)
        w = rng.randint(weight_low, weight_high)
        edges.append((parent, v, w))
        children[parent].append(v)
    for u in children:
        rng.shuffle(children[u])
    return make_tree(tree_id, n, edges, root=0, child_order=children, portal_cost=portal_cost)


def random_heavy_tail_tree(
    tree_id: int,
    n: int,
    rng: random.Random,
    portal_cost: int = 0,
) -> WeightedRootedTree:
    """Recursive tree with skewed bimodal/heavy-tailed edge weights ({1..3} vs {10..20})."""
    edges: List[Tuple[int, int, int]] = []
    children: Dict[int, List[int]] = {v: [] for v in range(n)}
    for v in range(1, n):
        parent = rng.randrange(v)
        weight = rng.randint(10, 20) if rng.random() < 0.25 else rng.randint(1, 3)
        edges.append((parent, v, weight))
        children[parent].append(v)
    for u in children:
        rng.shuffle(children[u])
    return make_tree(tree_id, n, edges, root=0, child_order=children, portal_cost=portal_cost)


def build_topology_forest(
    topology: str,
    component_count: int,
    nodes_per_component: int,
    seed: int,
    budget_factor: float = 2.25,
    portal_mode: str = "zero",
) -> Tuple[List[WeightedRootedTree], int]:
    """Build deterministic multi-topology weighted forest with optional positive portal costs."""
    rng = random.Random(seed)
    trees: List[WeightedRootedTree] = []
    for tid in range(component_count):
        jitter = rng.choice([-2, -1, 0, 1, 2]) if nodes_per_component >= 8 else rng.choice([-1, 0, 1])
        size = max(4, nodes_per_component + jitter)
        if portal_mode == "zero":
            portal = 0
        elif portal_mode == "positive":
            portal = rng.randint(3, 12)
        else:
            raise ValueError(f"unknown portal_mode={portal_mode}")
        if topology == "recursive":
            t = random_recursive_tree(tid, size, rng, 1, 9, portal_cost=portal)
        elif topology == "caterpillar":
            t = random_caterpillar_tree(tid, size, rng, 1, 9, portal_cost=portal)
        elif topology == "hub_spoke":
            t = random_hub_spoke_tree(tid, size, rng, 1, 9, portal_cost=portal)
        elif topology == "heavy_tail":
            t = random_heavy_tail_tree(tid, size, rng, portal_cost=portal)
        else:
            raise ValueError(f"unknown topology={topology}")
        trees.append(t)

    max_dep = max(t.max_depot_depth for t in trees)
    budget = max(2 * max_dep, int(math.ceil(budget_factor * max_dep)))
    return trees, budget


def build_infrastructure_feeder_forest(
    component_count: int,
    nodes_per_sector: int,
    seed: int,
    budget_factor: float = 2.35,
    grid_radius: float = 60.0,
) -> Tuple[List[WeightedRootedTree], int]:
    """Realistic municipal utility/cable feeder forest on a 2D service plane.

    A central operations depot sits at (0, 0). Each of the n service sectors lies around
    an angular sector at radial distance R_i in [12, grid_radius]. Within each sector,
    junction coordinates are connected via a sparse geometric k-NN street graph (k=3)
    with Euclidean segment lengths (integer meters/decameters), and a shortest-path feeder
    tree T_i is rooted at the sector's district valve r_i closest to the depot.
    The portal cost delta_i = ceil(||r_i||_2 / 3) captures arterial transit from depot to valve.
    """
    rng = random.Random(seed)
    trees: List[WeightedRootedTree] = []
    for tid in range(component_count):
        base_angle = 2.0 * math.pi * (tid + 0.5 + rng.uniform(-0.22, 0.22)) / max(1, component_count)
        center_r = rng.uniform(18.0, grid_radius)
        cx = center_r * math.cos(base_angle)
        cy = center_r * math.sin(base_angle)
        m_nodes = max(6, nodes_per_sector + rng.randint(-3, 3))
        coords: List[Tuple[float, float]] = []
        for _ in range(m_nodes):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(0.0, 14.0) ** 0.85 * 2.2
            coords.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))

        # Pick district valve r_i closest to depot (0, 0) and swap to index 0
        valve_idx = min(range(m_nodes), key=lambda idx: coords[idx][0] ** 2 + coords[idx][1] ** 2)
        coords[0], coords[valve_idx] = coords[valve_idx], coords[0]
        portal_cost = max(1, int(math.ceil(math.hypot(coords[0][0], coords[0][1]) / 4.0)))

        # Build connected geometric 3-NN street graph
        G = nx.Graph()
        for u in range(m_nodes):
            G.add_node(u)
        for u in range(m_nodes):
            dists = sorted(
                (math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1]), v)
                for v in range(m_nodes)
                if v != u
            )
            for d, v in dists[:3]:
                G.add_edge(u, v, weight=max(1, int(round(d))))
        # Ensure connectivity if 3-NN had two sub-clusters
        comps = list(nx.connected_components(G))
        while len(comps) > 1:
            c0 = list(comps[0])
            c1 = list(comps[1])
            best_pair = min(
                (math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1]), u, v)
                for u in c0
                for v in c1
            )
            G.add_edge(best_pair[1], best_pair[2], weight=max(1, int(round(best_pair[0]))))
            comps = list(nx.connected_components(G))

        # Shortest-path spanning tree rooted at valve 0 (standard radial feeder design)
        pred, _ = nx.dijkstra_predecessor_and_distance(G, 0, weight="weight")
        tree_edges: List[Tuple[int, int, int]] = []
        children: Dict[int, List[int]] = {v: [] for v in range(m_nodes)}
        for v in range(1, m_nodes):
            p = pred[v][0]
            w = int(G[p][v]["weight"])
            tree_edges.append((p, v, w))
            children[p].append(v)
        # Order children angularly around parent (natural clockwise/sweep inspection order!)
        for u in range(m_nodes):
            ux, uy = coords[u]
            children[u].sort(key=lambda v: math.atan2(coords[v][1] - uy, coords[v][0] - ux))
        trees.append(make_tree(tid, m_nodes, tree_edges, root=0, child_order=children, portal_cost=portal_cost))

    max_dep = max(t.max_depot_depth for t in trees)
    budget = max(2 * max_dep, int(math.ceil(budget_factor * max_dep)))
    return trees, budget
