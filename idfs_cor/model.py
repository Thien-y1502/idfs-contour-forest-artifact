from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import random


@dataclass(frozen=True)
class Edge:
    edge_id: int
    u: int
    v: int
    weight: int


@dataclass
class Contour:
    vertices: List[int]
    edge_ids: List[int]
    step_weights: List[int]
    prefix: List[int]

    @property
    def steps(self) -> int:
        return len(self.edge_ids)

    def interval_length(self, p: int, q: int) -> int:
        if not (0 <= p < q <= self.steps):
            raise ValueError(f"invalid contour interval [{p}, {q}]")
        return self.prefix[q] - self.prefix[p]


@dataclass
class WeightedRootedTree:
    """Rooted weighted tree component with nonnegative depot-to-root portal cost."""

    tree_id: int
    n: int
    root: int
    edges: List[Edge]
    child_order: Dict[int, List[int]] | None = None
    portal_cost: int = 0
    _adj: Dict[int, List[Tuple[int, int, int]]] = field(init=False, repr=False)
    _parent: List[int] = field(init=False, repr=False)
    _parent_edge: List[int] = field(init=False, repr=False)
    _depth: List[int] = field(init=False, repr=False)
    _level: List[int] = field(init=False, repr=False)
    _children: Dict[int, List[int]] = field(init=False, repr=False)
    _contour: Contour | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.portal_cost < 0:
            raise ValueError("portal_cost must be nonnegative")
        self._adj = {v: [] for v in range(self.n)}
        for e in self.edges:
            if e.weight <= 0:
                raise ValueError("edge weights must be positive integers")
            self._adj[e.u].append((e.v, e.edge_id, e.weight))
            self._adj[e.v].append((e.u, e.edge_id, e.weight))
        self._parent = [-1] * self.n
        self._parent_edge = [-1] * self.n
        self._depth = [0] * self.n
        self._level = [0] * self.n
        self._children = {v: [] for v in range(self.n)}
        stack = [self.root]
        self._parent[self.root] = self.root
        while stack:
            u = stack.pop()
            for v, eid, w in self._adj[u]:
                if self._parent[v] != -1:
                    continue
                self._parent[v] = u
                self._parent_edge[v] = eid
                self._depth[v] = self._depth[u] + w
                self._level[v] = self._level[u] + 1
                self._children[u].append(v)
                stack.append(v)
        if any(p == -1 for p in self._parent):
            raise ValueError("tree is disconnected")
        if self.child_order is not None:
            for u, ordered in self.child_order.items():
                if sorted(ordered) != sorted(self._children[u]):
                    raise ValueError(f"invalid child order at vertex {u}")
                self._children[u] = list(ordered)
        else:
            for u in self._children:
                self._children[u].sort()

    @property
    def total_weight(self) -> int:
        return sum(e.weight for e in self.edges)

    @property
    def height(self) -> int:
        """Maximum internal root-to-vertex distance h(T_i)."""
        return max(self._depth)

    @property
    def max_depot_depth(self) -> int:
        """Maximum depot-to-vertex distance delta_i + h(T_i)."""
        return self.portal_cost + self.height

    @property
    def mandatory_work(self) -> int:
        """Minimum unsplit round-trip work 2*(delta_i + w_i(T_i))."""
        return 2 * (self.portal_cost + self.total_weight)

    def depth(self, v: int) -> int:
        """Internal root-to-vertex distance d_i(r_i, v)."""
        return self._depth[v]

    def depot_depth(self, v: int) -> int:
        """Depot-to-vertex distance tilde{d}_i(v) = delta_i + d_i(r_i, v)."""
        return self.portal_cost + self._depth[v]

    def edge_weight(self, edge_id: int) -> int:
        return self.edges[edge_id].weight

    def edge_endpoints(self, edge_id: int) -> Tuple[int, int]:
        e = self.edges[edge_id]
        return e.u, e.v

    def distance(self, a: int, b: int) -> int:
        return sum(self.edge_weight(eid) for eid in self.path_edge_ids(a, b))

    def path_edge_ids(self, a: int, b: int) -> List[int]:
        ua, ub = a, b
        path_a: List[int] = []
        path_b: List[int] = []
        la, lb = self._level[ua], self._level[ub]
        while la > lb:
            eid = self._parent_edge[ua]
            path_a.append(eid)
            ua = self._parent[ua]
            la -= 1
        while lb > la:
            eid = self._parent_edge[ub]
            path_b.append(eid)
            ub = self._parent[ub]
            lb -= 1
        while ua != ub:
            eida = self._parent_edge[ua]
            eidb = self._parent_edge[ub]
            path_a.append(eida)
            path_b.append(eidb)
            ua = self._parent[ua]
            ub = self._parent[ub]
        return path_a + list(reversed(path_b))

    def contour(self) -> Contour:
        if self._contour is not None:
            return self._contour
        vertices = [self.root]
        edge_ids: List[int] = []
        step_weights: List[int] = []

        edge_by_pair: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for e in self.edges:
            edge_by_pair[(e.u, e.v)] = (e.edge_id, e.weight)
            edge_by_pair[(e.v, e.u)] = (e.edge_id, e.weight)

        def visit(u: int) -> None:
            for v in self._children[u]:
                eid, w = edge_by_pair[(u, v)]
                edge_ids.append(eid)
                step_weights.append(w)
                vertices.append(v)
                visit(v)
                edge_ids.append(eid)
                step_weights.append(w)
                vertices.append(u)

        visit(self.root)
        prefix = [0]
        for w in step_weights:
            prefix.append(prefix[-1] + w)
        self._contour = Contour(vertices, edge_ids, step_weights, prefix)
        return self._contour

    def module_cost(self, p: int, q: int) -> int:
        contour = self.contour()
        a = contour.vertices[p]
        b = contour.vertices[q]
        return self.depot_depth(a) + contour.interval_length(p, q) + self.depot_depth(b)

    def split_surcharge(self, x: int) -> int:
        contour = self.contour()
        return 2 * self.depot_depth(contour.vertices[x])


@dataclass
class Module:
    tree_id: int
    p: int
    q: int
    cost: int
    orientation: int = 1
    rank: int = -1
    source: str = ""

    def copy(self) -> "Module":
        return Module(
            tree_id=self.tree_id,
            p=self.p,
            q=self.q,
            cost=self.cost,
            orientation=self.orientation,
            rank=self.rank,
            source=self.source,
        )


@dataclass
class Route:
    modules: List[Module]
    budget: int

    @property
    def load(self) -> int:
        return sum(m.cost for m in self.modules)

    @property
    def residual(self) -> int:
        return self.budget - self.load

    def copy(self) -> "Route":
        return Route([m.copy() for m in self.modules], self.budget)


@dataclass
class Schedule:
    routes: List[Route]
    name: str = ""
    split_count: int = 0
    flip_count: int = 0
    merge_count: int = 0
    precedence_enforced: bool = True

    @property
    def route_count(self) -> int:
        return len(self.routes)

    @property
    def traversal_cost(self) -> int:
        return sum(r.load for r in self.routes)

    @property
    def budget(self) -> int:
        return self.routes[0].budget if self.routes else 0

    @property
    def unused_capacity(self) -> int:
        return self.budget * self.route_count - self.traversal_cost

    def operational_cost(self, route_overhead: float) -> float:
        return self.traversal_cost + route_overhead * self.route_count

    def copy(self, name: str | None = None) -> "Schedule":
        return Schedule(
            [r.copy() for r in self.routes],
            self.name if name is None else name,
            self.split_count,
            self.flip_count,
            self.merge_count,
            self.precedence_enforced,
        )


def make_tree(
    tree_id: int,
    n: int,
    edge_tuples: Sequence[Tuple[int, int, int]],
    root: int = 0,
    child_order: Dict[int, List[int]] | None = None,
    portal_cost: int = 0,
) -> WeightedRootedTree:
    edges = [Edge(i, u, v, int(w)) for i, (u, v, w) in enumerate(edge_tuples)]
    return WeightedRootedTree(tree_id, n, root, edges, child_order, int(portal_cost))


def random_recursive_tree(
    tree_id: int,
    n: int,
    rng: random.Random,
    weight_low: int = 1,
    weight_high: int = 9,
    portal_cost: int = 0,
) -> WeightedRootedTree:
    if n < 2:
        raise ValueError("a generated tree needs at least two vertices")
    edges: List[Tuple[int, int, int]] = []
    children: Dict[int, List[int]] = {v: [] for v in range(n)}
    for v in range(1, n):
        parent = rng.randrange(v)
        weight = rng.randint(weight_low, weight_high)
        edges.append((parent, v, weight))
        children[parent].append(v)
    for u in children:
        rng.shuffle(children[u])
    return make_tree(tree_id, n, edges, 0, children, portal_cost=portal_cost)
