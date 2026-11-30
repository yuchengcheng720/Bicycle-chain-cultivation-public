"""Minimal undirected-graph helpers used by the layout / tree scripts in this directory.

They implement the networkx operations these scripts need (Graph with isolated nodes,
connectivity, per-node eccentricity, radius, single-source shortest-path lengths, degrees) as
BFS routines with the same semantics, so that the shipped scripts depend only on the
repository's allowed dependencies. Undirected, unweighted; eccentricity/radius require a connected
graph exactly as networkx does (a ValueError is raised otherwise).
"""
from collections import deque


class Graph:
    def __init__(self, nodes=()):
        self.adj = {n: set() for n in nodes}

    def add_node(self, n):
        self.adj.setdefault(n, set())

    def add_nodes_from(self, nodes):
        for n in nodes:
            self.add_node(n)

    def add_edge(self, a, b):
        self.adj.setdefault(a, set()).add(b)
        self.adj.setdefault(b, set()).add(a)

    def degree(self, n):
        return len(self.adj[n])

    def degrees(self):
        return {n: len(ns) for n, ns in self.adj.items()}


def shortest_path_lengths(g: Graph, src) -> dict:
    """Unweighted shortest-path lengths from src to every reachable node (networkx-compatible)."""
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in g.adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def is_connected(g: Graph) -> bool:
    if not g.adj:
        raise ValueError("connectivity of an empty graph is undefined")
    return len(shortest_path_lengths(g, next(iter(g.adj)))) == len(g.adj)


def eccentricity(g: Graph) -> dict:
    """Per-node eccentricity; raises when the graph is disconnected (as networkx does)."""
    ecc = {}
    for n in g.adj:
        d = shortest_path_lengths(g, n)
        if len(d) != len(g.adj):
            raise ValueError("eccentricity is undefined for a disconnected graph")
        ecc[n] = max(d.values())
    return ecc


def radius(g: Graph):
    return min(eccentricity(g).values())
