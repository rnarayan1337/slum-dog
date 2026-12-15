import itertools
import os
import random
import sys
import unittest
from collections import deque

from prim import prim_maze, prim_mst, total_weight

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("astar", "maze", "union_find"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
from astar import Grid, astar  # noqa: E402
from maze import generate as dfs_maze  # noqa: E402
from union_find import UnionFind  # noqa: E402


def random_graph(rng, n, p, lo=-5, hi=20):
    """Undirected graph as an adjacency dict, plus its edge list."""
    adj = {i: [] for i in range(n)}
    edges = []
    for u, v in itertools.combinations(range(n), 2):
        if rng.random() < p:
            w = rng.randint(lo, hi)
            adj[u].append((v, w))
            adj[v].append((u, w))
            edges.append((u, v, w))
    return adj, edges


def kruskal(nodes, edges):
    uf = UnionFind(nodes)
    return [(u, v, w) for u, v, w in sorted(edges, key=lambda e: e[2]) if uf.union(u, v)]


def components(nodes, edges):
    uf = UnionFind(nodes)
    for u, v, _ in edges:
        uf.union(u, v)
    return uf.count


def brute_force_msf_weight(nodes, edges):
    """Try every edge subset of the right size; keep the lightest spanning forest."""
    need = len(nodes) - components(nodes, edges)
    best = None
    for subset in itertools.combinations(edges, need):
        uf = UnionFind(nodes)
        if all(uf.union(u, v) for u, v, _ in subset):
            w = total_weight(subset)
            best = w if best is None else min(best, w)
    return best if best is not None else 0


def is_spanning_forest(nodes, graph_edges, tree):
    # Acyclic, uses only real edges, and connects exactly what the graph connects.
    real = {frozenset((u, v)) for u, v, _ in graph_edges}
    uf = UnionFind(nodes)
    return (
        all(frozenset((u, v)) in real and uf.union(u, v) for u, v, _ in tree)
        and uf.count == components(nodes, graph_edges)
    )


class PrimMSTTest(unittest.TestCase):
    GRAPH = {
        "a": [("b", 4), ("h", 8)],
        "b": [("a", 4), ("c", 8), ("h", 11)],
        "c": [("b", 8), ("d", 7), ("f", 4), ("i", 2)],
        "d": [("c", 7), ("e", 9), ("f", 14)],
        "e": [("d", 9), ("f", 10)],
        "f": [("c", 4), ("d", 14), ("e", 10), ("g", 2)],
        "g": [("f", 2), ("h", 1), ("i", 6)],
        "h": [("a", 8), ("b", 11), ("g", 1), ("i", 7)],
        "i": [("c", 2), ("g", 6), ("h", 7)],
    }

    def test_textbook_graph(self):
        mst = prim_mst(self.GRAPH, lambda u: self.GRAPH[u])
        self.assertEqual(len(mst), 8)
        self.assertEqual(total_weight(mst), 37)

    def test_empty_and_single(self):
        self.assertEqual(prim_mst([], lambda u: []), [])
        self.assertEqual(prim_mst(["x"], lambda u: []), [])

    def test_disconnected_gives_forest(self):
        g = {0: [(1, 3)], 1: [(0, 3)], 2: [(3, 1)], 3: [(2, 1)], 4: []}
        mst = prim_mst(g, lambda u: g[u])
        self.assertEqual(len(mst), 2)
        self.assertEqual(total_weight(mst), 4)

    def test_matches_brute_force_on_tiny_graphs(self):
        rng = random.Random(1)
        for _ in range(150):
            n = rng.randint(1, 6)
            adj, edges = random_graph(rng, n, 0.6)
            tree = prim_mst(adj, lambda u: adj[u])
            self.assertTrue(is_spanning_forest(list(adj), edges, tree))
            self.assertEqual(total_weight(tree), brute_force_msf_weight(list(adj), edges))

    def test_matches_kruskal_on_random_graphs(self):
        rng = random.Random(2)
        for _ in range(200):
            n = rng.randint(1, 40)
            adj, edges = random_graph(rng, n, rng.choice([0.05, 0.2, 0.6]))
            tree = prim_mst(adj, lambda u: adj[u])
            self.assertTrue(is_spanning_forest(list(adj), edges, tree))
            self.assertEqual(total_weight(tree), total_weight(kruskal(list(adj), edges)))

    def test_same_tree_as_kruskal_when_weights_distinct(self):
        # With distinct weights the MST is unique, so both algorithms must pick the same edges.
        rng = random.Random(3)
        cells = [(r, c) for r in range(15) for c in range(15)]
        weights = {}
        for r, c in cells:
            for n in ((r + 1, c), (r, c + 1)):
                if n[0] < 15 and n[1] < 15:
                    weights[frozenset(((r, c), n))] = rng.random()
        adj = {cell: [] for cell in cells}
        for pair, w in weights.items():
            u, v = tuple(pair)
            adj[u].append((v, w))
            adj[v].append((u, w))
        edges = [(*tuple(pair), w) for pair, w in weights.items()]
        ours = {frozenset((u, v)) for u, v, _ in prim_mst(cells, lambda u: adj[u])}
        theirs = {frozenset((u, v)) for u, v, _ in kruskal(cells, edges)}
        self.assertEqual(ours, theirs)


def open_squares(maze):
    return {(r, c) for r, row in enumerate(maze) for c, ch in enumerate(row) if ch != "#"}


def reachable(maze, start):
    cells = open_squares(maze)
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if n in cells and n not in seen:
                seen.add(n)
                q.append(n)
    return seen


def dead_ends(maze):
    cells = open_squares(maze)
    return sum(
        1
        for r, c in cells
        if r % 2 and c % 2
        and sum(n in cells for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))) == 1
    )


class PrimMazeTest(unittest.TestCase):
    def test_dimensions_and_markers(self):
        maze = prim_maze(7, 4, seed=1)
        self.assertEqual(len(maze), 9)
        self.assertTrue(all(len(row) == 15 for row in maze))
        self.assertTrue(set(maze[0]) == set(maze[-1]) == {"#"})
        self.assertEqual(maze[1][1], "S")
        self.assertEqual(maze[7][13], "G")

    def test_one_by_one(self):
        self.assertEqual(prim_maze(1, 1, seed=0), ["###", "#G#", "###"])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            prim_maze(3, 0)

    def test_deterministic_with_seed(self):
        self.assertEqual(prim_maze(15, 10, seed=7), prim_maze(15, 10, seed=7))
        self.assertNotEqual(prim_maze(15, 10, seed=7), prim_maze(15, 10, seed=8))

    def test_perfect_maze_on_many_seeds(self):
        for seed in range(200):
            w, h = 1 + seed % 13, 1 + seed % 7
            maze = prim_maze(w, h, seed=seed)
            squares = open_squares(maze)
            self.assertEqual(reachable(maze, (1, 1)), squares)
            self.assertEqual(len(squares), w * h + (w * h - 1))

    def test_solvable_by_astar(self):
        grid = Grid(prim_maze(30, 15, seed=3))
        self.assertIsNotNone(astar(grid, grid.find("S"), grid.find("G")))

    def test_more_dead_ends_than_dfs(self):
        # Prim's texture: lots of short branches, where DFS makes long corridors.
        self.assertGreater(dead_ends(prim_maze(40, 40, seed=0)), 2 * dead_ends(dfs_maze(40, 40, seed=0)))

    def test_large_maze(self):
        self.assertEqual(len(prim_maze(200, 200, seed=0)), 401)


if __name__ == "__main__":
    unittest.main()
