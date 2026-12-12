import math
import os
import random
import sys
import unittest

from dijkstra import DEMO, WeightedGrid, dijkstra, grid_path, path_to, shortest_path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "astar"))
from astar import Grid, astar  # noqa: E402


def bellman_ford(nodes, edges, source):
    """Reference shortest distances: slow but simple."""
    dist = {n: math.inf for n in nodes}
    dist[source] = 0.0
    for _ in range(len(nodes) - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    return dist


def grid_edges(grid, diagonal):
    nodes = [(r, c) for r in range(grid.height) for c in range(grid.width) if grid.passable((r, c))]
    edges = [(u, v, w) for u in nodes for v, w in grid.neighbors(u, diagonal)]
    return nodes, edges


def path_cost(grid, path, diagonal):
    total = 0.0
    for a, b in zip(path, path[1:]):
        step = dict(grid.neighbors(a, diagonal))
        if b not in step:
            return None  # not a legal move
        total += step[b]
    return total


def random_rows(rng, h, w, wall=0.25):
    chars = ".123456789"
    return [
        "".join("#" if rng.random() < wall else rng.choice(chars) for _ in range(w))
        for _ in range(h)
    ]


class DijkstraGraphTest(unittest.TestCase):
    GRAPH = {
        "a": [("b", 7), ("c", 9), ("f", 14)],
        "b": [("a", 7), ("c", 10), ("d", 15)],
        "c": [("a", 9), ("b", 10), ("d", 11), ("f", 2)],
        "d": [("b", 15), ("c", 11), ("e", 6)],
        "e": [("d", 6), ("f", 9)],
        "f": [("a", 14), ("c", 2), ("e", 9)],
        "z": [],
    }

    def nbrs(self, u):
        return self.GRAPH[u]

    def test_all_distances(self):
        dist, prev = dijkstra(self.nbrs, "a")
        self.assertEqual(dist, {"a": 0, "b": 7, "c": 9, "f": 11, "d": 20, "e": 20})
        self.assertEqual(path_to(prev, "a", "e"), ["a", "c", "f", "e"])

    def test_shortest_path(self):
        self.assertEqual(shortest_path(self.nbrs, "a", "e"), (20, ["a", "c", "f", "e"]))
        self.assertEqual(shortest_path(self.nbrs, "a", "a"), (0, ["a"]))
        self.assertIsNone(shortest_path(self.nbrs, "a", "z"))

    def test_stops_at_target(self):
        dist, _ = dijkstra(self.nbrs, "a", target="b")
        self.assertNotIn("e", dist)

    def test_zero_weight_edges(self):
        g = {0: [(1, 0), (2, 5)], 1: [(2, 0)], 2: []}
        self.assertEqual(shortest_path(lambda u: g[u], 0, 2), (0, [0, 1, 2]))

    def test_negative_weight_rejected(self):
        g = {0: [(1, -1)], 1: []}
        with self.assertRaises(ValueError):
            dijkstra(lambda u: g[u], 0)


class WeightedGridTest(unittest.TestCase):
    def test_demo_avoids_swamp(self):
        grid = WeightedGrid(DEMO)
        s, g = grid.find("S"), grid.find("G")
        for diagonal in (False, True):
            cost, path = grid_path(grid, s, g, diagonal)
            self.assertAlmostEqual(path_cost(grid, path, diagonal), cost)
            self.assertFalse(any(DEMO[r][c] == "9" for r, c in path))

    def test_prefers_cheap_detour(self):
        grid = WeightedGrid(["S9G", "..."])
        cost, path = grid_path(grid, (0, 0), (0, 2))
        self.assertEqual(cost, 4)
        self.assertEqual(path, [(0, 0), (1, 0), (1, 1), (1, 2), (0, 2)])

    def test_unreachable_and_walls(self):
        self.assertIsNone(grid_path(WeightedGrid(["S#G"]), (0, 0), (0, 2)))
        self.assertIsNone(grid_path(WeightedGrid(["#.."]), (0, 0), (0, 2)))

    def test_no_corner_cutting(self):
        self.assertIsNone(grid_path(WeightedGrid([".#", "#."]), (0, 0), (1, 1), diagonal=True))

    def test_matches_bellman_ford_on_random_grids(self):
        rng = random.Random(7)
        for _ in range(200):
            h, w = rng.randint(1, 8), rng.randint(1, 8)
            grid = WeightedGrid(random_rows(rng, h, w))
            diagonal = rng.random() < 0.5
            nodes, edges = grid_edges(grid, diagonal)
            if not nodes:
                continue
            s = rng.choice(nodes)
            ref = bellman_ford(nodes, edges, s)
            dist, prev = dijkstra(lambda p: grid.neighbors(p, diagonal), s)
            for n in nodes:
                if ref[n] == math.inf:
                    self.assertNotIn(n, dist)
                else:
                    self.assertAlmostEqual(dist[n], ref[n])
                    self.assertAlmostEqual(path_cost(grid, path_to(prev, s, n), diagonal), ref[n])

    def test_matches_astar_on_unit_cost_grids(self):
        # With every square costing 1, Dijkstra and A* must agree on path cost.
        rng = random.Random(42)
        for _ in range(300):
            h, w = rng.randint(1, 12), rng.randint(1, 12)
            rows = ["".join("#" if rng.random() < 0.3 else "." for _ in range(w)) for _ in range(h)]
            wgrid, agrid = WeightedGrid(rows), Grid(rows)
            s = (rng.randrange(h), rng.randrange(w))
            g = (rng.randrange(h), rng.randrange(w))
            diagonal = rng.random() < 0.5
            ours = grid_path(wgrid, s, g, diagonal)
            theirs = astar(agrid, s, g, diagonal)
            if theirs is None:
                self.assertIsNone(ours)
            else:
                self.assertIsNotNone(ours)
                self.assertAlmostEqual(ours[0], path_cost(wgrid, theirs, diagonal))


if __name__ == "__main__":
    unittest.main()
