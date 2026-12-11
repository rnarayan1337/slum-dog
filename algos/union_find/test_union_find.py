import os
import random
import sys
import unittest
from collections import deque

from union_find import UnionFind, kruskal_maze

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "astar"))
from astar import Grid, astar  # noqa: E402


class UnionFindTest(unittest.TestCase):
    def test_singletons(self):
        uf = UnionFind(range(5))
        self.assertEqual(uf.count, 5)
        self.assertEqual(len(uf), 5)
        self.assertFalse(uf.connected(0, 1))
        self.assertEqual(uf.set_size(3), 1)

    def test_union_and_connected(self):
        uf = UnionFind(range(6))
        self.assertTrue(uf.union(0, 1))
        self.assertTrue(uf.union(1, 2))
        self.assertTrue(uf.union(3, 4))
        self.assertTrue(uf.connected(0, 2))
        self.assertFalse(uf.connected(2, 3))
        self.assertEqual(uf.count, 3)
        self.assertEqual(uf.set_size(2), 3)
        self.assertEqual(sorted(map(sorted, uf.groups())), [[0, 1, 2], [3, 4], [5]])

    def test_redundant_union_returns_false(self):
        uf = UnionFind("ab")
        self.assertTrue(uf.union("a", "b"))
        self.assertFalse(uf.union("b", "a"))
        self.assertFalse(uf.union("a", "a"))
        self.assertEqual(uf.count, 1)

    def test_elements_added_on_first_use(self):
        uf = UnionFind()
        self.assertNotIn((0, 0), uf)
        uf.union((0, 0), (0, 1))
        self.assertIn((0, 0), uf)
        self.assertEqual(uf.count, 1)
        self.assertEqual(uf.find("new"), "new")
        self.assertEqual(uf.count, 2)

    def test_long_chain_no_recursion_error(self):
        # Without union by size this would be a 100k-deep chain; find must stay iterative anyway.
        n = 100_000
        uf = UnionFind(range(n))
        for i in range(n - 1):
            uf.union(i, i + 1)
        self.assertEqual(uf.count, 1)
        self.assertEqual(uf.set_size(0), n)
        self.assertTrue(uf.connected(0, n - 1))

    def test_matches_naive_partition(self):
        rng = random.Random(0)
        for _ in range(50):
            n = rng.randint(1, 40)
            uf = UnionFind(range(n))
            label = list(range(n))  # naive: relabel the whole set on every merge
            for _ in range(rng.randint(0, 60)):
                a, b = rng.randrange(n), rng.randrange(n)
                merged = uf.union(a, b)
                self.assertEqual(merged, label[a] != label[b])
                if merged:
                    old = label[b]
                    label = [label[a] if x == old else x for x in label]
            for a in range(n):
                for b in range(n):
                    self.assertEqual(uf.connected(a, b), label[a] == label[b])
            self.assertEqual(uf.count, len(set(label)))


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


class KruskalMazeTest(unittest.TestCase):
    def test_dimensions_and_markers(self):
        maze = kruskal_maze(7, 4, seed=1)
        self.assertEqual(len(maze), 9)
        self.assertTrue(all(len(row) == 15 for row in maze))
        self.assertEqual(maze[1][1], "S")
        self.assertEqual(maze[7][13], "G")

    def test_one_by_one(self):
        self.assertEqual(kruskal_maze(1, 1, seed=0), ["###", "#G#", "###"])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            kruskal_maze(3, 0)

    def test_deterministic_with_seed(self):
        self.assertEqual(kruskal_maze(15, 10, seed=7), kruskal_maze(15, 10, seed=7))
        self.assertNotEqual(kruskal_maze(15, 10, seed=7), kruskal_maze(15, 10, seed=8))

    def test_perfect_maze_on_many_seeds(self):
        for seed in range(200):
            w, h = 1 + seed % 13, 1 + seed % 7
            maze = kruskal_maze(w, h, seed=seed)
            squares = open_squares(maze)
            self.assertEqual(reachable(maze, (1, 1)), squares)  # connected
            self.assertEqual(len(squares), w * h + (w * h - 1))  # acyclic spanning tree

    def test_solvable_by_astar(self):
        maze = kruskal_maze(30, 15, seed=3)
        grid = Grid(maze)
        self.assertIsNotNone(astar(grid, grid.find("S"), grid.find("G")))


if __name__ == "__main__":
    unittest.main()
