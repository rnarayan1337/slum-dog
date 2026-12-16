import os
import sys
import unittest
from collections import Counter, deque

from wilson import wilson_maze

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("astar", "maze"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
from astar import Grid, astar  # noqa: E402
from maze import generate as dfs_maze  # noqa: E402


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


def chi_square(generator, width, height, n_trees, per_tree):
    """Sample mazes and measure how far their frequencies are from uniform."""
    counts = Counter(tuple(generator(width, height, seed=s)) for s in range(n_trees * per_tree))
    stat = sum((counts.get(m, 0) - per_tree) ** 2 / per_tree for m in counts)
    stat += (n_trees - len(counts)) * per_tree  # trees never produced count fully against
    return stat, len(counts)


class WilsonMazeTest(unittest.TestCase):
    def test_dimensions_and_markers(self):
        maze = wilson_maze(7, 4, seed=1)
        self.assertEqual(len(maze), 9)
        self.assertTrue(all(len(row) == 15 for row in maze))
        self.assertTrue(set(maze[0]) == set(maze[-1]) == {"#"})
        self.assertEqual(maze[1][1], "S")
        self.assertEqual(maze[7][13], "G")

    def test_one_by_one(self):
        self.assertEqual(wilson_maze(1, 1, seed=0), ["###", "#G#", "###"])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            wilson_maze(0, 0)

    def test_deterministic_with_seed(self):
        self.assertEqual(wilson_maze(15, 10, seed=7), wilson_maze(15, 10, seed=7))
        self.assertNotEqual(wilson_maze(15, 10, seed=7), wilson_maze(15, 10, seed=8))

    def test_perfect_maze_on_many_seeds(self):
        for seed in range(200):
            w, h = 1 + seed % 13, 1 + seed % 7
            maze = wilson_maze(w, h, seed=seed)
            squares = open_squares(maze)
            self.assertEqual(reachable(maze, (1, 1)), squares)
            self.assertEqual(len(squares), w * h + (w * h - 1))

    def test_solvable_by_astar(self):
        grid = Grid(wilson_maze(30, 15, seed=3))
        self.assertIsNotNone(astar(grid, grid.find("S"), grid.find("G")))

    def test_uniform_over_all_3x3_mazes(self):
        # A 3x3 grid has exactly 192 spanning trees. Draw 100 per tree and check that
        # every tree appears and the spread passes a chi-square test (191 degrees of
        # freedom: mean 191, sd about 19.5; 300 is more than 5 sd out).
        stat, distinct = chi_square(wilson_maze, 3, 3, n_trees=192, per_tree=100)
        self.assertEqual(distinct, 192)
        self.assertLess(stat, 300)

    def test_dfs_is_not_uniform(self):
        # The same test catches random DFS's bias, so it has the power to tell.
        stat, _ = chi_square(dfs_maze, 3, 3, n_trees=192, per_tree=100)
        self.assertGreater(stat, 300)

    def test_dead_end_fraction(self):
        # Uniform spanning trees on large grids have about 29.4% of cells as dead ends.
        frac = dead_ends(wilson_maze(60, 60, seed=0)) / 3600
        self.assertAlmostEqual(frac, 0.294, delta=0.02)

    def test_large_maze(self):
        self.assertEqual(len(wilson_maze(150, 150, seed=0)), 301)


if __name__ == "__main__":
    unittest.main()
