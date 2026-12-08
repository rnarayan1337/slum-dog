import random
import unittest
from collections import deque

from astar import DEMO, Grid, astar


def bfs_distance(grid, start, goal):
    """Reference 4-way shortest distance."""
    seen = {start}
    q = deque([(start, 0)])
    while q:
        p, d = q.popleft()
        if p == goal:
            return d
        for n, _ in grid.neighbors(p):
            if n not in seen:
                seen.add(n)
                q.append((n, d + 1))
    return None


def is_valid_path(grid, path, start, goal, diagonal=False):
    if path[0] != start or path[-1] != goal:
        return False
    for a, b in zip(path, path[1:]):
        if b not in {n for n, _ in grid.neighbors(a, diagonal)}:
            return False
    return True


class AStarTest(unittest.TestCase):
    def test_demo_path_is_valid(self):
        grid = Grid(DEMO)
        s, g = grid.find("S"), grid.find("G")
        for diagonal in (False, True):
            path = astar(grid, s, g, diagonal)
            self.assertIsNotNone(path)
            self.assertTrue(is_valid_path(grid, path, s, g, diagonal))

    def test_start_equals_goal(self):
        grid = Grid(["..."])
        self.assertEqual(astar(grid, (0, 1), (0, 1)), [(0, 1)])

    def test_unreachable(self):
        grid = Grid(["S#G"])
        self.assertIsNone(astar(grid, (0, 0), (0, 2)))

    def test_start_on_wall(self):
        grid = Grid(["#.."])
        self.assertIsNone(astar(grid, (0, 0), (0, 2)))

    def test_no_corner_cutting(self):
        grid = Grid([".#", "#."])
        self.assertIsNone(astar(grid, (0, 0), (1, 1), diagonal=True))

    def test_matches_bfs_on_random_grids(self):
        rng = random.Random(42)
        for _ in range(300):
            h, w = rng.randint(1, 12), rng.randint(1, 12)
            rows = ["".join("#" if rng.random() < 0.3 else "." for _ in range(w)) for _ in range(h)]
            grid = Grid(rows)
            s = (rng.randrange(h), rng.randrange(w))
            g = (rng.randrange(h), rng.randrange(w))
            expected = bfs_distance(grid, s, g) if grid.passable(s) and grid.passable(g) else None
            path = astar(grid, s, g)
            if expected is None:
                self.assertIsNone(path)
            else:
                self.assertEqual(len(path) - 1, expected)
                self.assertTrue(is_valid_path(grid, path, s, g))


if __name__ == "__main__":
    unittest.main()
