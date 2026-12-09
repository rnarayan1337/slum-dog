import os
import sys
import unittest
from collections import deque

from maze import generate

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "astar"))
from astar import Grid, astar  # noqa: E402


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


class MazeTest(unittest.TestCase):
    def test_dimensions_and_border(self):
        maze = generate(7, 4, seed=1)
        self.assertEqual(len(maze), 9)
        self.assertTrue(all(len(row) == 15 for row in maze))
        self.assertTrue(set(maze[0]) == set(maze[-1]) == {"#"})
        self.assertTrue(all(row[0] == row[-1] == "#" for row in maze))

    def test_start_and_goal(self):
        maze = generate(5, 3, seed=2)
        self.assertEqual(maze[1][1], "S")
        self.assertEqual(maze[5][9], "G")

    def test_one_by_one(self):
        # Start and goal share the single cell; the goal marker wins.
        self.assertEqual(generate(1, 1, seed=0), ["###", "#G#", "###"])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            generate(0, 3)

    def test_deterministic_with_seed(self):
        self.assertEqual(generate(15, 10, seed=7), generate(15, 10, seed=7))
        self.assertNotEqual(generate(15, 10, seed=7), generate(15, 10, seed=8))

    def test_perfect_maze_on_many_seeds(self):
        for seed in range(200):
            w, h = 1 + seed % 13, 1 + seed % 7
            maze = generate(w, h, seed=seed)
            squares = open_squares(maze)
            # Connected: every open square is reachable from the start.
            self.assertEqual(reachable(maze, (1, 1)), squares)
            # Acyclic: a spanning tree over w*h cells carves exactly w*h - 1 passages.
            self.assertEqual(len(squares), w * h + (w * h - 1))

    def test_solvable_by_astar(self):
        maze = generate(30, 15, seed=3)
        grid = Grid(maze)
        path = astar(grid, grid.find("S"), grid.find("G"))
        self.assertIsNotNone(path)

    def test_large_maze_no_recursion_error(self):
        maze = generate(200, 200, seed=0)
        self.assertEqual(len(maze), 401)


if __name__ == "__main__":
    unittest.main()
