"""Perfect-maze generation with a randomized depth-first search (recursive backtracker).

A maze of `width` x `height` cells is drawn on a character grid of
(2*height + 1) rows by (2*width + 1) columns: cell (r, c) sits at grid
position (2r + 1, 2c + 1), and the grid squares between cells are either
walls ('#') or carved passages ('.').

The output uses the same format as algos/astar, so a generated maze can be
solved directly with that module.

Run directly for a demo:  python maze.py [width] [height] [seed]
"""

from __future__ import annotations

import random
import sys

Cell = tuple[int, int]  # (row, col) in cell coordinates

WALL, OPEN = "#", "."
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def generate(width: int, height: int, seed: int | None = None) -> list[str]:
    """Return a perfect maze (exactly one path between any two cells) as a list of strings.

    The start 'S' is placed in the top-left cell and the goal 'G' in the bottom-right.
    """
    if width < 1 or height < 1:
        raise ValueError("maze must be at least 1x1 cells")
    rng = random.Random(seed)
    grid = [[WALL] * (2 * width + 1) for _ in range(2 * height + 1)]

    def carve(r: int, c: int) -> None:
        grid[r][c] = OPEN

    start: Cell = (0, 0)
    visited = {start}
    carve(1, 1)
    stack = [start]  # explicit stack: no recursion limit on large mazes
    while stack:
        r, c = stack[-1]
        unvisited = [
            (r + dr, c + dc)
            for dr, dc in DIRECTIONS
            if 0 <= r + dr < height and 0 <= c + dc < width and (r + dr, c + dc) not in visited
        ]
        if not unvisited:
            stack.pop()
            continue
        nr, nc = rng.choice(unvisited)
        carve(r + nr + 1, c + nc + 1)  # the wall between (r, c) and (nr, nc)
        carve(2 * nr + 1, 2 * nc + 1)
        visited.add((nr, nc))
        stack.append((nr, nc))

    grid[1][1] = "S"
    grid[2 * height - 1][2 * width - 1] = "G"
    return ["".join(row) for row in grid]


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:4]]
    w, h = (args + [20, 10])[:2]
    seed = args[2] if len(args) > 2 else None
    maze = generate(w, h, seed)
    print("\n".join(maze))

    try:
        sys.path.insert(0, __file__.rsplit("/maze/", 1)[0] + "/astar")
        from astar import Grid, astar, render
    except ImportError:
        pass
    else:
        grid = Grid(maze)
        path = astar(grid, grid.find("S"), grid.find("G"))
        print(f"\nsolved by A* in {len(path) - 1} steps:\n{render(grid, path)}")
