"""Wilson's algorithm: uniform spanning trees by loop-erased random walks, as perfect mazes.

Every perfect maze on a grid is a spanning tree of the grid's cells. Random DFS
(algos/maze), Kruskal (algos/union_find) and Prim (algos/prim) all produce
spanning trees, but each favours some shapes over others. Wilson's algorithm
picks among *all* spanning trees with equal probability, so it is the unbiased
reference the other generators can be measured against.

How it works: put one cell in the tree. From any cell not yet in the tree, take
a random walk until it hits the tree. Erase the loops the walk made, and add
what is left as a branch. Repeat until every cell is in the tree.

The loop erasure needs no explicit bookkeeping: remember, for each cell, only
the direction the walk *last* left it in. Following those directions from the
walk's start traces the walk with every loop already cut out.

`wilson_maze` writes the same format as algos/maze, so its mazes can be solved
with algos/astar.

Run directly for a demo:  python wilson.py [width] [height] [seed]
"""

from __future__ import annotations

import random
import sys

Cell = tuple[int, int]  # (row, col) in cell coordinates

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def uniform_spanning_tree(width: int, height: int, rng: random.Random) -> list[tuple[Cell, Cell]]:
    """Return the edges of a uniformly random spanning tree of a width x height grid."""
    cells = [(r, c) for r in range(height) for c in range(width)]
    in_tree = {rng.choice(cells)}
    edges: list[tuple[Cell, Cell]] = []
    next_cell: dict[Cell, Cell] = {}

    # Wilson's theorem: the walks may start from cells in any order and the tree is still uniform.
    for start in cells:
        if start in in_tree:
            continue
        # Random walk until the tree is hit, overwriting each cell's exit on every revisit.
        cur = start
        while cur not in in_tree:
            r, c = cur
            while True:
                dr, dc = rng.choice(DIRECTIONS)
                nxt = (r + dr, c + dc)
                if 0 <= nxt[0] < height and 0 <= nxt[1] < width:
                    break
            next_cell[cur] = nxt
            cur = nxt
        # Retrace from start along the last exits: the loop-erased path.
        cur = start
        while cur not in in_tree:
            in_tree.add(cur)
            edges.append((cur, next_cell[cur]))
            cur = next_cell[cur]
    return edges


def wilson_maze(width: int, height: int, seed: int | None = None) -> list[str]:
    """Return a perfect maze chosen uniformly at random from all perfect mazes of this size.

    Same layout as algos/maze: cell (r, c) is at grid (2r + 1, 2c + 1),
    'S' at the top-left cell and 'G' at the bottom-right.
    """
    if width < 1 or height < 1:
        raise ValueError("maze must be at least 1x1 cells")
    rng = random.Random(seed)
    grid = [["#"] * (2 * width + 1) for _ in range(2 * height + 1)]
    for r in range(height):
        for c in range(width):
            grid[2 * r + 1][2 * c + 1] = "."
    for (r1, c1), (r2, c2) in uniform_spanning_tree(width, height, rng):
        grid[r1 + r2 + 1][c1 + c2 + 1] = "."  # the wall square between the two cells
    grid[1][1] = "S"
    grid[2 * height - 1][2 * width - 1] = "G"
    return ["".join(row) for row in grid]


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:4]]
    w, h = (args + [20, 10])[:2]
    seed = args[2] if len(args) > 2 else None
    print("\n".join(wilson_maze(w, h, seed)))
