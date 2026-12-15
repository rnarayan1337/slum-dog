"""Prim's algorithm: minimum spanning trees with a binary heap, plus a Prim maze generator.

Prim grows one tree from a starting node, always adding the cheapest edge that
leaves the tree. It is shaped almost exactly like Dijkstra (algos/dijkstra):
the heap is keyed on the weight of a single edge instead of the distance from
the source. Kruskal (algos/union_find) reaches the same total weight from the
other direction, sorting all edges and joining components.

`prim_mst` takes nodes and a neighbors function, the same graph shape the
Dijkstra module uses, and returns a minimum spanning forest: one tree for each
connected component.

`prim_maze` writes the same format as algos/maze, so its mazes can be solved
with algos/astar. It picks a random wall from the growing frontier each step,
which gives many short branches radiating from the start, a different texture
from the long corridors of depth-first search.

Run directly for a demo:  python prim.py [width] [height] [seed]
"""

from __future__ import annotations

import heapq
import random
import sys
from itertools import count
from typing import Callable, Hashable, Iterable, TypeVar

Node = TypeVar("Node", bound=Hashable)
Cell = tuple[int, int]  # (row, col) in cell coordinates
Edge = tuple[Node, Node, float]
Neighbors = Callable[[Node], Iterable[tuple[Node, float]]]

DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def prim_mst(nodes: Iterable[Node], neighbors: Neighbors) -> list[Edge]:
    """Return the edges (u, v, weight) of a minimum spanning forest.

    The graph must be undirected: every edge must be listed from both ends with
    the same weight. Negative weights are fine. A connected graph of n nodes
    gives n - 1 edges; each extra component gives one fewer.
    """
    tie = count()  # breaks ties in the heap without comparing nodes
    in_tree: set[Node] = set()
    tree: list[Edge] = []

    for root in nodes:
        if root in in_tree:
            continue
        # Grow a new tree from root (lazy Prim: stale heap entries are skipped on pop).
        in_tree.add(root)
        heap: list[tuple[float, int, Node, Node]] = [
            (w, next(tie), root, v) for v, w in neighbors(root)
        ]
        heapq.heapify(heap)
        while heap:
            w, _, u, v = heapq.heappop(heap)
            if v in in_tree:
                continue
            in_tree.add(v)
            tree.append((u, v, w))
            for x, wx in neighbors(v):
                if x not in in_tree:
                    heapq.heappush(heap, (wx, next(tie), v, x))
    return tree


def total_weight(edges: Iterable[Edge]) -> float:
    return sum(w for _, _, w in edges)


def prim_maze(width: int, height: int, seed: int | None = None) -> list[str]:
    """Return a perfect maze built by randomized Prim's algorithm.

    Start with one cell in the maze. Keep a frontier of walls between a maze cell
    and an outside cell; pull a random wall from it, and if the far cell is still
    outside, knock the wall down and add that cell's walls to the frontier.

    Same layout as algos/maze: cell (r, c) is at grid (2r + 1, 2c + 1),
    'S' at the top-left cell and 'G' at the bottom-right.
    """
    if width < 1 or height < 1:
        raise ValueError("maze must be at least 1x1 cells")
    rng = random.Random(seed)
    grid = [["#"] * (2 * width + 1) for _ in range(2 * height + 1)]

    def add(cell: Cell) -> None:
        r, c = cell
        grid[2 * r + 1][2 * c + 1] = "."
        visited.add(cell)
        for dr, dc in DIRECTIONS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < height and 0 <= n[1] < width and n not in visited:
                frontier.append((cell, n))

    visited: set[Cell] = set()
    frontier: list[tuple[Cell, Cell]] = []
    add((0, 0))
    while frontier:
        # Pick a random wall in O(1): swap it to the end and pop.
        i = rng.randrange(len(frontier))
        frontier[i], frontier[-1] = frontier[-1], frontier[i]
        (r1, c1), (r2, c2) = frontier.pop()
        if (r2, c2) in visited:
            continue
        grid[r1 + r2 + 1][c1 + c2 + 1] = "."  # the wall square between the two cells
        add((r2, c2))

    grid[1][1] = "S"
    grid[2 * height - 1][2 * width - 1] = "G"
    return ["".join(row) for row in grid]


if __name__ == "__main__":
    # A small weighted graph first, then a maze.
    graph = {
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
    mst = prim_mst(graph, lambda u: graph[u])
    print("MST:", ", ".join(f"{u}-{v} ({w:g})" for u, v, w in mst))
    print(f"total weight {total_weight(mst):g}\n")

    args = [int(a) for a in sys.argv[1:4]]
    w, h = (args + [20, 10])[:2]
    seed = args[2] if len(args) > 2 else None
    print("\n".join(prim_maze(w, h, seed)))
