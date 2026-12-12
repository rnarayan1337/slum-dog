"""Dijkstra's shortest paths with a binary heap, on general graphs and weighted grids.

`dijkstra` works on any graph given as a neighbors function, so it can run on
the grids from algos/astar and algos/maze as well as on plain adjacency dicts.

Weighted grid format: a list of strings where
  '#' is a wall, 'S' is the start, 'G' is the goal,
  a digit '1'-'9' is terrain that costs that much to enter,
  and anything else is open ground with cost 1.
A diagonal step costs sqrt(2) times the cost of the square it enters.

With every square costing 1, Dijkstra finds the same path costs as A* does:
A* with a zero heuristic *is* Dijkstra.

Run directly for a demo:  python dijkstra.py
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import Callable, Hashable, Iterable, TypeVar

Node = TypeVar("Node", bound=Hashable)
Point = tuple[int, int]  # (row, col)
Neighbors = Callable[[Node], Iterable[tuple[Node, float]]]


def dijkstra(
    neighbors: Neighbors, source: Node, target: Node | None = None
) -> tuple[dict[Node, float], dict[Node, Node]]:
    """Single-source shortest paths.

    Returns (dist, prev): dist maps each settled node to its distance from source,
    prev maps each node (except source) to its predecessor on a shortest path.
    If target is given, the search stops as soon as target is settled.
    Edge weights must be non-negative.
    """
    tie = count()  # breaks ties in the heap without comparing nodes
    heap: list[tuple[float, int, Node]] = [(0.0, next(tie), source)]
    best: dict[Node, float] = {source: 0.0}
    prev: dict[Node, Node] = {}
    dist: dict[Node, float] = {}

    while heap:
        d, _, u = heapq.heappop(heap)
        if u in dist:
            continue  # stale heap entry
        dist[u] = d
        if u == target:
            break
        for v, w in neighbors(u):
            if w < 0:
                raise ValueError(f"negative edge weight {w} from {u!r} to {v!r}")
            nd = d + w
            if v not in dist and nd < best.get(v, float("inf")):
                best[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, next(tie), v))
    return dist, prev


def path_to(prev: dict[Node, Node], source: Node, target: Node) -> list[Node] | None:
    """Rebuild the path from source to target (inclusive), or None if target was not reached."""
    if target != source and target not in prev:
        return None
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return path[::-1]


def shortest_path(
    neighbors: Neighbors, source: Node, target: Node
) -> tuple[float, list[Node]] | None:
    """Return (cost, path) from source to target, or None if unreachable."""
    dist, prev = dijkstra(neighbors, source, target)
    if target not in dist:
        return None
    return dist[target], path_to(prev, source, target)


class WeightedGrid:
    def __init__(self, rows: list[str]):
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("grid must be non-empty and rectangular")
        self.rows = rows
        self.height = len(rows)
        self.width = len(rows[0])

    def find(self, ch: str) -> Point:
        for r, line in enumerate(self.rows):
            c = line.find(ch)
            if c != -1:
                return (r, c)
        raise ValueError(f"{ch!r} not found in grid")

    def passable(self, p: Point) -> bool:
        r, c = p
        return 0 <= r < self.height and 0 <= c < self.width and self.rows[r][c] != "#"

    def cost(self, p: Point) -> int:
        ch = self.rows[p[0]][p[1]]
        return int(ch) if ch in "123456789" else 1

    def neighbors(self, p: Point, diagonal: bool = False) -> list[tuple[Point, float]]:
        r, c = p
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if diagonal:
            steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        out = []
        for dr, dc in steps:
            n = (r + dr, c + dc)
            if not self.passable(n):
                continue
            if dr and dc:
                # Don't cut corners through walls.
                if not (self.passable((r + dr, c)) and self.passable((r, c + dc))):
                    continue
                out.append((n, 2**0.5 * self.cost(n)))
            else:
                out.append((n, float(self.cost(n))))
        return out


def grid_path(
    grid: WeightedGrid, start: Point, goal: Point, diagonal: bool = False
) -> tuple[float, list[Point]] | None:
    """Cheapest path across a weighted grid as (cost, path), or None if unreachable."""
    if not (grid.passable(start) and grid.passable(goal)):
        return None
    return shortest_path(lambda p: grid.neighbors(p, diagonal), start, goal)


def render(grid: WeightedGrid, path: list[Point]) -> str:
    cells = [list(row) for row in grid.rows]
    for r, c in path:
        if cells[r][c] not in "SG":
            cells[r][c] = "*"
    return "\n".join("".join(row) for row in cells)


# A swamp ('9') lies across the straight route down. Wading through costs 30;
# walking around it through the gap costs less, even past the hills ('2').
DEMO = [
    "S...............",
    "................",
    "999999992##.....",
    "999999992##.....",
    "999999992##.....",
    "................",
    "G...............",
]


if __name__ == "__main__":
    grid = WeightedGrid(DEMO)
    start, goal = grid.find("S"), grid.find("G")
    for diagonal in (False, True):
        result = grid_path(grid, start, goal, diagonal)
        label = "8-way" if diagonal else "4-way"
        if result is None:
            print(f"{label}: no path")
        else:
            cost, path = result
            print(f"{label}: cost {cost:.2f}, {len(path) - 1} steps\n{render(grid, path)}\n")
