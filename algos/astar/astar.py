"""A* pathfinding on a 2D grid.

Grid format: a list of strings where
  '#' is a wall, 'S' is the start, 'G' is the goal, anything else is open.

Run directly for a demo:  python astar.py
"""

from __future__ import annotations

import heapq
from itertools import count
from typing import Iterator

Point = tuple[int, int]  # (row, col)


def manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def octile(a: Point, b: Point) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (2**0.5 - 1) * min(dr, dc)


class Grid:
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

    def neighbors(self, p: Point, diagonal: bool = False) -> Iterator[tuple[Point, float]]:
        r, c = p
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if diagonal:
            steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for dr, dc in steps:
            n = (r + dr, c + dc)
            if not self.passable(n):
                continue
            if dr and dc:
                # Don't cut corners through walls.
                if not (self.passable((r + dr, c)) and self.passable((r, c + dc))):
                    continue
                yield n, 2**0.5
            else:
                yield n, 1.0


def astar(grid: Grid, start: Point, goal: Point, diagonal: bool = False) -> list[Point] | None:
    """Return the shortest path from start to goal (inclusive), or None if unreachable."""
    if not (grid.passable(start) and grid.passable(goal)):
        return None

    h = octile if diagonal else manhattan
    tie = count()  # breaks ties in the heap without comparing points
    open_heap: list[tuple[float, int, Point]] = [(h(start, goal), next(tie), start)]
    came_from: dict[Point, Point] = {}
    g: dict[Point, float] = {start: 0.0}
    closed: set[Point] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        if current in closed:
            continue  # stale heap entry
        closed.add(current)

        for nxt, cost in grid.neighbors(current, diagonal):
            new_g = g[current] + cost
            if new_g < g.get(nxt, float("inf")):
                g[nxt] = new_g
                came_from[nxt] = current
                heapq.heappush(open_heap, (new_g + h(nxt, goal), next(tie), nxt))
    return None


def render(grid: Grid, path: list[Point]) -> str:
    cells = [list(row) for row in grid.rows]
    for r, c in path:
        if cells[r][c] not in "SG":
            cells[r][c] = "*"
    return "\n".join("".join(row) for row in cells)


DEMO = [
    "S.....#.........",
    ".####.#.######..",
    ".#....#......#..",
    ".#.#######...#..",
    ".#.......#...#..",
    ".#######.#####..",
    "..............G.",
]


if __name__ == "__main__":
    grid = Grid(DEMO)
    start, goal = grid.find("S"), grid.find("G")
    for diagonal in (False, True):
        path = astar(grid, start, goal, diagonal)
        label = "8-way" if diagonal else "4-way"
        if path is None:
            print(f"{label}: no path")
        else:
            print(f"{label}: {len(path) - 1} steps\n{render(grid, path)}\n")
