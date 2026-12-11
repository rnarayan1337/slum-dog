"""Union-Find (disjoint-set forest) with path compression and union by size.

Tracks a partition of elements into disjoint sets. `find` returns a set's
representative (its root); `union` merges two sets. With both optimisations,
any sequence of m operations on n elements runs in O(m * alpha(n)) time,
where alpha is the inverse Ackermann function (at most 4 for any real n).

Elements can be any hashable value and are added on first use, so the
structure works for ints, grid cells, strings, and so on.

Also includes `kruskal_maze`, a perfect-maze generator built on Union-Find
(randomized Kruskal's algorithm). It writes the same format as algos/maze,
so its mazes can be solved with algos/astar.

Run directly for a demo:  python union_find.py [width] [height] [seed]
"""

from __future__ import annotations

import random
import sys
from collections.abc import Hashable, Iterable
from typing import Generic, TypeVar

T = TypeVar("T", bound=Hashable)


class UnionFind(Generic[T]):
    def __init__(self, elements: Iterable[T] = ()) -> None:
        self._parent: dict[T, T] = {}
        self._size: dict[T, int] = {}
        self._count = 0
        for x in elements:
            self.add(x)

    def add(self, x: T) -> None:
        """Add x as a singleton set (no-op if it is already present)."""
        if x not in self._parent:
            self._parent[x] = x
            self._size[x] = 1
            self._count += 1

    def find(self, x: T) -> T:
        """Return the representative of x's set, adding x if it is new."""
        self.add(x)
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression, done iteratively so long chains can't hit the recursion limit.
        while self._parent[x] != root:
            self._parent[x], x = root, self._parent[x]
        return root

    def union(self, a: T, b: T) -> bool:
        """Merge the sets holding a and b. Return False if they were already joined."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._size[ra] < self._size[rb]:  # union by size: hang the smaller tree under the larger
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size.pop(rb)
        self._count -= 1
        return True

    def connected(self, a: T, b: T) -> bool:
        return self.find(a) == self.find(b)

    def set_size(self, x: T) -> int:
        """Number of elements in x's set."""
        return self._size[self.find(x)]

    def groups(self) -> list[list[T]]:
        """All sets, each as a list of its elements."""
        out: dict[T, list[T]] = {}
        for x in self._parent:
            out.setdefault(self.find(x), []).append(x)
        return list(out.values())

    @property
    def count(self) -> int:
        """Number of disjoint sets."""
        return self._count

    def __len__(self) -> int:
        return len(self._parent)

    def __contains__(self, x: object) -> bool:
        return x in self._parent


def kruskal_maze(width: int, height: int, seed: int | None = None) -> list[str]:
    """Return a perfect maze built by randomized Kruskal's algorithm.

    Every wall between two adjacent cells is a candidate edge. Shuffle them, then
    knock down each wall whose two cells are not yet connected; Union-Find makes
    that check near O(1). The result is a random spanning tree with many short
    dead ends, unlike the long winding corridors of depth-first search.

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

    edges = [((r, c), (r, c + 1)) for r in range(height) for c in range(width - 1)]
    edges += [((r, c), (r + 1, c)) for r in range(height - 1) for c in range(width)]
    rng.shuffle(edges)

    uf: UnionFind[tuple[int, int]] = UnionFind((r, c) for r in range(height) for c in range(width))
    for (r1, c1), (r2, c2) in edges:
        if uf.union((r1, c1), (r2, c2)):
            grid[r1 + r2 + 1][c1 + c2 + 1] = "."  # the wall square between the two cells
            if uf.count == 1:
                break

    grid[1][1] = "S"
    grid[2 * height - 1][2 * width - 1] = "G"
    return ["".join(row) for row in grid]


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:4]]
    w, h = (args + [20, 10])[:2]
    seed = args[2] if len(args) > 2 else None
    print("\n".join(kruskal_maze(w, h, seed)))
