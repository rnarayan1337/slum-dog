# algos

A collection of interesting algorithms and small projects.

- [astar](astar/) — A* shortest-path search on a 2D grid (4- or 8-way).
- [maze](maze/) — perfect-maze generation by randomized depth-first search; output solvable with `astar`.
- [union_find](union_find/) — disjoint-set forest with path compression and union by size, plus a randomized-Kruskal maze generator built on it.
- [dijkstra](dijkstra/) — Dijkstra shortest paths with a binary heap, on any graph or a weighted terrain grid; checked against Bellman-Ford and A*.
- [prim](prim/) — Prim minimum spanning trees with a binary heap (checked against Kruskal and brute force), plus a randomized-Prim maze generator.
- [wilson](wilson/) — uniform random perfect mazes by loop-erased random walks (Wilson's algorithm); a chi-square test confirms uniformity and shows DFS is biased.
