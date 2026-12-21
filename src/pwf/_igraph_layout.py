"""Private module: igraph's Fruchterman-Reingold layout, reproduced operation by operation.

rwf's ``plot_cfa_gg(layout = "spring")`` calls ``igraph::layout_with_fr(g, niter = 1000)``. The start
positions and the small jitter of every step are drawn from R's generator (igraph's R package installs
``igraph_rng_R``, whose ``get_real`` is ``unif_rand()``), so after ``set.seed(s)`` the picture is
fixed. This module gives the same coordinates, and leaves the generator where R leaves it, when it is
fed ``pwf.get_rng()`` after ``pwf.set_seed(s)``.

Ported from the C core bundled with the R package igraph 2.3.4 (``src/vendor/cigraph``):

* ``src/layout/fruchterman_reingold.c``: ``igraph_layout_fruchterman_reingold`` and
  ``igraph_layout_i_fr`` (the non-grid version, which igraph uses up to 1000 vertices).
* ``src/layout/layout_random.c``: ``igraph_i_layout_random_bounded`` (the random start).
* ``src/random/random.c``: ``igraph_rng_get_unif``, i.e. ``unif_rand() * (h - l) + l``.
* ``src/connectivity/components.c``: ``igraph_is_connected`` (weak), which switches the repulsion.

Operation order matters for the last bits (the iteration is chaotic over 1000 steps), so the arithmetic
is the C code's, expression by expression. The repulsion loop is vectorised without changing any
number: the force on vertex k is the sum of one term per other vertex j, added in the order j = 0, 1,
...; ``np.cumsum`` adds in that order (it is not a pairwise sum), and ``(x_j - x_k)`` negated is
exactly ``(x_k - x_j)``, so each term is the C code's term to the last bit.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from pwf._r_random import RRandom, get_rng


def _is_connected(n: int, edges: Sequence[tuple[int, int]]) -> bool:
    """``igraph_is_connected(mode = WEAK)``: the null graph is not connected, one vertex is."""
    if n == 0:
        return False
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = [False] * n
    seen[0] = True
    stack = [0]
    count = 1
    while stack:
        v = stack.pop()
        for u in adj[v]:
            if not seen[u]:
                seen[u] = True
                count += 1
                stack.append(u)
    return count == n


def _rng_unif(rng: RRandom, low: float, high: float) -> float:
    """``igraph_rng_get_unif(rng, l, h)``: ``l == h`` gives h without drawing; a result equal to h is redrawn."""
    if low == high:
        return high
    while True:
        r = float(rng._unif(1)[0]) * (high - low) + low
        if r != high:
            return r


def _random_bounded(n: int, rng: RRandom, minx, maxx, miny, maxy) -> np.ndarray:
    """``igraph_i_layout_random_bounded``: x then y of vertex 0, then of vertex 1, ... uniform in the box."""
    width = math.sqrt(n)
    height = width
    dminx, dmaxx, dminy, dmaxy = -width / 2, width / 2, -height / 2, height / 2
    # the bounds widen the default box, as the C code does
    if minx is not None and len(minx) > 0:
        m = max(minx)
        if m == math.inf:
            raise ValueError("Infinite lower coordinate bound for graph layout.")
        if m > dmaxx:
            dmaxx += m
    if maxx is not None and len(maxx) > 0:
        m = min(maxx)
        if m == -math.inf:
            raise ValueError("Negative infinite upper coordinate bound for graph layout.")
        if m < dminx:
            dminx -= m
    if miny is not None and len(miny) > 0:
        m = max(miny)
        if m == math.inf:
            raise ValueError("Infinite lower coordinate bound for graph layout.")
        if m > dmaxy:
            dmaxy += m
    if maxy is not None and len(maxy) > 0:
        m = min(maxy)
        if m == -math.inf:
            raise ValueError("Negative infinite upper coordinate bound for graph layout.")
        if m < dminy:
            dminy -= m
    res = np.empty((n, 2))
    for i in range(n):
        x1 = minx[i] if minx is not None else dminx
        x2 = maxx[i] if maxx is not None else dmaxx
        y1 = miny[i] if miny is not None else dminy
        y2 = maxy[i] if maxy is not None else dmaxy
        if not math.isfinite(x1):
            x1 = -width / 2
        if not math.isfinite(x2):
            x2 = width / 2
        if not math.isfinite(y1):
            y1 = -height / 2
        if not math.isfinite(y2):
            y2 = height / 2
        res[i, 0] = _rng_unif(rng, x1, x2)
        res[i, 1] = _rng_unif(rng, y1, y2)
    return res


def _repulsion_scalar(res: np.ndarray, conn: bool, C: float, rng: RRandom) -> tuple[list[float], list[float]]:
    """The C repulsion loops as written (pairs v < u), with the redraw when two vertices coincide."""
    n = res.shape[0]
    dispx = [0.0] * n
    dispy = [0.0] * n
    for v in range(n):
        for u in range(v + 1, n):
            dx = float(res[v, 0] - res[u, 0])
            dy = float(res[v, 1] - res[u, 1])
            dlen = dx * dx + dy * dy
            while dlen == 0:
                dx = _rng_unif(rng, -1e-9, 1e-9)
                dy = _rng_unif(rng, -1e-9, 1e-9)
                dlen = dx * dx + dy * dy
            if conn:
                dispx[v] += dx / dlen
                dispy[v] += dy / dlen
                dispx[u] -= dx / dlen
                dispy[u] -= dy / dlen
            else:
                rdlen = math.sqrt(dlen)
                dispx[v] += dx * (C - dlen * rdlen) / (dlen * C)
                dispy[v] += dy * (C - dlen * rdlen) / (dlen * C)
                dispx[u] -= dx * (C - dlen * rdlen) / (dlen * C)
                dispy[u] -= dy * (C - dlen * rdlen) / (dlen * C)
    return dispx, dispy


def _repulsion_vector(res: np.ndarray, conn: bool, C: float) -> tuple[list[float], list[float]] | None:
    """The same sums for all vertices at once; None when two vertices coincide (the C code then draws)."""
    n = res.shape[0]
    x = res[:, 0]
    y = res[:, 1]
    dx = x[:, None] - x[None, :]   # dx[k, j] = x_k - x_j
    dy = y[:, None] - y[None, :]
    dlen = dx * dx + dy * dy
    off = ~np.eye(n, dtype=bool)
    if (dlen[off] == 0).any():
        return None
    np.fill_diagonal(dlen, 1.0)    # the diagonal term is set to 0 below; 1.0 only avoids 0/0
    if conn:
        tx = dx / dlen
        ty = dy / dlen
    else:
        rdlen = np.sqrt(dlen)
        f = (C - dlen * rdlen)
        den = dlen * C
        tx = dx * f / den
        ty = dy * f / den
    tx[~off] = 0.0
    ty[~off] = 0.0
    # a sequential sum over j = 0..n-1: adding the 0.0 of the diagonal changes no value
    return np.cumsum(tx, axis=1)[:, -1].tolist(), np.cumsum(ty, axis=1)[:, -1].tolist()


def layout_with_fr(n_vertices: int, edges: Sequence[tuple[int, int]], niter: int = 500,
                   start_temp: float | None = None, coords=None, weights=None,
                   minx=None, maxx=None, miny=None, maxy=None, rng: RRandom | None = None) -> np.ndarray:
    """``igraph::layout_with_fr(graph, niter = niter)`` for a graph with at most 1000 vertices.

    The graph is given as the number of vertices and the edges as 0-based (from, to) pairs in igraph's edge
    order (the data frame's row order for ``graph_from_data_frame``). The random start and the jitter of
    every step come from ``rng`` (default ``pwf.get_rng()``), so ``pwf.set_seed(s)`` first gives
    R's ``set.seed(s)`` and the generator is afterwards in the state R leaves it in.

    Args:
        n_vertices (int): number of vertices.
        edges (Sequence[tuple[int, int]]): (from, to) vertex indices, 0-based.
        niter (int, optional): iterations. Defaults to 500 (igraph's default; rwf's plot_cfa_gg uses 1000).
        start_temp (float, optional): start temperature. Defaults to ``sqrt(n_vertices)``.
        coords (array-like, optional): start positions, n x 2 (then nothing is drawn for the start).
        weights (Sequence[float], optional): positive edge weights.
        minx, maxx, miny, maxy (Sequence[float], optional): per-vertex bounds.
        rng (RRandom, optional): generator to draw from. Defaults to ``pwf.get_rng()``.

    Returns:
        numpy.ndarray: n x 2 coordinates, as igraph returns them.

    Examples:
        >>> from pwf import set_seed
        >>> set_seed(1)
        >>> layout_with_fr(3, [(0, 1), (0, 2)], niter=1000).shape
        (3, 2)
    """
    rng = get_rng() if rng is None else rng
    n = int(n_vertices)
    edges = [(int(a), int(b)) for a, b in edges]
    if n > 1000:
        raise NotImplementedError("igraph switches to its grid version above 1000 vertices; not ported")
    if niter < 0:
        raise ValueError("Number of iterations must be non-negative in Fruchterman-Reingold layout.")
    if start_temp is None:
        start_temp = math.sqrt(n)
    if weights is not None:
        if len(weights) != len(edges):
            raise ValueError("Invalid weight vector length.")
        if len(edges) > 0 and min(weights) <= 0:
            raise ValueError("Weights must be positive for Fruchterman-Reingold layout.")
    for name, b in (("minx", minx), ("maxx", maxx), ("miny", miny), ("maxy", maxy)):
        if b is not None and len(b) != n:
            raise ValueError(f"Invalid {name} vector length.")
    if minx is not None and maxx is not None and not all(a <= b for a, b in zip(minx, maxx)):
        raise ValueError("minx must not be greater than maxx.")
    if miny is not None and maxy is not None and not all(a <= b for a, b in zip(miny, maxy)):
        raise ValueError("miny must not be greater than maxy.")

    # as in the C code: connectivity first, then the random start, then the iterations
    conn = _is_connected(n, edges)
    C = 0.0 if conn else n * math.sqrt(n)
    if coords is not None:
        res = np.array(coords, dtype=float).reshape(-1, 2).copy()
        if res.shape[0] != n:
            raise ValueError("Invalid start position matrix size in Fruchterman-Reingold layout.")
    else:
        res = _random_bounded(n, rng, minx, maxx, miny, maxy)

    temp = start_temp
    difftemp = start_temp / niter if niter > 0 else 0.0
    from_ = [a for a, _ in edges]
    to_ = [b for _, b in edges]
    for _ in range(niter):
        rep = _repulsion_vector(res, conn, C) if n > 1 else ([0.0] * n, [0.0] * n)
        if rep is None:  # two vertices on the same spot: the C loop order decides which draws go where
            rep = _repulsion_scalar(res, conn, C, rng)
        dispx, dispy = rep

        # attractive forces, edge by edge in igraph's order
        for e in range(len(edges)):
            v = from_[e]
            u = to_[e]
            dx = float(res[v, 0] - res[u, 0])
            dy = float(res[v, 1] - res[u, 1])
            w = weights[e] if weights is not None else 1.0
            dlen = math.sqrt(dx * dx + dy * dy) * w
            dispx[v] -= dx * dlen
            dispy[v] -= dy * dlen
            dispx[u] += dx * dlen
            dispy[u] += dy * dlen

        # the update draws x then y jitter of vertex 0, then of vertex 1, ...: 2n numbers in this order.
        # (a draw equal to the upper bound would be redrawn in C; with 32-bit uniforms that cannot happen here)
        jitter = rng._unif(2 * n) * (1e-9 - -1e-9) + -1e-9
        dx = np.array(dispx) + jitter[0::2]
        dy = np.array(dispy) + jitter[1::2]
        displen = np.sqrt(dx * dx + dy * dy)
        big = displen > temp
        dx = np.where(big, dx * (temp / displen), dx)
        dy = np.where(big, dy * (temp / displen), dy)
        move = displen > 0
        res[:, 0] = np.where(move, res[:, 0] + dx, res[:, 0])
        res[:, 1] = np.where(move, res[:, 1] + dy, res[:, 1])
        if minx is not None:
            res[:, 0] = np.where(res[:, 0] < minx, minx, res[:, 0])
        if maxx is not None:
            res[:, 0] = np.where(res[:, 0] > maxx, maxx, res[:, 0])
        if miny is not None:
            res[:, 1] = np.where(res[:, 1] < miny, miny, res[:, 1])
        if maxy is not None:
            res[:, 1] = np.where(res[:, 1] > maxy, maxy, res[:, 1])
        temp -= difftemp
    return res
