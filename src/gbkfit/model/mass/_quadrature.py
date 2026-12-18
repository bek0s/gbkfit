"""
The composite Gauss-Legendre quadratures of mass models: panels of
bounded widths in ln x, cut where a function bends, and the cumulative
integral on them.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt


# The composite Gauss-Legendre quadratures of the masses of disks
# (see panel_edges): the nodes of each panel, the largest widths of the
# panels in ln R (or ln theta), and the smallest of their edges but 0,
# relative to the largest one
PANEL_NODES = 8
PANEL_WIDTH = 0.2
PANEL_SMALLEST = 1e-8


def panel_edges(top: float, cuts: np.ndarray) -> np.ndarray:
    """
    Return the edges of the panels of a composite quadrature from 0 to
    top: 0, then at most PANEL_WIDTH apart in ln from
    PANEL_SMALLEST times top, and the given cuts.
    """
    start = np.log(PANEL_SMALLEST * top)
    count = int(np.ceil((np.log(top) - start) / PANEL_WIDTH))
    return np.unique(np.concatenate(
        [[0.0], np.exp(np.linspace(start, np.log(top), count + 1)), cuts]))


def panel_nodes(
        edges: np.ndarray, count: int = PANEL_NODES
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the nodes and the weights of the Gauss-Legendre quadratures
    of count nodes on the panels between the edges (along the last axis;
    e.g. one row for each of several quadratures), flat over the panels
    of each: of shape (..., panels * count).
    """
    nodes, weights = np.polynomial.legendre.leggauss(count)
    middle = (edges[..., 1:] + edges[..., :-1]) / 2
    half = np.diff(edges, axis=-1) / 2
    shape = edges.shape[:-1] + (-1,)
    return ((middle[..., None] + half[..., None] * nodes).reshape(shape),
            (half[..., None] * weights).reshape(shape))


def cumulative_integral(
        f: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
        cuts: npt.ArrayLike = ()
) -> np.ndarray:
    """
    Return int_0^x f(t) dt at each of the points x (at least 0; any
    shape), of a function of an array of t, by composite Gauss-Legendre
    quadrature of all at once: on the panels of panel_edges, cut at the
    points and the cuts (where f bends or ends; exact for polynomials of
    a degree below 2 PANEL_NODES between them).
    """
    x = np.asarray(x, dtype=float)
    points = np.maximum(x.ravel(), 0)
    if not np.any(points > 0):
        return np.zeros(x.shape)
    edges = panel_edges(points.max(), np.concatenate(
        [points[points > 0], np.asarray(cuts, dtype=float)]))
    # Each panel alone: the integrals between the edges
    nodes, weights = panel_nodes(np.stack([edges[:-1], edges[1:]], axis=1))
    sums = np.concatenate(
        [[0], np.cumsum(np.sum(weights * f(nodes), axis=1))])
    return sums[np.searchsorted(edges, points)].reshape(x.shape)
