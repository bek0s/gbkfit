"""
Where the light of a pixel lands along the trace of a disperser, on the
pixels of a detector (see pixel_footprints): the geometry of slitless
spectra (see ObservationSlitlessSpectra).
"""

import numpy as np
import numpy.typing as npt


__all__ = [
    'pixel_footprint',
    'pixel_footprints'
]

# The segments of a chunk of pixel_footprints (a bound of its memory)
_FOOTPRINT_CHUNK = 20000

# The nodes and weights of the rule of Gauss and Legendre of 3 nodes on
# [-1, 1]
_GAUSS_LEGENDRE_3 = (
    (-np.sqrt(0.6), 5 / 9), (0.0, 8 / 9), (np.sqrt(0.6), 5 / 9))

# The responses of the pixels of an image to light along an axis, by the
# distance u from their centres (pixels): of the pixels of the detector,
# a box of a pixel; of pixels resampled from them by drizzle (of a
# square kernel of a pixel), the box spread by a pixel more, a triangle.
# Each has the places of its kinks and its integral from -inf to u,
# piecewise of that degree in u
_PIXEL_RESPONSES = dict(
    box=((-0.5, 0.5), 1, lambda u: np.clip(u + 0.5, 0.0, 1.0)),
    triangle=((-1.0, 0.0, 1.0), 2, lambda u: np.where(
        u < 0, np.clip(u + 1, 0.0, 1.0) ** 2 / 2,
        1 - np.clip(1 - u, 0.0, 1.0) ** 2 / 2)))


def pixel_footprint(
        start: tuple[float, float],
        end: tuple[float, float],
        size: tuple[float, float] = (1, 1),
        response: str = 'box'
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return where the light of a box (a pixel, or a part of it) lands
    when it is moved uniformly along a straight segment: the light of
    the box centred at 0, spread evenly over the copies of the box
    centred on the segment from start to end (in pixels), in each pixel
    (p, q) of the grid.

    The fraction in a pixel is the mean over the segment of the overlap
    of the moved box with it, over the area of the box: the integral
    over t in [0, 1] of o_x(p - x(t)) o_y(q - y(t)) / (w_x w_y), where
    (x, y) moves from start to end and o_x(s) is the integral of the
    response of the pixel along x over an interval of the width w_x of
    the box, s from its centre (likewise o_y): of a box of a pixel (the
    pixels of the detector), or of a triangle of two (pixels resampled
    from those of the detector by drizzle, of a square kernel of a
    pixel). Between the values of t where either factor has a kink, the
    product is a polynomial (a quadratic, or a quartic), so Simpson's
    rule (or that of Gauss and Legendre of 3 nodes) on each such
    interval is exact. The fractions add up to 1.

    Parameters
    ----------
    start, end : tuple of float
        The ends of the segment (x, y).
    size : tuple of float, optional
        The widths of the box (pixels); a pixel by default.
    response : str, optional
        The response of the pixels: 'box' (the default) or 'triangle'.

    Returns
    -------
    p, q : np.ndarray
        The pixels that get light (integers).
    weights : np.ndarray
        The fraction of the light in each.
    """
    _, p, q, weights = pixel_footprints([start], [end], [size], response)
    return p, q, weights


def pixel_footprints(
        starts: npt.ArrayLike,
        ends: npt.ArrayLike,
        sizes: npt.ArrayLike | None = None,
        response: str = 'box'
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the footprints of boxes moved along segments
    (see pixel_footprint), from starts to ends (of shape (n, 2),
    pixels), of the given sizes (of shape (n, 2); pixels by default), on
    pixels of a response: the segment of each fraction, its pixel (p, q)
    and the fraction (none, of no segments).

    Parameters
    ----------
    starts, ends : array_like
        The ends of the segments (x, y; of shape (n, 2)).
    sizes : array_like, optional
        The widths of the boxes (pixels; of shape (n, 2)); a pixel by
        default.
    response : str, optional
        The response of the pixels: 'box' (the default) or 'triangle'.

    Returns
    -------
    index : np.ndarray
        The segment of each fraction (integers).
    p, q : np.ndarray
        The pixel of each fraction (integers).
    weights : np.ndarray
        The fractions.
    """
    starts = np.asarray(starts, dtype=float).reshape(-1, 2)
    ends = np.asarray(ends, dtype=float).reshape(-1, 2)
    sizes = (
        np.ones_like(starts) if sizes is None
        else np.asarray(sizes, dtype=float).reshape(-1, 2))
    if not len(starts):
        return (np.empty(0, dtype=int), np.empty(0, dtype=int),
                np.empty(0, dtype=int), np.empty(0))
    out: list[list[np.ndarray]] = [[], [], [], []]
    for first in range(0, len(starts), _FOOTPRINT_CHUNK):
        chunk = slice(first, first + _FOOTPRINT_CHUNK)
        for k, part in enumerate(_footprints(
                starts[chunk], ends[chunk], sizes[chunk], response, first)):
            out[k].append(part)
    index, p, q, weights = (np.concatenate(parts) for parts in out)
    return index, p.astype(int), q.astype(int), weights


def _overlap(
        s: np.ndarray, width: np.ndarray, response: str
) -> np.ndarray:
    """
    Return the light that a pixel of a response takes from an interval
    of light of a width, whose centre is s from its own (the integral of
    the response over the interval).
    """
    integral = _PIXEL_RESPONSES[response][2]
    return integral(s + width / 2) - integral(s - width / 2)


def _footprints(
        starts: np.ndarray,
        ends: np.ndarray,
        sizes: np.ndarray,
        response: str,
        first: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the footprints of a chunk of boxes and segments on pixels of
    a response (see pixel_footprints), the first of which is of the
    index first.
    """
    knots, degree, _ = _PIXEL_RESPONSES[response]
    ax, ay = starts[:, 0:1], starts[:, 1:2]
    lx, ly = ends[:, 0:1] - ax, ends[:, 1:2] - ay
    wx, wy = sizes[:, 0:1], sizes[:, 1:2]
    # The pixels within w / 2 of the segment and the response
    reach = sizes / 2 + max(knots)
    corner = np.floor(np.minimum(starts, ends) - reach)
    span = (np.ceil(np.maximum(starts, ends) + reach) + 1 - corner).max(
        axis=0)
    ox, oy = (o.ravel() for o in np.meshgrid(
        np.arange(span[0]), np.arange(span[1])))
    p, q = corner[:, 0:1] + ox, corner[:, 1:2] + oy
    # The kinks: p - x(t) or q - y(t) at a knot of the response, less
    # or plus w / 2
    breaks = [np.zeros_like(p), np.ones_like(p)]
    for pixel, origin, length, width in (
            (p, ax, lx, wx), (q, ay, ly, wy)):
        for knot in knots:
            for side in (-0.5, 0.5):
                breaks.append(np.divide(
                    pixel - knot - side * width - origin, length,
                    out=np.zeros_like(pixel), where=length != 0))
    t = np.sort(np.clip(np.stack(breaks, axis=-1), 0, 1), axis=-1)

    def overlap(t_: np.ndarray) -> np.ndarray:
        return (_overlap(p[..., None] - ax[..., None] - t_ * lx[..., None],
                         wx[..., None], response)
                * _overlap(q[..., None] - ay[..., None] - t_ * ly[..., None],
                           wy[..., None], response))
    t0, t1 = t[..., :-1], t[..., 1:]
    if degree == 1:
        # Simpson's rule on each interval, of the values at the breaks
        # shared by the intervals on either side
        at_breaks = overlap(t)
        weights = np.sum((t1 - t0) / 6 * (
            at_breaks[..., :-1] + 4 * overlap((t0 + t1) / 2)
            + at_breaks[..., 1:]), axis=-1)
    else:
        # That of Gauss and Legendre of 3 nodes, exact for quintics
        weights = sum(
            weight * np.sum((t1 - t0) / 2 * overlap(
                (t0 + t1) / 2 + node * (t1 - t0) / 2), axis=-1)
            for node, weight in _GAUSS_LEGENDRE_3)
    weights = weights / (wx * wy)
    keep = weights > 0
    index = np.broadcast_to(
        first + np.arange(len(starts))[:, None], p.shape)
    return index[keep], p[keep], q[keep], weights[keep]


def unique_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the distinct rows of an array and the index of the distinct
    row of each row (as np.unique with axis=0, by a faster lexical
    sort).
    """
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    new = np.ones(len(rows), dtype=bool)
    new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    inverse = np.empty(len(rows), dtype=int)
    inverse[order] = np.cumsum(new) - 1
    return ordered[new], inverse
