"""
The fixed point x = g(x) of a map of flat arrays (see fixed_point), by
Anderson acceleration.

Anderson acceleration (type II, Walker & Ni 2011) takes as the next
point the map of the combination of the last points whose residuals
cancel best (least squares), the residual of a point x being

    g(x) - x

a secant method in many dimensions, which needs no derivatives of the
map. Plain repetition of the map (Picard) converges only where the map
contracts, and slowly where it barely does; Anderson converges in fewer
passes there (the layers of a galaxy in its own gravity: 8-17 passes to
1e-12, for 11-31 of Picard), and where the map does not contract but
has a fixed point (the same layers with the local term of Palatini f(R)
gravity, where Picard oscillates and diverges: 16-38 passes). Its change
is not monotonic (it can grow for a pass or two): dropping the passes
before where it grows, and taking half a step, slowed it down more than
3 times on those layers, and stopped it where it settles.
scipy.optimize.anderson (Anderson mixing with a line search) evaluates
the map more often (900 times, for 160 passes here, on a contracting
linear map of 50 unknowns) and does not stop where the change grows.

References
----------
Walker H. F., Ni P., 2011, SIAM J. Numer. Anal. 49, 1715
"""

import dataclasses
from collections.abc import Callable

import numpy as np


__all__ = [
    'FixedPoint',
    'fixed_point'
]


# The last passes whose points and residuals the next point combines
_DEPTH = 5

# The change, over the smallest so far, beyond which there is no fixed
# point near (see fixed_point): the passes that settle the layers of a
# galaxy rise to at most 2.6 times it
_DIVERGED = 1e3


@dataclasses.dataclass(frozen=True)
class FixedPoint:
    """
    The result of a search for a fixed point (see fixed_point).

    Attributes
    ----------
    x : numpy.ndarray
        The last point.
    passes : int
        The number of passes (evaluations of the map).
    change : float
        The change of the last pass (see fixed_point).
    settled : bool
        Whether it settled: the change is below the tolerance.
    growing : bool
        If it did not settle, whether the change grew beyond 1000 times
        its smallest (there is no fixed point near).
    """
    x: np.ndarray
    passes: int
    change: float
    settled: bool
    growing: bool


def fixed_point(
        g: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
        change: Callable[[np.ndarray, np.ndarray], float],
        tolerance: float,
        passes: int
) -> FixedPoint:
    """
    Return the fixed point x = g(x) of a map of flat arrays, by Anderson
    acceleration on the last 5 passes (see the module docstring).

    It stops at the first point whose change is below the tolerance, or
    where the change grows beyond 1000 times the smallest so far (there
    is no fixed point near), or after the given number of passes. The
    points are those of the same start every time, so that the fixed
    point is a function of the map alone.

    Parameters
    ----------
    g : callable
        The map, of a flat array to one of the same size.
    x : numpy.ndarray
        The start.
    change : callable
        The change of a point to its map, change(x, g(x)) (e.g. the
        largest absolute difference).
    tolerance : float
        The change below which the point is the fixed point.
    passes : int
        The most passes (evaluations of the map).

    Returns
    -------
    FixedPoint
        The last point, and how the search ended.

    Raises
    ------
    ValueError
        If there is not at least one pass.
    """
    if passes < 1:
        raise ValueError(f"the passes must be at least 1; they are {passes}")
    points: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    smallest = np.inf
    for done in range(1, passes + 1):
        mapped = g(x)
        size = change(x, mapped)
        if size < tolerance:
            return FixedPoint(x, done, size, True, False)
        smallest = min(smallest, size)
        if size > _DIVERGED * smallest:
            return FixedPoint(x, done, size, False, True)
        residual = mapped - x
        points = [*points, x][-(_DEPTH + 1):]
        residuals = [*residuals, residual][-(_DEPTH + 1):]
        x = mapped
        if len(points) > 1:
            dx = np.diff(points, axis=0).T
            dr = np.diff(residuals, axis=0).T
            gamma = np.linalg.lstsq(dr, residual, rcond=None)[0]
            x = mapped - (dx + dr) @ gamma
    return FixedPoint(x, passes, size, False, False)
