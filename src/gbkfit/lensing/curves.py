"""
The critical curves of a lens mapping and its caustics: where the
mapping of the image onto a source plane is singular (the determinant
of its Jacobian is 0, its magnification infinite), on the image and on
the source plane.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple, TypeAlias

import contourpy
import numpy as np


__all__ = [
    'CriticalCurves',
    'critical_curves',
    'mapping_determinant'
]


# A lens mapping: of arrays of the x and y of points of the image, those
# of their positions on the source plane (arcsec)
Mapping: TypeAlias = Callable[
    [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

# The critical curves that a grid does not resolve, which are found
# again between its points: those narrower than this many of its steps;
# how far from those of the grid they can be (steps), and the points of
# each
_RESOLVED = 16
_REACH = 2
_POINTS = 96

# The steps of the differences and the radius of the circles about the
# centres of a lens (see _cut), as fractions of the step of the grid
_FINE = 0.01


class CriticalCurves(NamedTuple):
    """
    The critical curves of a lens mapping and its caustics
    (see critical_curves).

    Attributes
    ----------
    critical : tuple of np.ndarray
        The critical curves on the image: the points of each, an array
        of shape (n, 2) of their x and y (arcsec).
    caustics : tuple of np.ndarray
        The caustics: the critical curves mapped onto the source plane,
        in their order.
    cuts : tuple of np.ndarray
        The cuts, on the source plane: the edge that a singular centre
        whose deflection jumps there (e.g. of an isothermal lens) has in
        place of a caustic, across which a source gains or loses an
        image, though no critical curve maps onto it.
    """
    critical: tuple[np.ndarray, ...]
    caustics: tuple[np.ndarray, ...]
    cuts: tuple[np.ndarray, ...]


def mapping_determinant(
        source_x: np.ndarray,
        source_y: np.ndarray,
        step_x: float,
        step_y: float
) -> np.ndarray:
    """
    Return the determinant of the Jacobian of a lens mapping sampled on
    a regular grid of the image, d beta / d theta, by central
    differences between its points (one-sided at its edges;
    see np.gradient): 1 over the magnification, signed (negative where
    the image is mirrored).

    Parameters
    ----------
    source_x, source_y : np.ndarray
        The positions on the source plane of the points of the grid, of
        shape (ny, nx).
    step_x, step_y : float
        The steps of the grid along its rows and its columns (arcsec;
        the grid may be rotated on the sky).

    Returns
    -------
    np.ndarray
        The determinant at each point, of shape (ny, nx).
    """
    dx_dj, dx_di = np.gradient(source_x)
    dy_dj, dy_di = np.gradient(source_y)
    return (dx_di * dy_dj - dx_dj * dy_di) / (step_x * step_y)


def critical_curves(
        axis_x: np.ndarray,
        axis_y: np.ndarray,
        mapping: Mapping,
        mapped: tuple[np.ndarray, np.ndarray] | None = None,
        centres: Sequence[tuple[float, float]] = ()
) -> CriticalCurves:
    """
    Return the critical curves of a lens mapping over a regular grid of
    the image, and its caustics: the contours where the determinant of
    its Jacobian is 0 (see mapping_determinant), and those curves mapped
    onto the source plane. A curve of fewer than three points (e.g. cut
    at a corner of the grid) is left out.

    One that the grid does not resolve is found again between its
    points, and left out if it is not there: the differences of the grid
    across a singular centre change sign, though the determinant does
    not.

    Parameters
    ----------
    axis_x, axis_y : np.ndarray
        The axes of the grid, evenly spaced: the x of its columns and
        the y of its rows (arcsec).
    mapping : callable
        The mapping: of arrays of the x and y of points of the image
        (arcsec), those of their positions on the source plane (e.g.
        theta - alpha of a lens, or the rays of a plane of a
        MultiPlane).
    mapped : tuple of np.ndarray, optional
        The positions on the source plane of the points of the grid, of
        shape (ny, nx), if known (e.g. as shown too); by default, of the
        mapping.
    centres : Sequence of tuple of float, optional
        The points of the image where the mapping can be singular (x, y;
        arcsec), whose cuts are looked for (e.g. the centres of the
        pieces of a lens).

    Returns
    -------
    CriticalCurves
        The critical curves, the caustics and the cuts.
    """
    if mapped is None:
        mapped = mapping(*np.meshgrid(axis_x, axis_y))
    determinant = mapping_determinant(
        *mapped, axis_x[1] - axis_x[0], axis_y[1] - axis_y[0])
    lines = contourpy.contour_generator(
        axis_x, axis_y, determinant).lines(0.0)
    step = min(abs(axis_x[1] - axis_x[0]), abs(axis_y[1] - axis_y[0]))
    critical = tuple(
        found for line in lines if len(line) >= 3
        and (found := line if np.ptp(line, axis=0).max() > _RESOLVED * step
             else _found_again(line, mapping, step)) is not None)
    caustics = tuple(
        np.column_stack(mapping(line[:, 0], line[:, 1]))
        for line in critical)
    cuts = tuple(
        cut for centre in centres
        if (cut := _cut(centre, mapping, _FINE * step)) is not None)
    return CriticalCurves(critical, caustics, cuts)


def _found_again(
        line: np.ndarray, mapping: Mapping, step: float
) -> np.ndarray | None:
    """
    Return a critical curve of a few steps of a grid, found between its
    points: along the normal of each of _POINTS points of the curve of
    the grid, near it (see _REACH), where the determinant of the mapping
    itself is 0; None if it is not 0 there for most.
    """
    along = np.concatenate(
        [[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    places = np.linspace(0, along[-1], _POINTS)
    points = np.column_stack([
        np.interp(places, along, line[:, axis]) for axis in (0, 1)])
    tangent = np.gradient(points, axis=0)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) \
        / np.maximum(np.hypot(*tangent.T), 1e-12)[:, None]

    def determinant(offsets: np.ndarray) -> np.ndarray:
        # At the points moved along their normals
        x, y = (points + offsets[:, None] * normal).T
        h = _FINE * step
        (xe, ye), (xw, yw) = mapping(x + h, y), mapping(x - h, y)
        (xn, yn), (xs, ys) = mapping(x, y + h), mapping(x, y - h)
        return ((xe - xw) * (yn - ys) - (xn - xs) * (ye - yw)) / (2 * h) ** 2

    # The change of sign nearest to the curve of the grid, then halved
    tried = np.linspace(-_REACH * step, _REACH * step, 40 * _REACH + 1)
    signs = np.sign([
        determinant(np.full(_POINTS, offset)) for offset in tried])
    changes = signs[1:] != signs[:-1]
    has_one = changes.any(axis=0)
    if np.count_nonzero(has_one) < _POINTS / 2:
        return None
    away = np.abs((tried[1:] + tried[:-1]) / 2)[:, None]
    nearest = np.where(changes, away, np.inf).argmin(axis=0)
    low, high = tried[nearest], tried[nearest + 1]
    of_low = signs[nearest, np.arange(_POINTS)]
    for _ in range(30):
        middle = (low + high) / 2
        is_low = np.sign(determinant(middle)) == of_low
        low, high = (
            np.where(is_low, middle, low), np.where(is_low, high, middle))
    return (points + ((low + high) / 2)[:, None] * normal)[has_one]


def _cut(
        centre: tuple[float, float], mapping: Mapping, radius: float
) -> np.ndarray | None:
    """
    Return the cut of a centre of a lens (see CriticalCurves): what a
    circle of a tiny radius about it is mapped onto, if it is as large
    of one ten times smaller; None if it shrinks with it (the mapping is
    smooth there) or grows (the deflection diverges, e.g. of a point
    mass).
    """
    angle = np.linspace(0, 2 * np.pi, 2 * _POINTS + 1)

    def mapped(radius: float) -> np.ndarray:
        return np.column_stack(mapping(
            centre[0] + radius * np.cos(angle),
            centre[1] + radius * np.sin(angle)))

    cut, smaller = mapped(radius), mapped(radius / 10)
    size, of_smaller = np.ptp(cut, axis=0).max(), np.ptp(smaller, axis=0).max()
    is_kept = abs(of_smaller - size) < 0.1 * size and size > 10 * radius
    return cut if is_kept else None
