"""
The critical curves of a lens mapping and its caustics: where the
mapping of the image onto a source plane is singular (the determinant
of its Jacobian is 0, its magnification infinite), on the image and on
the source plane.
"""

from collections.abc import Callable
from typing import NamedTuple

import contourpy
import numpy as np


__all__ = [
    'CriticalCurves',
    'critical_curves',
    'mapping_determinant'
]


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
    """
    critical: tuple[np.ndarray, ...]
    caustics: tuple[np.ndarray, ...]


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
        mapping: Callable[
            [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        mapped: tuple[np.ndarray, np.ndarray] | None = None
) -> CriticalCurves:
    """
    Return the critical curves of a lens mapping over a regular grid of
    the image, and its caustics: the contours where the determinant of
    its Jacobian is 0 (see mapping_determinant), and those curves mapped
    onto the source plane. A curve of fewer than three points (e.g. cut
    at a corner of the grid) is left out.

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

    Returns
    -------
    CriticalCurves
        The critical curves and the caustics.
    """
    if mapped is None:
        mapped = mapping(*np.meshgrid(axis_x, axis_y))
    determinant = mapping_determinant(
        *mapped, axis_x[1] - axis_x[0], axis_y[1] - axis_y[0])
    lines = contourpy.contour_generator(
        axis_x, axis_y, determinant).lines(0.0)
    critical = tuple(line for line in lines if len(line) >= 3)
    caustics = tuple(
        np.column_stack(mapping(line[:, 0], line[:, 1]))
        for line in critical)
    return CriticalCurves(critical, caustics)
