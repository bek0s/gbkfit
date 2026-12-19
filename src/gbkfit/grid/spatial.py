"""
The axes on the sky of grids: the positions of their pixels in the frame
of the model, in arcsec from the reference pixel of the grid
(see sky_positions), and the placing of other grids (e.g. that of the
image of a primary beam) by their RA and Dec (see pixels_on), as
gnomonic projections.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from gbkfit.constants import ARCSEC_PER_RADIAN
from .coords import Grid


__all__ = [
    'check_overlap',
    'frame_to_frame',
    'frame_to_pixels',
    'pixels_on',
    'positions_to_pixels',
    'sky_positions',
    'sky_to_pixel',
    'x_axis_pa',
    'x_axis_rota'
]


def sky_positions(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the positions on the sky of the pixels of a grid.

    The positions are in the frame of the model: arcsec from the
    reference pixel, +x to the west and +y to the north, so the pixel
    grid is rotated in it by its rotation (see Coords).

    Parameters
    ----------
    grid : Grid
        The grid; only its x and y axes are used.

    Returns
    -------
    tuple of ndarray
        The x and y of the centres of the pixels, each of shape
        (ny, nx).
    """
    size_x, size_y = grid.size[:2]
    zero_x, zero_y = grid.zero()[:2]
    step_x, step_y = grid.coords.step[:2]
    j, i = np.mgrid[0:size_y, 0:size_x]
    x = zero_x + i * step_x
    y = zero_y + j * step_y
    rota = np.radians(grid.coords.rota)
    return (x * np.cos(rota) - y * np.sin(rota),
            x * np.sin(rota) + y * np.cos(rota))


def sky_to_pixel(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the map from the sky to the pixels of a grid.

    The map is the inverse of sky_positions, with the sky in the frame
    of the model:

        pixel = matrix @ sky + offset

    Parameters
    ----------
    grid : Grid
        The grid; only its x and y axes are used.

    Returns
    -------
    tuple of ndarray
        The matrix (2, 2) and the offset (2,).
    """
    rota = np.radians(grid.coords.rota)
    rotation = np.array([
        [np.cos(rota), np.sin(rota)],
        [-np.sin(rota), np.cos(rota)]])
    matrix = rotation / np.asarray(grid.coords.step[:2], float)[:, None]
    return matrix, np.asarray(grid.coords.rpix[:2], float)


def x_axis_rota(position_angle: float) -> float:
    """
    Return the rotation of a grid whose +x axis is at a position angle
    (e.g. that of a slit along x, which is quoted so).

    The rotation (see Coords) is the position angle of the +y axis. On
    a sky of north up and east to the left, +x is 90 degrees clockwise
    of +y (to the west, at a rotation of 0; see sky_positions), so the
    rotation is 90 degrees more than the position angle of +x.

    Parameters
    ----------
    position_angle : float
        The position angle of the +x axis (degrees, north through east).

    Returns
    -------
    float
        The rotation of the grid (degrees).
    """
    return position_angle + 90


def x_axis_pa(rota: float) -> float:
    """
    Return the position angle of the +x axis of a grid of a rotation
    (the inverse of x_axis_rota).

    Parameters
    ----------
    rota : float
        The rotation of the grid (degrees; see Coords).

    Returns
    -------
    float
        The position angle of its +x axis (degrees, north through east).
    """
    return rota - 90


def pixels_on(grid: Grid, other: Grid) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the pixel coordinates, on another grid, of the pixels of a
    grid, by their RA and Dec.

    The positions on the sky of both grids are gnomonic (TAN)
    projections around their reference pixels.

    Parameters
    ----------
    grid : Grid
        The grid whose pixels are placed; only its x and y axes are
        used.
    other : Grid
        The grid of the pixel coordinates (e.g. that of an image to
        sample at the pixels of grid); only its x and y axes are used.

    Returns
    -------
    tuple of ndarray
        The x and y pixel coordinates (0-based) on other of the centres
        of the pixels of grid, each of shape (ny, nx) of grid.

    References
    ----------
    Calabretta, M. R., & Greisen, E. W. 2002, A&A, 395, 1077 (TAN)
    """
    return frame_to_pixels(*sky_positions(grid), grid.coords.rval, other)


def frame_to_pixels(
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        rval: Sequence[float],
        other: Grid
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the pixel coordinates, on a grid, of positions in the frame
    of a reference RA and Dec, by their RA and Dec (see frame_to_frame
    and positions_to_pixels).

    Parameters
    ----------
    x, y : array_like
        The positions (arcsec from the reference, +x to the west and +y
        to the north; see sky_positions).
    rval : Sequence of float
        The RA and Dec (degrees) of the reference of the frame.
    other : Grid
        The grid of the pixel coordinates; only its x and y axes are
        used.

    Returns
    -------
    tuple of ndarray
        The x and y pixel coordinates (0-based) on other of the
        positions, of their shape.
    """
    return positions_to_pixels(
        *frame_to_frame(x, y, rval, other.coords.rval), other)


def frame_to_frame(
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        rval: Sequence[float],
        other_rval: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the positions, in the frame of another reference RA and Dec,
    of positions in the frame of a reference, by their RA and Dec.

    Both frames are gnomonic (TAN) projections around their references.

    Parameters
    ----------
    x, y : array_like
        The positions (arcsec from the reference, +x to the west and +y
        to the north; see sky_positions).
    rval, other_rval : Sequence of float
        The RA and Dec (degrees) of the two references.

    Returns
    -------
    tuple of ndarray
        The x and y (arcsec) of the positions in the frame of
        other_rval, of their shape.

    References
    ----------
    Calabretta, M. R., & Greisen, E. W. 2002, A&A, 395, 1077 (TAN)
    """
    return _from_sky(*_to_sky(x, y, rval), other_rval)


def positions_to_pixels(
        x: npt.ArrayLike, y: npt.ArrayLike, grid: Grid
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the pixel coordinates, on a grid, of positions in its frame:
    the inverse of sky_positions (see sky_to_pixel).

    Parameters
    ----------
    x, y : array_like
        The positions (arcsec from the reference pixel of the grid, +x
        to the west and +y to the north; see sky_positions).
    grid : Grid
        The grid; only its x and y axes are used.

    Returns
    -------
    tuple of ndarray
        The x and y pixel coordinates (0-based), of the shape of the
        positions.
    """
    matrix, offset = sky_to_pixel(grid)
    return (matrix[0, 0] * x + matrix[0, 1] * y + offset[0],
            matrix[1, 0] * x + matrix[1, 1] * y + offset[1])


def check_overlap(grid: Grid, other: Grid, name: str) -> None:
    """
    Check that another grid covers some of the pixels of a grid on the
    sky.

    Parameters
    ----------
    grid : Grid
        The grid whose pixels must be covered.
    other : Grid
        The grid that must cover them.
    name : str
        What other is, for messages (e.g. 'the primary beam image').

    Raises
    ------
    ValueError
        If other covers none of the pixels of grid (e.g. because one of
        them has the wrong RA and Dec).
    """
    pixel_x, pixel_y = pixels_on(grid, other)
    size_x, size_y = other.size[:2]
    if not np.any(
            (pixel_x >= -0.5) & (pixel_x <= size_x - 0.5)
            & (pixel_y >= -0.5) & (pixel_y <= size_y - 0.5)):
        x, y = _from_sky(
            *np.radians(other.coords.rval[:2]), grid.coords.rval)
        # Adding 0 makes -0 (of the same RA or Dec) 0
        x, y = x + 0.0, y + 0.0
        raise ValueError(
            f"{name} does not cover any of the pixels it is used on: by "
            f"their RA and Dec, its reference pixel is at x = {x:.6g}, "
            f"y = {y:.6g} arcsec from theirs; check the world coordinates "
            f"of both, or give its rval")


def _to_sky(
        x: npt.ArrayLike, y: npt.ArrayLike, rval: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the RA and Dec (radians) of positions in the frame of a grid
    (arcsec; see sky_positions) with the reference RA and Dec rval
    (degrees), as a gnomonic (TAN) projection.

    It is written out, not that of astropy.wcs, which gives the same but
    takes some 2.75 times as long, for callers that project on every
    evaluation.
    """
    ra0, dec0 = np.radians(rval[:2])
    east = -np.asarray(x) / ARCSEC_PER_RADIAN
    north = np.asarray(y) / ARCSEC_PER_RADIAN
    denominator = np.cos(dec0) - north * np.sin(dec0)
    ra = ra0 + np.arctan2(east, denominator)
    dec = np.arctan2(
        np.sin(dec0) + north * np.cos(dec0), np.hypot(east, denominator))
    return ra, dec


def _from_sky(
        ra: npt.ArrayLike, dec: npt.ArrayLike, rval: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of _to_sky."""
    ra0, dec0 = np.radians(rval[:2])
    cos_distance = (
        np.sin(dec0) * np.sin(dec)
        + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0))
    east = np.cos(dec) * np.sin(ra - ra0) / cos_distance
    north = (
        np.cos(dec0) * np.sin(dec)
        - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_distance
    return -east * ARCSEC_PER_RADIAN, north * ARCSEC_PER_RADIAN
