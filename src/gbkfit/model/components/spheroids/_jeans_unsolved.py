"""
The stars of a spheroid for which the Jeans equations have no solution
(see unsolved_stars), and how much of its light may be theirs
(UnsolvedLimit).
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import scipy.ndimage

from gbkfit.params import ModelEvaluationError


# The lines of sight that unsolved_stars looks along: their distances
# from the centre on the sky, geometric over _SPAN; their angles from
# the major axis there (a quarter of the sky holds them all: the
# spheroid is the same on both sides of its axis and of its midplane);
# and the points along each, geometric over _SPAN on both sides of the
# plane of the sky through the centre
_SKY_RADII = 32
_SKY_ANGLES = 7
_SIGHT_POINTS = 72
_SPAN = 1e4


class UnsolvedLimit(NamedTuple):
    """
    How much of the light of a spheroid may be of stars for which the
    Jeans equations have no solution (see unsolved_stars): the largest
    share of that of a line of sight (light), of those up to a radius
    from its centre on the sky (radius, arcsec).
    """
    radius: float
    light: float


class UnsolvedStars(NamedTuple):
    """
    The stars of a spheroid for which the Jeans equations have no
    solution (see unsolved_stars): the largest share of the light of a
    line of sight that is theirs, up to radius (arcsec) from the centre
    on the sky, and the distance of the nearest of them from the centre
    (arcsec).
    """
    light: float
    radius: float
    nearest: float

    def __str__(self) -> str:
        return (
            f"the Jeans equations have no solution for some of its stars, "
            f"the nearest {self.nearest:.3g} arcsec from its centre: up to "
            f"{100 * self.light:.3g}% of the light of a line of sight "
            f"within {self.radius:.3g} arcsec of it (solved_radius)")


def unsolved_stars(
        nu: np.ndarray,
        vphi2: np.ndarray,
        r: np.ndarray,
        rmax: float,
        position: Callable[
            [np.ndarray, np.ndarray], Sequence[np.ndarray]],
        incl: float,
        limit: UnsolvedLimit,
        values: str
) -> UnsolvedStars | None:
    """
    Return the stars of a spheroid for which the Jeans equations have no
    solution, where <v_phi^2> is negative (or not a number), which no
    stars have; None if no model sees any.

    A model of one anisotropy can have such stars far out, beyond any
    data, and hold where the data are (<v_phi^2> at a point does not
    take that at others). What tells is the light they give to what is
    seen: their share of that of each line of sight, in front of and
    behind the stars that the data are of (a share of the whole light
    would let a centre without a solution through; and a distance alone,
    stars just beyond it that give the edge of the data most of its
    light).

    What they give a line of sight does not count below the round-off of
    the brightest one in float32, which no model sees (e.g. a Gaussian
    profile far within a large rmax, whose steep fall outweighs the
    gravity there).

    Parameters
    ----------
    nu, vphi2 : np.ndarray
        The density of the light and <v_phi^2> at the points of the
        tables of the spheroid.
    r : np.ndarray
        The distances of the points from the centre (arcsec).
    rmax : float
        The radius of the sphere of the tables (arcsec), which holds the
        light.
    position : Callable
        The positions on the two axes of the tables (in points from the
        first) of the points (R, z), z >= 0 (arcsec); those before the
        first point are taken there.
    incl : float
        The inclination of the spheroid (degrees).
    limit : UnsolvedLimit
        How much of the light may be theirs.
    values : str
        The values of its parameters, for messages (e.g. "beta_z =
        0.2").

    Raises
    ------
    ModelEvaluationError
        If more of the light is theirs than the limit lets through (an
        error, not NaN tables: a comparison would score a model of NaN
        as one without values there, a flat chi-square that can beat a
        real fit; a fitter takes the error as a point it cannot
        evaluate).
    """
    unsolved = (nu > 0) & ~(vphi2 >= 0) & (r <= rmax)
    if not unsolved.any():
        return None
    # The points of the lines of sight: x along the major axis on the
    # sky, y along the minor one, and depth to the observer
    angles = np.linspace(0, np.pi / 2, _SKY_ANGLES)
    radii = limit.radius * np.geomspace(1 / _SPAN, 1, _SKY_RADII)[:, None]
    x, y = (radii * f(angles) for f in (np.cos, np.sin))
    side = rmax * np.geomspace(1 / _SPAN, 1, _SIGHT_POINTS)
    depth = np.concatenate((-side[::-1], [0], side))
    cosi, sini = np.cos(np.radians(incl)), np.sin(np.radians(incl))
    R = np.hypot(x[..., None], y[..., None] * cosi - depth * sini)
    z = np.abs(y[..., None] * sini + depth * cosi)
    # The light of each, and that of the stars without a solution
    with np.errstate(divide='ignore'):
        points = np.maximum(position(R, z), 0)
    inside = np.hypot(R, z) <= rmax
    light, theirs = (
        np.trapezoid(inside * scipy.ndimage.map_coordinates(
            density, points, order=1, mode='nearest'), depth)
        for density in (nu, nu * unsolved))
    seen = theirs > np.finfo(np.float32).eps * np.max(light)
    if not seen.any():
        return None
    share = float(np.max(theirs[seen] / light[seen]))
    stars = UnsolvedStars(share, limit.radius, float(np.min(r[unsolved])))
    if share > limit.light:
        raise ModelEvaluationError(
            f"{stars}, above the {100 * limit.light:.3g}% of "
            f"unsolved_light, at {values} (<v_phi^2> is negative there: "
            f"the pressure outweighs the gravity)")
    return stars
