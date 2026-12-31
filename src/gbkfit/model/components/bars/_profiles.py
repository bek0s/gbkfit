"""
The radial profiles of a bar (see ComponentProfiles), along the distance
from its centre in its plane: the means around its axis of its surface
density seen face-on, and of its motion, if it moves, of the speeds and
the dispersions of its stars at the midplane, within its rmax only,
where it has stars. And the means that the gravity of a mass that
follows it takes: of its density (mean_density), and of its outline
(outline_means). And the light of a profile beyond a radius
(share_beyond).
"""

import math
from typing import TYPE_CHECKING

import numpy as np

from gbkfit.driver import Driver
from gbkfit.params import ParamValues
from .._profiles import (
    ComponentProfiles, MOTION_FAMILIES, at_midplane, directional_dispersions,
    isotropic)
from ..light_profiles import LightProfile
from ..stage import ComponentState
from ..traits import DPT_DIRECTION_DEFAULT
from .shapes import BarShape

if TYPE_CHECKING:
    from .bar import Bar


# The azimuths of each quarter of a circle, those of Gauss-Legendre
# quadrature: of the mean of the outline of a bar for its gravity (of a
# width of a quarter, to 0.05% of the rotation in it), and of its
# profiles
_NOUTLINE = 24
_NPROFILE = 48

# The edges of the rings that the light of a profile is added up in,
# over the radius to which it is (see share_beyond)
_RING_EDGES = np.concatenate(([0.0], np.geomspace(1e-4, 1, 33)))


def quarter_azimuths(number: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the azimuths (radians, from 0 to a quarter of a turn) and the
    weights (of the sum 1) of a mean over a quarter of a circle.
    """
    x, w = np.polynomial.legendre.leggauss(number)
    return np.pi / 4 * (x + 1), w / 2


def outline_means(
        shape: BarShape, params: ParamValues
) -> list[tuple[float, float]]:
    """
    Return the terms of the mean of a bar around the axis of its plane:
    of each azimuth of a quarter of its outline (the others are the
    same), its radius over its distance from the centre there
    (see BarShape.outline), and its share of the mean.
    """
    azimuths, weights = quarter_azimuths(_NOUTLINE)
    outline = shape.outline(params, azimuths)
    return list(zip(outline.tolist(), weights.tolist()))


def mean_density(bar: Bar, params: ParamValues, R: np.ndarray) -> np.ndarray:
    """
    Return the mean around the axis of its plane of the surface density
    of a bar seen face-on, at the distances R from its centre (arcsec).
    """
    azimuths, weights = quarter_azimuths(_NPROFILE)
    radii = np.asarray(R, dtype=float)[:, None] \
        * bar.bar_shape().outline(params, azimuths)
    return bar.profile().projected_density(
        params, 1.0, 0.0, radii, np.zeros(1)) @ weights


def share_beyond(
        profile: LightProfile, params: ParamValues, radius: float
) -> float:
    """
    Return the share of the light of a profile, seen face-on, beyond a
    radius (arcsec), at the values of its parameters: its flux less the
    integral of its surface density to there, by Gauss-Legendre
    quadrature in rings that grow from its centre (see _RING_EDGES).
    """
    flux = profile.flux(params)
    if not flux > 0:
        return 0.0
    x, w = np.polynomial.legendre.leggauss(8)
    half = np.diff(_RING_EDGES)[:, None] * radius / 2
    r = _RING_EDGES[:-1, None] * radius + half * (x + 1)
    within = np.sum(2 * np.pi * r * half * w * profile.projected_density(
        params, 1.0, 0.0, r, np.zeros(1)))
    return float(1 - within / flux)


def bar_families(bar: Bar) -> dict[str, tuple[float, float]]:
    """
    Return the families of the profiles of a bar
    (see Component.profile_families): those of its motion, if it moves,
    to its rmax, beyond which it has no stars; its density; and its
    orientation.
    """
    families = dict.fromkeys(MOTION_FAMILIES, (0.0, bar.rmax())) \
        if bar.moves() else {}
    return families | dict.fromkeys(
        ('density', 'orientation'), (0.0, math.inf))


class BarProfiles(ComponentProfiles):
    """
    The profiles of a bar: means around the axis of its plane, of its
    traits from their plan on the given driver.
    """

    def __init__(self, bar: Bar, driver: Driver):
        self._bar = bar
        self._motion = bar.traits_motion()
        self._plan = None if self._motion is None \
            else bar.traits_plan(driver)
        azimuths, weights = quarter_azimuths(_NPROFILE)
        # Its dispersion traits need not be the same in every quarter
        turns = np.pi / 2 * np.arange(4)
        self._azimuths = (turns[:, None] + azimuths).ravel()
        self._weights = np.tile(weights / 4, 4)

    def isotropic(self) -> bool:
        return self._motion is None or isotropic(self._motion)

    def density(self, params: ParamValues, R: np.ndarray) -> np.ndarray:
        return mean_density(self._bar, params, R)

    def _speed(
            self, params: ParamValues, state: ComponentState | None,
            R: np.ndarray, direction: str
    ) -> np.ndarray:
        # The stream along the curves of its shape goes in and out as
        # much, and around the axis, it is p V s / R (Euler's theorem on
        # homogeneous functions, of s)
        if direction != 'tan':
            return self._where_lit(R, np.zeros(len(R)))
        radii = self._shape_radii(params, R)
        points = radii.ravel()
        speeds = np.sum(
            self._plan.evaluate_polar_traits(params, 'vpt', points, 0.0)
            * at_midplane(
                self._motion, self._plan, params, 'vht',
                points[:, None])[..., 0], axis=0, dtype=float)
        around = params['p'] * speeds.reshape(radii.shape) \
            * self._outline(params)
        return self._where_lit(
            R, params['omega'] * R + around @ self._weights)

    def _dispersion(
            self, params: ParamValues, state: ComponentState | None,
            R: np.ndarray, direction: str | None
    ) -> np.ndarray:
        radii = self._shape_radii(params, R)
        # (its dispersion traits take the factor one in height)
        values = self._plan.evaluate_polar_traits(
            params, 'dpt', radii, np.degrees(self._azimuths))

        def along(name: str) -> np.ndarray:
            return directional_dispersions(
                self._motion, values, radii, (name,))[0]
        if direction is None or self.isotropic():
            total = along(DPT_DIRECTION_DEFAULT)
        elif direction == 'ver':
            total = along('ver')
        else:
            # Its ellipsoid, along the axes of the bar, seen along the
            # radius or around it
            cos, sin = np.cos(self._azimuths), np.sin(self._azimuths)
            if direction == 'tan':
                cos, sin = sin, cos
            total = np.hypot(along('along') * cos, along('across') * sin)
        return self._where_lit(R, total @ self._weights)

    def _outline(self, params: ParamValues) -> np.ndarray:
        """Return its outline at the azimuths of the means."""
        return self._bar.bar_shape().outline(params, self._azimuths)

    def _shape_radii(self, params: ParamValues, R: np.ndarray) -> np.ndarray:
        """
        Return the radii of its shape at the distances R from its
        centre and the azimuths of the means, a row for each distance.
        """
        return np.asarray(R, dtype=float)[:, None] * self._outline(params)

    def _where_lit(self, R: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Return values of its motion at the radii R, NaN beyond its rmax,
        where it has no stars to move (see bar_families).
        """
        return np.where(R <= self._bar.rmax(), values, np.nan)
