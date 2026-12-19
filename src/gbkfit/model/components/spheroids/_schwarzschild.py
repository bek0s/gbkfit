"""
The Schwarzschild kinematics of a spheroid (SchwarzschildMotion): its
stars on a library of orbits in the gravity of its galaxy, whose weights
are solved to fit the data (by an objective); the state of their motion
in each evaluation (OrbitLibraryState, see orbit_library): the potential
of the gravity, the starts of the orbits, the share of each in the
light, and the light the orbits must hold.

References
----------
Schwarzschild M., 1979, ApJ 232, 236
"""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.integrate

from gbkfit.driver import Driver
from gbkfit.params import ParamDesc, ParamValues, ParamVectorDesc
from ..._capabilities import Capability, Need
from .._native import ParamBuffer
from ..stage import ComponentState, GalaxyMass
from ._light import SpheroidLight
from ._motion import SpheroidMotion
from ._orbits import OrbitIntegrator, PotentialTable, SkyGrid, potential_table


# The table of the potential (see potential_table): its radii, geometric
# between rmax times these, their number, and the number of its angles
_TABLE_SPAN = (1e-6, 1e4)
_TABLE_RADII = 300
_TABLE_ANGLES = 17
# The radii of the starts of the orbits, geometric between the radii of
# the spheres that hold these shares of the light, and their largest
# speed, this share of the escape speed
_START_LIGHT = (1e-6, 0.999)
_START_ESCAPE = 0.95
# The cells of the light: shells of the radii geometric between those of
# the spheres that hold these shares of the light (and one within),
# their number, and the number of the bands of the angle from the plane
# in each, of equal solid angles
_CELL_LIGHT = (1e-4, 0.999)
_CELL_RADII = 20
_CELL_ANGLES = 5
# The nodes of the quadrature of the light of a cell along each axis,
# and the radius from which the inner shell is integrated (times its
# outer radius)
_CELL_NODES = 8
_CELL_INNER = 1e-6
# The spread of the dithered starts of an orbit about its first (see
# orbit_library): of their positions, times its radius, and of their
# velocities, times the dispersion there (along each axis)
_DITHER_SPREAD = 0.05
# How the orbits are recorded (see OrbitIntegrator): the records of each
# orbit in time, and its turned copies on the sky
_SAMPLES = 2000
_COPIES = 4
# The most steps of an orbit, per turn (taken or taken again; an orbit
# takes some hundreds per turn, and more close to a black hole)
_STEPS_PER_TURN = 10 ** 5


@dataclasses.dataclass(frozen=True)
class OrbitLibraryState(ComponentState):
    """
    The orbits of the stars of a spheroid of Schwarzschild kinematics in
    one evaluation (see orbit_library): the potential of the gravity of
    its galaxy, the starts of the orbits (dither of each, one orbit
    after the other: an array of shape (norbits dither, 6): x, y, z
    (arcsec) and vx, vy, vz (km/s), in the frame of the spheroid) and
    the share of each orbit of the light of the spheroid (they sum to 1;
    its twin has the same), the edges of the cells of the spheroid
    (radii, arcsec, and angles from the plane, radians) and the light in
    each cell (of both sides of the plane; an array of shape
    (ncell_r, ncell_b)), how long the orbits are integrated
    (see SchwarzschildMotion), the kpc of an arcsec at the galaxy, and
    how (see OrbitIntegrator): the tolerance of the steps, the starts of
    each orbit, the records of each start in time and its turned copies
    on the sky.
    """
    potential: PotentialTable
    starts: np.ndarray
    shares: np.ndarray
    cell_edges: tuple[np.ndarray, np.ndarray]
    cell_light: np.ndarray
    turns: float
    kpc_per_arcsec: float
    tolerance: float
    dither: int
    samples: int = _SAMPLES
    copies: int = _COPIES

    def max_steps(self) -> int:
        """
        Return the most steps of a start: _STEPS_PER_TURN per turn.
        """
        return int(_STEPS_PER_TURN * self.turns)

    def integrator(
            self,
            driver: Driver,
            cells: bool = False,
            sky: Sequence[SkyGrid] = (),
            order: int | None = None,
            nchannels: int | None = None,
            cell_moments: bool = False
    ) -> OrbitIntegrator:
        """
        Return an integrator of its orbits and their twins on the device
        of a driver (see OrbitIntegrator), in float64 whatever the dtype
        of what records them (chaotic orbits turn float32 rounding into
        noise), as it integrates them: recording them in its cells, if
        cells, and on the given sky grids, in the series of the given
        order or the given channels, and the moments of its cells, if
        cell_moments.
        """
        return OrbitIntegrator(
            driver, np.float64, len(self.shares), bundle=self.dither,
            tolerance=self.tolerance, max_steps=self.max_steps(),
            nsamples=self.samples, nphi=self.copies, twins=True,
            cells=self.cell_light.shape if cells else None, sky=sky,
            order=order, nchannels=nchannels, cell_moments=cell_moments)

    def orbit_light(self, factors: npt.ArrayLike) -> np.ndarray:
        """
        Return the light of each orbit and of its twin (2k and 2k + 1),
        of the factors of their shares of the light (their weights,
        see SchwarzschildMotion): the light of the cells times its share
        times its factor, half of it each.
        """
        return np.repeat(self.cell_light.sum() * self.shares / 2, 2) \
            * np.asarray(factors, dtype=float)


def orbit_library(
        light: SpheroidLight,
        rmax: float,
        mass: GalaxyMass,
        norbits: int,
        turns: float,
        seed: int,
        tolerance: float,
        dither: int
) -> OrbitLibraryState:
    """
    Return the orbits of the stars of a spheroid of Schwarzschild
    kinematics in one evaluation (see OrbitLibraryState), of the light
    of the spheroid (see Spheroid.light_density) and its rmax (arcsec),
    in the gravity of its galaxy: norbits orbits of dither starts each,
    integrated for turns periods to the tolerance, of the starts of the
    seed (see SchwarzschildMotion).

    The potential is tabled from rmax times 1e-6 to 1e4. The orbits
    start at radii stratified evenly in ln r between those of the
    spheres that hold 1e-6 and 0.999 of the light, in random directions,
    each with the share of the light of its point (the density times
    r^3: the starts are spread evenly in ln r and in solid angle), and
    velocities in random directions of the isotropic Jeans dispersion of
    the light averaged over angles (a Gaussian along each axis), their
    speed at most 0.95 times the escape speed of the radius. The cells
    are between the radii of the spheres that hold 1e-4 and 0.999 of the
    light (and one within: beyond, the orbits hold too little light for
    its share in a cell to count); their light is their integral, by
    Gauss-Legendre quadrature in ln r and sin(b).

    The first start of each orbit is as above, and its others (with
    dither above 1; drawn after the first starts of all, which they do
    not change) are about it: in positions and velocities off by random
    Gaussian steps along each axis of 0.05 times its radius and 0.05
    times its dispersion, their speeds at most 0.95 times the escape
    speed of their radius. Their share of the light is that of the
    first.
    """
    rng = np.random.default_rng(seed)
    table = potential_table(
        mass.field, mass.context.kpc_per_arcsec,
        (rmax * _TABLE_SPAN[0], rmax * _TABLE_SPAN[1]),
        _TABLE_RADII, _TABLE_ANGLES)
    nodes = table.lnr_zero + table.lnr_step * np.arange(len(table.values))
    nu = _averaged_light(table, light)
    lnr_light = _light_radii(nodes, nu)
    first, last = lnr_light(_START_LIGHT)
    lnr = first + (last - first) * (
        np.arange(norbits) + rng.random(norbits)) / norbits
    directions = rng.normal(size=(norbits, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    normals = rng.normal(size=(norbits, 3))
    r = np.exp(lnr)
    positions = r[:, None] * directions
    density = light(
        np.hypot(positions[:, 0], positions[:, 1]),
        positions[:, 2])[0]
    shares = density * r ** 3
    sigma, escape = _start_speeds(table, nu, lnr)
    velocities = _below_escape(sigma[:, None] * normals, escape)
    starts = np.hstack((positions, velocities))[:, None, :]
    if dither > 1:
        # (the spread of each of the 6 values of the starts of an orbit)
        spread = _DITHER_SPREAD * np.repeat(
            np.column_stack((r, sigma)), 3, axis=1)
        near = starts + spread[:, None, :] * rng.normal(
            size=(norbits, dither - 1, 6))
        _, near_escape = _start_speeds(
            table, nu, np.log(np.linalg.norm(near[:, :, :3], axis=2)))
        near[:, :, 3:] = _below_escape(near[:, :, 3:], near_escape)
        starts = np.concatenate((starts, near), axis=1)
    cell_edges = (
        np.concatenate(([0], np.exp(np.linspace(
            *lnr_light(_CELL_LIGHT), _CELL_RADII)))),
        np.arcsin(np.linspace(0, 1, _CELL_ANGLES + 1)))
    return OrbitLibraryState(
        table, starts.reshape(-1, 6), shares / shares.sum(),
        cell_edges, _cell_light(light, *cell_edges),
        turns, mass.context.kpc_per_arcsec, tolerance, dither)


def _below_escape(velocities: np.ndarray, escape: np.ndarray) -> np.ndarray:
    """
    Return velocities (along the last axis) shortened to at most 0.95
    times the escape speed of each.
    """
    speeds = np.linalg.norm(velocities, axis=-1)
    return velocities * np.minimum(
        1, _START_ESCAPE * escape / speeds)[..., None]


def _angle_weights(table: PotentialTable) -> np.ndarray:
    """
    Return the weights of the averages over the angles of the nodes of a
    potential table, in solid angle: of the integral over the angle b
    from the plane of cos(b) times the values, by the trapezoid rule.
    """
    weights = np.cos(np.linspace(0, np.pi / 2, table.values.shape[1]))
    weights[[0, -1]] /= 2
    return weights / weights.sum()


def _averaged_light(
        table: PotentialTable, light: SpheroidLight
) -> np.ndarray:
    """
    Return the density of the light of a spheroid averaged over angles
    at the radii of a potential table.
    """
    nodes = table.lnr_zero + table.lnr_step * np.arange(len(table.values))
    b = np.linspace(0, np.pi / 2, table.values.shape[1])
    r = np.exp(nodes)[:, None]
    return light(r * np.cos(b), r * np.sin(b))[0] \
        @ _angle_weights(table)


def _light_radii(
        nodes: np.ndarray, nu: np.ndarray
) -> Callable[[Sequence[float]], np.ndarray]:
    """
    Return the function of the ln of the radii of the spheres that hold
    given shares of the light, of its density averaged over angles nu at
    the radii exp(nodes) (the light within the first left out).
    """
    enclosed = scipy.integrate.cumulative_trapezoid(
        4 * np.pi * nu * np.exp(3 * nodes), nodes, initial=0)
    shares, unique = np.unique(enclosed / enclosed[-1], return_index=True)

    def radii(fractions: Sequence[float]) -> np.ndarray:
        return np.interp(fractions, shares, nodes[unique])
    return radii


def _start_speeds(
        table: PotentialTable, nu: np.ndarray, lnr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the isotropic Jeans dispersion of a density of light averaged
    over angles nu at the radii of a potential table
    (sigma^2 nu = int_r^inf nu dPhi/d ln r d ln r), and the escape speed
    in the plane, at the radii exp(lnr).
    """
    nodes = table.lnr_zero + table.lnr_step * np.arange(len(table.values))
    slope = table.values[:, :, 1] @ _angle_weights(table)
    pressure = scipy.integrate.cumulative_trapezoid(
        (nu * slope)[::-1], -nodes[::-1], initial=0)[::-1]
    with np.errstate(divide='ignore', invalid='ignore'):
        log_sigma2 = np.log(pressure / nu)
    finite = np.isfinite(log_sigma2)
    sigma = np.exp(np.interp(lnr, nodes[finite], log_sigma2[finite]) / 2)
    # The potential in the plane, and its limit beyond the table
    plane = table.values[:, 0, :2]
    limit = plane[-1, 0] + plane[-1, 1]
    escape = np.sqrt(2 * np.maximum(
        limit - np.interp(lnr, nodes, plane[:, 0]), 0))
    return sigma, escape


def _cell_light(
        light: SpheroidLight, r_edges: np.ndarray, b_edges: np.ndarray
) -> np.ndarray:
    """
    Return the light of a spheroid in the cells between the radii
    r_edges (the first 0) and the angles from the plane b_edges, of both
    sides of the plane: 4 pi int int nu r^3 d(ln r) d(sin b) over each.
    """
    nodes, node_weights = np.polynomial.legendre.leggauss(_CELL_NODES)
    lnr_edges = np.log(np.concatenate(
        ([r_edges[1] * _CELL_INNER], r_edges[1:])))
    sin_edges = np.sin(b_edges)

    def points(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # The nodes of each interval, and their weights
        half = np.diff(edges)[:, None] / 2
        centre = edges[:-1, None] + half
        return centre + half * nodes, half * node_weights
    lnr, lnr_weights = points(lnr_edges)
    sin_b, sin_weights = points(sin_edges)
    r = np.exp(lnr)[:, :, None, None]
    density = light(r * np.sqrt(1 - sin_b ** 2), r * sin_b)[0]
    return 4 * np.pi * np.einsum(
        'ijkl,ij,kl->ik', density * r ** 3, lnr_weights, sin_weights)


class SchwarzschildMotion(SpheroidMotion):
    """
    The stars of a spheroid in a steady state in the gravity of its
    galaxy, as a superposition of orbits (Schwarzschild 1979). It is a
    library of norbits orbits, started where its light is (each with a
    share of it, see orbit_library), each integrated for turns periods
    of the circular orbit of its energy, and recorded with its twin
    reversed in time (which turns the other way); each orbit the mean of
    dither nearby starts, if dither is above 1 (as the dithering of van
    den Bosch et al. 2008, which smooths the records of chaotic orbits).
    The weights of the orbits fit the data: the parameter 'weights'
    holds the factor of the share of the light of each (2 norbits
    elements: orbit k at 2k, its twin at 2k + 1), which an objective
    solves, e.g. of a solve {type: gauss, mean: 1, std: 1, min: 0,
    likelihood: profiled}: the prior of the factors (mean 1) regularises
    the weights towards the shares of the light (the smaller std, the
    stronger).

    The gravity must be the gradient of a potential (Newtonian), in
    which the orbits keep their energy. The observations of its stars
    are the bins of region_moments of the method gauss_hermite (their V,
    sigma, h3, h4 ...): an objective compares their data with the orbits
    in the series of the data.

    It is that of a spheroid of the given rmax (arcsec, which bounds the
    table of the potential): its orbits in each evaluation (its state,
    and the groundwork of it, see orbit_library), which its weights do
    not change (its state reads none of its parameters). It gives the
    native spheroid no kinematics: the observations of its stars record
    its orbits.

    Parameters
    ----------
    norbits : int
        The number of the orbits (each with its twin).
    turns : float
        How long each orbit is integrated, in periods of the circular
        orbit of its energy.
    seed : int
        The seed of the random numbers of the starts (the same starts in
        every evaluation, so that the orbits change smoothly with the
        gravity).
    tolerance : float
        The tolerance of the error of each step of the integration
        (relative to the length of the position and of the velocity).
    dither : int
        The number of the starts of each orbit.
    rmax : float
        The rmax of the spheroid (arcsec, see Spheroid).
    """

    @staticmethod
    def kind() -> str:
        return 'schwarzschild'

    def __init__(
            self, norbits: int, turns: float, seed: int, tolerance: float,
            dither: int, rmax: float
    ):
        self._norbits = norbits
        self._turns = turns
        self._seed = seed
        self._tolerance = tolerance
        self._dither = dither
        self._rmax = rmax

    def norbits(self) -> int:
        """Return the number of the orbits (each with its twin)."""
        return self._norbits

    def turns(self) -> float:
        """Return how long each orbit is integrated (see the class)."""
        return self._turns

    def seed(self) -> int:
        """Return the seed of the random numbers of the starts."""
        return self._seed

    def tolerance(self) -> float:
        """Return the tolerance of the steps of the integration."""
        return self._tolerance

    def dither(self) -> int:
        """Return the number of the starts of each orbit."""
        return self._dither

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(weights=ParamVectorDesc(
            2 * self._norbits, title='Orbit weights',
            desc="the factor of the share of the light of each orbit "
                 "(orbit k at 2k, its twin at 2k + 1), solved",
            min=0, unit='', default=1))

    def needs(self, label: str) -> tuple[Need, ...]:
        return (
            Need(Capability.MASS, f"{label} need the mass of its galaxy"),
            Need(Capability.POTENTIAL,
                 f"the orbits of {label} take forces that are the gradient "
                 f"of a potential"))

    def takes_light(self) -> bool:
        return True

    def orbit_weights(self) -> str | None:
        return 'weights'

    def groundwork(
            self, light: SpheroidLight, mass: GalaxyMass | None
    ) -> OrbitLibraryState:
        if mass is None:
            raise ValueError(
                "the Schwarzschild kinematics of a spheroid need the mass of "
                "its galaxy")
        return orbit_library(
            light, self._rmax, mass, self._norbits, self._turns, self._seed,
            self._tolerance, self._dither)

    def state(
            self, values: ParamValues, groundwork: object
    ) -> OrbitLibraryState:
        if not isinstance(groundwork, OrbitLibraryState):
            raise ValueError(
                "the Schwarzschild kinematics of a spheroid need its orbits "
                "(see OrbitLibraryState)")
        return groundwork

    def sizes(self) -> dict[str, int]:
        return {}

    def native(
            self, driver: Driver, dtype: np.dtype, buffer: ParamBuffer
    ) -> dict[str, Any]:
        return {}

    def write(
            self,
            buffer: ParamBuffer,
            params: ParamValues,
            state: ComponentState | None
    ) -> None:
        pass
