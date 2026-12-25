"""
The vertical equilibrium of a disk in the stage of its galaxy: the
dispersion that holds up its thickness (see
traits.DispersionEquilibrium), or the thickness that its dispersion
holds up (see traits.RHTraitEquilibrium), in the gravity that each
takes: the rotation of its traits ('rotation'), the vertical force of
the mass of its galaxy ('galaxy'), or the surface density of its fluid
('sheet').
"""

from collections.abc import Callable, Sequence

import astropy.units as u
import numpy as np
import scipy.integrate
from astropy.table import Table

from gbkfit.constants import G
from gbkfit.params import ModelEvaluationError, ParamValues
from ..stage import GalaxyMass
from ._nodal import DiskPlan, NodalDisk
from ._profiles import jeans_dispersions2


def rotation_frequency(
        rotation: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """
    Return the angular frequency of the given rotation (km/s) at the
    radii (arcsec), whichever way the disk turns, in km/s/arcsec:

        Omega = |v| / R

    at the centre, where it is 0 / 0, Omega at the next radius.
    """
    omega = np.divide(
        np.abs(rotation), radii, out=np.zeros_like(rotation, dtype=float),
        where=radii > 0)
    if radii[0] == 0:
        omega[0] = omega[1]
    return omega


def rotation_dispersion(
        radii: np.ndarray,
        lit: Callable[[], np.ndarray],
        heights: np.ndarray,
        rotation: np.ndarray
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'rotation' at the
    radii (arcsec), where the disk has light or not (see check_solved),
    of the given rms heights (arcsec) and rotation (km/s):

        sigma = h Omega

    (see rotation_frequency); 0 where it has no solution and no light.

    Raises
    ------
    ModelEvaluationError
        If the rotation is not finite at a radius with light.
    """
    omega = rotation_frequency(rotation, radii)
    solved = np.isfinite(omega)
    check_solved(
        solved, lit, radii, "the equilibrium 'rotation'",
        "the rotation is not finite")
    return heights * np.where(solved, omega, 0)


def galaxy_dispersion(
        disk: NodalDisk,
        plan: DiskPlan,
        params: ParamValues,
        radii: np.ndarray,
        lit: Callable[[], np.ndarray],
        mass: GalaxyMass
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'galaxy' of a disk
    at its subnodes (radii, arcsec), where it has light or not
    (see check_solved), in the vertical force of the mass of its galaxy
    (see jeans_dispersions2); at the centre, the value at the next
    subnode; 0 where it has no solution and no light.

    Raises
    ------
    ModelEvaluationError
        If the force pulls away from the midplane, or is not finite, at
        a radius with light.
    ValueError
        If a height pdf of the disk does not integrate to 1
        (see rms_heights).
    """
    kpc = mass.context.kpc_per_arcsec

    def vertical_force(R: np.ndarray, z: np.ndarray) -> np.ndarray:
        R, z = np.broadcast_arrays(R, z)
        return mass.field.vertical_force(R * kpc, z * kpc) * kpc
    off = radii > 0
    sigma2 = np.empty_like(radii)
    sigma2[off] = jeans_dispersions2(
        disk, plan, params, radii[off], vertical_force)
    sigma2[~off] = sigma2[off][0]
    solved = np.isfinite(sigma2) & (sigma2 >= 0)
    check_solved(
        solved, lit, radii, "the equilibrium 'galaxy'",
        "the vertical force pulls away from the midplane, or is not "
        "finite")
    return np.sqrt(np.where(solved, sigma2, 0))


def sheet_dispersion(
        radii: np.ndarray,
        lit: Callable[[], np.ndarray],
        heights: np.ndarray,
        surface: np.ndarray
) -> np.ndarray:
    """
    Return the dispersion (km/s) of the equilibrium 'sheet' at the radii
    (arcsec), where the disk has light or not (see check_solved), of the
    given rms heights (kpc) and surface densities (Msun/kpc^2):

        sigma = sqrt(2 sqrt(3) G Sigma h)

    0 where it has no solution and no light.

    Raises
    ------
    ModelEvaluationError
        If Sigma is negative at a radius with light.
    """
    sigma2 = 2 * np.sqrt(3) * G * surface * heights
    solved = sigma2 >= 0
    check_solved(
        solved, lit, radii, "the equilibrium 'sheet'",
        "the surface density of the mass is negative")
    return np.sqrt(np.where(solved, sigma2, 0))


def rotation_scale_heights(
        sigma: np.ndarray, rotation: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """
    Return the scale heights (arcsec) of the equilibrium 'rotation' of
    the given vertical dispersions and rotation (km/s) at the radii
    (arcsec):

        h = sigma / Omega

    (see rotation_frequency); infinite where the disk does not rotate.
    """
    omega = rotation_frequency(rotation, radii)
    return np.divide(
        sigma, omega, out=np.full_like(sigma, np.inf), where=omega > 0)


def sheet_scale_heights(
        sigma: np.ndarray, surface: np.ndarray, kpc_per_arcsec: float
) -> np.ndarray:
    """
    Return the scale heights (arcsec) of the equilibrium 'sheet' of the
    given vertical dispersions (km/s) and surface densities of the fluid
    (Msun/kpc^2), in a galaxy of the given length of an arcsec (kpc):

        z0 = sigma^2 / (pi G Sigma)

    infinite where Sigma is not positive.
    """
    return np.divide(
        sigma ** 2, np.pi * G * surface, out=np.full_like(sigma, np.inf),
        where=surface > 0) / kpc_per_arcsec


def fluid_surface_density(
        mass: GalaxyMass, fluid: tuple[str, ...], radii: np.ndarray
) -> np.ndarray:
    """
    Return the surface density (Msun/kpc^2) at the radii (arcsec) of the
    fluid of a disk, the mass disks of the given names, their sum.
    """
    R = radii * mass.context.kpc_per_arcsec
    return sum(
        mass.model.component(name).surface_density(
            R, mass.model.component_params(name, mass.params),
            mass.context)
        for name in fluid)


class GalaxyLayer:
    """
    The vertical equilibrium 'galaxy' of the thickness of a disk at its
    subnodes in one evaluation (see BalancedLayer): of its vertical
    dispersion at its midplane sigma_z and the height potential of the
    mass at its subnodes and the heights of its table, its unknown

        u = (Phi(R, z) - Phi(R, 0)) / sigma_z^2

    and the table exp(-u), normalised over [-zmax, zmax] as the kernels
    take it (linear between its heights). At the centre, where a point
    mass makes the force infinite, that of the next subnode; where the
    disk has no light and the potential no table, uniform (u = 0).

    Parameters
    ----------
    heights : np.ndarray
        The heights of its table (arcsec).
    names : tuple of str
        The names of the parameters of its table: its pdf, its tail
        and the first moment of its tail at each height (see
        NodalDisk.height_params).
    radii : np.ndarray
        The subnodes of the disk (arcsec).
    sigma : np.ndarray
        Its vertical dispersion at the subnodes (km/s).
    lit : callable
        The mask of the subnodes where the disk has light (asked only
        where the potential gives no table).
    kpc_per_arcsec : float
        The length of an arcsec in its galaxy.
    """

    def __init__(
            self,
            heights: np.ndarray,
            names: tuple[str, ...],
            radii: np.ndarray,
            sigma: np.ndarray,
            lit: Callable[[], np.ndarray],
            kpc_per_arcsec: float
    ):
        self._heights = heights
        self._names = names
        self._radii = radii
        self._sigma = sigma
        self._lit = lit
        self._kpc_per_arcsec = kpc_per_arcsec

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return its subnodes and the heights of its table (kpc)."""
        return (self._radii * self._kpc_per_arcsec,
                self._heights * self._kpc_per_arcsec)

    def unknown(self, potential: np.ndarray) -> np.ndarray:
        """
        Return its unknown u of the height potential ((km/s)^2) at its
        grid (see the class).

        Raises
        ------
        ModelEvaluationError
            If the dispersion is not positive, or the potential gives no
            table, at a radius where the disk has light.
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            unknown = potential / self._sigma[:, None] ** 2
        if self._radii[0] == 0:
            unknown[0] = unknown[1]
        solved = np.isfinite(unknown).all(axis=1) & (self._sigma > 0)
        check_solved(
            solved, self._lit, self._radii,
            "the vertical equilibrium 'galaxy' of the thickness",
            "its vertical dispersion is not positive, or the force of the "
            "mass gives no profile")
        # No light there: any table the kernels can draw, a uniform
        # one
        unknown[~solved] = 0.0
        return unknown

    def change(
            self, unknown: np.ndarray, new: np.ndarray
    ) -> tuple[float, float]:
        """
        Return the largest change of its table from an unknown to a new
        one at a subnode, relative to its peak there, and that subnode
        (arcsec).
        """
        old, pdf = self._pdfs(unknown), self._pdfs(new)
        changes = np.max(np.abs(pdf - old), axis=1) / np.max(pdf, axis=1)
        worst = np.argmax(changes)
        return float(changes[worst]), float(self._radii[worst])

    def values(self, unknown: np.ndarray) -> ParamValues:
        """
        Return its table of an unknown: its pdf at its heights, and
        above each its tail and the first moment of that (exact for the
        pdf linear between them, as the kernels draw it; summed from
        zmax down, so that each is precise where it is small, as the
        kernels need), by the names of their parameters. On each step
        from z0 to z1,

            int p(z) dz = (z1 - z0) (p0 + p1) / 2
            int z p(z) dz = (z1 - z0) / 6
                            (p0 (2 z0 + z1) + p1 (z0 + 2 z1))
        """
        pdf = self._pdfs(unknown)
        z0, z1 = self._heights[:-1], self._heights[1:]
        p0, p1 = pdf[:, :-1], pdf[:, 1:]

        def tails(steps: np.ndarray) -> np.ndarray:
            # (of the steps above each height, from the last)
            above = np.cumsum(steps[:, ::-1], axis=1)[:, ::-1]
            return np.concatenate(
                [above, np.zeros((len(pdf), 1))], axis=1)
        tail = tails((z1 - z0) * (p0 + p1) / 2)
        moment = tails(
            (z1 - z0) / 6 * (p0 * (2 * z0 + z1) + p1 * (z0 + 2 * z1)))
        return dict(zip(self._names, [*pdf.T, *tail.T, *moment.T]))

    def _pdfs(self, unknown: np.ndarray) -> np.ndarray:
        """Return the pdf of its table at its heights, of an unknown."""
        pdf = np.exp(-unknown)
        return pdf / (2 * scipy.integrate.trapezoid(
            pdf, self._heights, axis=1))[:, None]


def table_rms_heights(heights: np.ndarray, pdf: np.ndarray) -> np.ndarray:
    """
    Return the rms height (arcsec) about the midplane of each row of a
    table of height pdfs at the given heights (arcsec, from the midplane
    up; the pdf is symmetric about it), linear between them as the
    kernels draw them, exactly: twice the sum of, on each step from z0
    to z1,

        int z^2 p(z) dz = (z1 - z0) / 12
                          (p0 (3 z0^2 + 2 z0 z1 + z1^2)
                           + p1 (z0^2 + 2 z0 z1 + 3 z1^2))
    """
    z0, z1 = heights[:-1], heights[1:]
    p0, p1 = pdf[:, :-1], pdf[:, 1:]
    moments = (z1 - z0) / 12 * (
        p0 * (3 * z0 ** 2 + 2 * z0 * z1 + z1 ** 2)
        + p1 * (z0 ** 2 + 2 * z0 * z1 + 3 * z1 ** 2))
    return np.sqrt(2 * moments.sum(axis=1))


def equilibrium_table(
        radii: np.ndarray,
        heights: np.ndarray,
        taken: dict[str, u.Quantity],
        sigma: np.ndarray
) -> Table:
    """
    Return the table of the vertical equilibrium of a disk at its
    subnodes (radii, arcsec): its rms heights (arcsec), the columns of
    what it takes, by name, and its dispersion (km/s).
    """
    table = Table()
    table['radius'] = radii * u.arcsec
    table['height'] = heights * u.arcsec
    for name, column in taken.items():
        table[name] = column
    table['sigma'] = sigma * u.km / u.s
    return table


def check_solved(
        solved: np.ndarray,
        lit: Callable[[], np.ndarray],
        radii: Sequence[float] | np.ndarray,
        what: str,
        why: str
) -> None:
    """
    Check that what (e.g. "the equilibrium 'sheet'") has a solution at
    each of the radii (arcsec, along the first axis of solved) where the
    disk has light (the mask that lit returns, one value per radius,
    asked only if it has none somewhere): elsewhere, no model sees it.

    Raises
    ------
    ModelEvaluationError
        If it has none at a radius with light, with the first and why.
    """
    # An error, not NaN tables: a model of NaN would read as one
    # without values there, not as one that cannot be evaluated
    unsolved = ~solved.reshape(len(solved), -1).all(axis=1)
    if unsolved.any():
        unsolved &= lit()
    if unsolved.any():
        radius = float(np.asarray(radii)[unsolved][0])
        raise ModelEvaluationError(
            f"{what} has no solution at R = {radius:g} arcsec: {why}")
