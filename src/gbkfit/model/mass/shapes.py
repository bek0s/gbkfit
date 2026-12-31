"""
The shapes of spheroids (see spheroids.MassSpheroid and spheroids.Halo):
how the density rho_sph(r) of their profile (see profiles and halos) is
laid out in space, on spheres or on flattened spheroids.
"""

import abc
from typing import Any

import numpy as np
import numpy.typing as npt

from gbkfit.config import TypedParser, TypedSerializable
from gbkfit.constants import G
from gbkfit.driver import DriverHost
from gbkfit.params import ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from . import _quadrature
from .base import forces_in_plane
from .profiles import SphericalDensity
from .spherical import spherical_forces, spherical_vcirc2


__all__ = [
    'ShapeFlattened',
    'ShapeSphere',
    'SpheroidShape',
    'spheroid_shape_parser'
]


def _flattened_edges() -> np.ndarray:
    """
    Return the edges of the panels of the integrals of ShapeFlattened
    over phi in [0, pi / 2]: of geometric widths towards both ends
    (where the profile can have a cusp, and where a flat spheroid
    changes on the scale q).
    """
    half = np.pi / 4
    widths = np.concatenate(([0], np.geomspace(1e-4, half, 10)))
    return np.concatenate((widths, np.pi / 2 - widths[::-1][1:]))


_FLATTENED_EDGES = _flattened_edges()
_FLATTENED_PHI, _FLATTENED_WEIGHTS = _quadrature.panel_nodes(
    _FLATTENED_EDGES)


def _flattened_quadrature(
        R: np.ndarray, z: np.ndarray, q: float, knots: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the nodes phi of the integrals of ShapeFlattened at the
    points (R, z) (flat arrays) and their weights: arrays of shape
    (len(R), nodes), or (1, nodes) of the same nodes for all points.
    Gauss-Legendre on the panels of _FLATTENED_EDGES, split where m =
    sin(phi) (R^2 + z^2 / (1 - e^2 sin^2(phi)))^(1/2) crosses a knot k
    of the profile, at the root s = sin^2(phi) of

        -e^2 R^2 s^2 + (R^2 + z^2 + e^2 k^2) s - k^2 = 0

    (m grows with phi; the root to which k^2 / (R^2 + z^2) tends as e^2
    goes to 0, in a form stable for either sign of e^2; none if the
    denominator is 0, on the axis of a prolate spheroid). A knot that m
    does not cross before pi / 2 splits off a panel of no width there,
    whose nodes have no weight (see _weighted_density).
    """
    knots = knots[knots > 0]
    if not knots.size:
        return _FLATTENED_PHI[None], _FLATTENED_WEIGHTS[None]
    e2 = 1 - q ** 2
    R2, z2, k2 = R[:, None] ** 2, z[:, None] ** 2, knots ** 2
    b = R2 + z2 + e2 * k2
    denominator = b + np.sqrt(b ** 2 - 4 * e2 * R2 * k2)
    s = np.divide(2 * k2, denominator,
                  out=np.ones_like(denominator), where=denominator > 0)
    edges = np.sort(np.concatenate([
        np.broadcast_to(_FLATTENED_EDGES, (len(R), len(_FLATTENED_EDGES))),
        np.arcsin(np.sqrt(np.minimum(s, 1)))], axis=1), axis=1)
    return _quadrature.panel_nodes(edges)


def _weighted_density(
        sphere: SphericalDensity, m: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """
    Return the density of a sphere at the radii m of the nodes of a
    flattened quadrature times their weights
    (see _flattened_quadrature): 0 at the nodes of no weight, which can
    lie on a knot, where the density can be infinite.
    """
    if np.all(weights > 0):
        return sphere.density(m) * weights
    weights = np.broadcast_to(weights, m.shape)
    used = weights > 0
    out = np.zeros(m.shape)
    out[used] = sphere.density(m[used]) * weights[used]
    return out


def _flattened_integrals(
        R: np.ndarray, z: np.ndarray, q: float, sphere: SphericalDensity
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the integrals of F_R and of F_z of ShapeFlattened at the
    points (R, z) (flat arrays, without the centre): by the native host
    module if the density of the sphere is a table (in float64 on the
    host, whatever the driver of the model), else in Python.
    """
    if (table := sphere.density_table()) is not None:
        out_R, out_z = np.empty(len(R)), np.empty(len(R))
        DriverHost().native_module().flattened_integrals(
            table.start, table.step, table.slope, table.coefs, float(q),
            _FLATTENED_PHI, _FLATTENED_WEIGHTS, R, z, out_R, out_z)
        return out_R, out_z
    # With x = sin(phi), 1 - e^2 x^2 = cos^2(phi) + q^2 sin^2(phi)
    phi, weights = _flattened_quadrature(R, z, q, sphere.knots())
    sin, cos = np.sin(phi), np.cos(phi)
    squashed = cos ** 2 + q ** 2 * sin ** 2
    m = sin * np.sqrt(R[:, None] ** 2 + z[:, None] ** 2 / squashed)
    density = _weighted_density(sphere, m, weights)
    return (np.vecdot(density, sin ** 2 * cos * squashed ** -0.5),
            np.vecdot(density, sin ** 2 * cos * squashed ** -1.5))


def _cosine_nodes() -> tuple[np.ndarray, np.ndarray]:
    """
    Return the nodes mu of the integral of _flattened_enclosed_mass over
    [0, 1] and their weights: Gauss-Legendre points on panels of
    geometric widths towards both ends (where the shells of a flat or a
    long spheroid change on the scale q^2 or 1 / q).
    """
    x, w = np.polynomial.legendre.leggauss(10)
    widths = np.concatenate(([0], np.geomspace(1e-10, 0.5, 20)))
    edges = np.concatenate((widths, 1 - widths[::-1][1:]))
    lo, hi = edges[:-1, None], edges[1:, None]
    return (((hi - lo) * x + hi + lo) / 2).ravel(), ((hi - lo) * w / 2).ravel()


_COSINE_MU, _COSINE_WEIGHTS = _cosine_nodes()


def _flattened_enclosed_mass(
        r: np.ndarray,
        sphere: SphericalDensity,
        params: ParamValues
) -> np.ndarray:
    """
    Return the mass of a flattened spheroid (see ShapeFlattened) within
    the spheres of the radii r. The mass of each shell of m is uniform
    in the cosine mu of the angle of its points (R = m sqrt(1 - mu^2), z
    = q m mu), which lie at the radius m sqrt(1 + (q^2 - 1) mu^2); so
    the mass within r is the mean over mu of the mass of the profile
    within the shell that reaches r at mu: the integral over [0, 1] of
    M(r / sqrt(1 + (q^2 - 1) mu^2)), smooth in mu (to about 1e-10 here).
    """
    q = params['q']
    shells = r[..., None] / np.sqrt(1 + (q ** 2 - 1) * _COSINE_MU ** 2)
    return sphere.enclosed_mass(shells) @ _COSINE_WEIGHTS


class SpheroidShape(TypedSerializable, abc.ABC):
    """
    The shape of a spheroid: how it lays out the density of its profile,
    and its gravity from it.
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name; none here."""
        return {}

    @abc.abstractmethod
    def spherical(self) -> bool:
        """Check whether it is a sphere."""

    @abc.abstractmethod
    def vcirc2(
            self,
            R: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the square of the circular velocity in the plane of the
        spheroid of this shape and the profile
        (see MassComponent.vcirc2; params has the values of the
        parameters of both).
        """

    @abc.abstractmethod
    def density(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the density of the spheroid at the points (R, z)
        (see MassComponent.density).
        """

    @abc.abstractmethod
    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the mass of the spheroid within the spheres of the radii
        r (see MassComponent.enclosed_mass).
        """

    def forces(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the forces of the spheroid at the points (R, z)
        (see MassComponent.forces): in its plane only, here.
        """
        return forces_in_plane(
            R, z, lambda radii: self.vcirc2(radii, sphere, params),
            f"a spheroid of the shape '{self.type()}'")

    def potential(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        """
        Return the potential of the spheroid at the points (R, z)
        (see MassComponent.potential).

        Raises
        ------
        NotImplementedError
            If the shape does not give it (here).
        """
        raise NotImplementedError(
            f"a spheroid of the shape '{self.type()}' does not give its "
            f"potential")


class ShapeSphere(SpheroidShape):
    """
    A sphere: the density of the profile at the spherical radius r. Its
    circular velocity G M(<r) / r and its forces are exact, and its
    potential is as the profile gives it.
    """

    @staticmethod
    def type() -> str:
        return 'sphere'

    @staticmethod
    def type_title() -> str:
        return 'Sphere'

    def spherical(self) -> bool:
        return True

    def vcirc2(
            self,
            R: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        return spherical_vcirc2(R, sphere.enclosed_mass)

    def density(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        return sphere.density(np.hypot(R, z))

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        return sphere.enclosed_mass(r)

    def forces(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> tuple[np.ndarray, np.ndarray]:
        return spherical_forces(R, z, sphere.enclosed_mass)

    def potential(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        return sphere.potential(np.hypot(R, z))


class ShapeFlattened(SpheroidShape):
    """
    A flattened (oblate, q < 1) or elongated (prolate, q > 1) spheroid
    of the axis ratio q, its height over its width (a parameter). It is
    the sphere of the profile squashed along z with the mass of each
    shell kept: the density rho_sph(m) / q at m^2 = R^2 + z^2 / q^2. The
    parameters of the profile keep their meaning: e.g. the mass, the
    mass M_D within m < r_D of a halo (the parameters of the sphere
    before it is squashed), and seen face-on, the projected profile of
    the sphere (e.g. a Sersic profile of the effective radius re).

    Its circular velocity in its plane (Binney & Tremaine 2008, Eq.
    2.132), of e^2 = 1 - q^2, is

        v^2(R) = 4 pi G int_0^R rho_sph(m) m^2 dm
                 / (R^2 - e^2 m^2)^(1/2),

    and its forces anywhere (their Eq. 2.140, with x = (1 + u)^(-1/2)),
    of m^2 = x^2 (R^2 + z^2 / (1 - e^2 x^2)),

        F_R = -4 pi G R int_0^1 rho_sph(m) x^2 dx / (1 - e^2 x^2)^(1/2),
        F_z = -4 pi G z int_0^1 rho_sph(m) x^2 dx / (1 - e^2 x^2)^(3/2),

    both by quadrature in phi (x = sin(phi)): 160 nodes, and 8 more a
    knot of the profile, where its density bends and the panels split;
    to about 1e-8 for Sersic and halo profiles, cusps too, 1e-6 for
    Gaussians and 1e-4 for nodewise profiles, down to q = 0.05. Its
    potential is not given.
    """

    @staticmethod
    def type() -> str:
        return 'flattened'

    @staticmethod
    def type_title() -> str:
        return 'Flattened'

    def spherical(self) -> bool:
        return False

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(q=ParamScalarDesc(
            title='Axis ratio', desc="the axis ratio (height over width)",
            min=0,
            min_exclusive=True, unit='', default=0.8))

    def vcirc2(
            self,
            R: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        # That of its radial force in the plane, -R F_R
        R = np.asarray(R, dtype=float)
        return -R * self.forces(R, 0.0, sphere, params)[0]

    def density(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        q = params['q']
        return sphere.density(np.hypot(R, np.asarray(z, dtype=float) / q)) / q

    def enclosed_mass(
            self,
            r: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        if params['q'] == 1:
            return sphere.enclosed_mass(r)
        return _flattened_enclosed_mass(r, sphere, params)

    def forces(
            self,
            R: npt.ArrayLike,
            z: npt.ArrayLike,
            sphere: SphericalDensity,
            params: ParamValues
    ) -> tuple[np.ndarray, np.ndarray]:
        R, z = np.broadcast_arrays(
            np.asarray(R, dtype=float), np.asarray(z, dtype=float))
        force_R, force_z = np.zeros(R.shape), np.zeros(R.shape)
        # No force at the centre
        off = (R > 0) | (z != 0)
        R_off, z_off = R[off], z[off]
        integral_R, integral_z = _flattened_integrals(
            R_off, z_off, params['q'], sphere)
        force_R[off] = -4 * np.pi * G * R_off * integral_R
        force_z[off] = -4 * np.pi * G * z_off * integral_z
        return force_R, force_z


spheroid_shape_parser = TypedParser(SpheroidShape, [
    ShapeSphere,
    ShapeFlattened], family='spheroid_shape', family_title='Spheroid shape')
