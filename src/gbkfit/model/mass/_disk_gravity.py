"""
The gravity of axisymmetric disks of any radial profile, thin or thick:
their circular velocity in their plane as the sum of the pull of their
rings (Casertano 1983), with complete elliptic integrals K and E.

The surface density of a thin disk at the radius a, the pull of the ring
at a on the radius R is 2 G Sigma(a) [a K(m) / (a + R) - a E(m) / (a -
R)] da, with m = 4 a R / (a + R)^2, and its integral over a is v^2(R). A
thick disk is its rings at each height h, with D^2 = (a + R)^2 + h^2 and
m = 4 a R / D^2: 4 G rho(a, h) a / D [K(m) - E(m) (a^2 - R^2 + h^2) /
((a - R)^2 + h^2)] da dh, integrated over a and h >= 0 (the factor 2 has
the heights below the plane).

v^2 is a linear map of the density at the density points of the panels
of its radii (and at the heights of its grid, see _rings.HeightGrid):
weights that depend on the geometry only (see _rings). Near R, the
kernel of a thin disk has a logarithm and a pole, whose principal value
is exact (the two sides of R cancel; an edge of the disk, where the
profile jumps, pulls infinitely, as a thin disk truly does).
"""

import dataclasses

import numpy as np
import numpy.typing as npt

from gbkfit.constants import G
from ._cache import cached
from ._rings import (
    Geometry, HeightGrid, Panels, check_pdfs, from_key, height_grid,
    height_grid_of, thick_kernel, thin_kernel)


# The singular values of the weights of thick disks that are kept,
# relative to the largest (see _thick_weights)
_THICK_RANK_TOLERANCE = 1e-12


@dataclasses.dataclass(frozen=True)
class _ThinWeights:
    """
    The weights of a thin disk of outer radius 1: v^2 = G weights @
    sigma at the density points, and at each radius the side of the edge
    of the disk it is on (+1 the outer, -1 the inner, 0 neither) and the
    density point there, where a jump of the density pulls infinitely.
    """
    weights: np.ndarray
    edge_sides: np.ndarray
    edge_points: np.ndarray


@dataclasses.dataclass(frozen=True)
class _ThickWeights:
    """
    The weights of a thick disk of outer radius 1, factorised by
    singular value decomposition over the heights: v^2 = G left @ (right
    @ rho.T).T.ravel() for the density rho at the density points and the
    heights (left has shape (radii, points * rank)).
    """
    left: np.ndarray
    right: np.ndarray


@cached
def _thin_weights(
        knots_key: bytes, radii_key: bytes, degree: int) -> _ThinWeights:
    knots, radii = from_key(knots_key), from_key(radii_key)
    panels = Panels.from_knots(knots, degree)
    weights = np.zeros((len(radii), panels.size))
    edge_sides = np.zeros(len(radii))
    edge_points = np.zeros(len(radii), dtype=int)
    for j, R in enumerate(radii):
        # The kernel without its pole, and the pole -2 R / (a - R)
        weights[j] = panels.integral(
            R, lambda a, d: thin_kernel(R, a, d), pole=-2 * R)
        if R > 0 and R in (knots[0], knots[-1]):
            edge_sides[j] = 1 if R == knots[-1] else -1
            edge_points[j] = 0 if R == knots[0] else panels.size - 1
    return _ThinWeights(weights, edge_sides, edge_points)


@cached
def _thick_weights(
        knots_key: bytes, radii_key: bytes, degree: int, heights_key: bytes
) -> _ThickWeights:
    radii = from_key(radii_key)
    heights = height_grid_of(heights_key)
    panels = Panels.from_knots(from_key(knots_key), degree)
    weights = np.array([
        panels.integral(R, lambda a, d: thick_kernel(
            R, a[..., None], d[..., None], heights.nodes))
        for R in radii])
    weights *= heights.weights
    # Most of the weights repeat over the heights: keep the singular
    # values above a tolerance (which keeps the precision of the
    # weights)
    u, s, vt = np.linalg.svd(
        weights.reshape(-1, len(heights.nodes)), full_matrices=False)
    rank = int(np.sum(s > _THICK_RANK_TOLERANCE * s[0]))
    return _ThickWeights(
        (u[:, :rank] * s[:rank]).reshape(len(radii), -1), vt[:rank])


class ThinDiskGravity:
    """
    The circular velocity of a thin disk at given radii, from its
    surface density at the radii of its density points (radii, see the
    module docstring; build it with thin_disk_gravity).
    """

    def __init__(self, weights: _ThinWeights, geometry: Geometry):
        self._weights = weights
        self._scale = geometry.scale
        self._inverse = geometry.inverse
        self.radii = geometry.points

    def vcirc2(self, sigma: np.ndarray) -> np.ndarray:
        """
        Return the squared circular velocity ((km/s)^2) at the radii,
        from the surface density (Msun/kpc^2) at the density points:
        +-inf at an edge of the disk where the density jumps.
        """
        weights = self._weights
        v2 = G * self._scale * (weights.weights @ sigma)
        jump = sigma[weights.edge_points]
        infinite = (weights.edge_sides != 0) & (jump != 0)
        v2[infinite] = np.copysign(
            np.inf, weights.edge_sides[infinite] * jump[infinite])
        return v2[self._inverse]


class ThickDiskGravity:
    """
    The circular velocity of a thick disk at given radii, from its
    density at the radii of its density points (radii) and at the
    heights of its grid (heights, see HeightGrid), given as surface
    densities and height pdfs (see the module docstring; build it with
    thick_disk_gravity).
    """

    def __init__(
            self, weights: _ThickWeights, geometry: Geometry,
            grid: HeightGrid
    ):
        self._weights = weights
        self._scale = geometry.scale
        self._inverse = geometry.inverse
        self._grid = grid
        self.radii = geometry.points
        self.heights = grid.nodes * geometry.scale

    def vcirc2(self, sigmas: np.ndarray, pdfs: np.ndarray) -> np.ndarray:
        """
        Return the squared circular velocity ((km/s)^2) at the radii, of
        the density sum_i sigmas[i] pdfs[i].

        Parameters
        ----------
        sigmas : np.ndarray
            Surface densities (Msun/kpc^2) at the density points: an
            array of shape (n, len(radii)).
        pdfs : np.ndarray
            The pdf of the height (1/kpc) of each surface density, at
            the density points and the heights: an array that broadcasts
            to the shape (n, len(radii), len(heights)).

        Raises
        ------
        ModelEvaluationError
            If a pdf does not integrate to 1 over the heights where its
            surface density is not 0 (see check_pdfs).
        """
        weights = self._weights
        pdfs = np.broadcast_to(
            pdfs, sigmas.shape + (len(self._grid.nodes),))
        check_pdfs(sigmas, pdfs, self._scale, self._grid)
        rho = np.sum(sigmas[..., None] * pdfs, axis=0)
        v2 = G * self._scale ** 2 * (
            weights.left @ (weights.right @ rho.T).T.ravel())
        return v2[self._inverse]

    def height_transform(self, pdf: np.ndarray, k: np.ndarray) -> np.ndarray:
        """
        Return T(k) = int p(z) exp(-k |z|) dz of a pdf of the height p
        (1/kpc) given at the heights, at the wavenumbers k >= 0 (1/kpc):
        an array of the shape of k, to the precision of the heights
        (see vcirc2).
        """
        weights = 2 * self._scale * self._grid.weights * pdf
        k = np.asarray(k, dtype=float)
        return np.exp(-k[..., None] * self.heights) @ weights


def thin_disk_gravity(
        knots: np.ndarray, radii: np.ndarray, degree: int = 1
) -> ThinDiskGravity:
    """
    Return the gravity of a thin disk at the radii (kpc): its surface
    density is a polynomial of the degree on each panel between the
    knots (kpc, increasing, from the inner to the outer edge of the
    disk) and 0 outside them.
    """
    geometry = Geometry.from_knots(knots, radii, degree)
    return ThinDiskGravity(
        _thin_weights(geometry.knots_key, geometry.radii_key, degree),
        geometry)


def thick_disk_gravity(
        knots: np.ndarray, radii: np.ndarray, degree: int = 1,
        cuts: npt.ArrayLike = ()
) -> ThickDiskGravity:
    """
    Return the gravity of a thick disk at the radii (kpc): its density
    is a polynomial in radius of the degree on each panel between the
    knots (kpc, increasing, from the inner to the outer edge of the
    disk) and 0 outside them; its pdfs of the height end at the cuts
    (kpc, above its plane; see HeightGrid), if any.
    """
    geometry = Geometry.from_knots(knots, radii, degree)
    grid = height_grid(cuts, geometry.scale)
    return ThickDiskGravity(
        _thick_weights(
            geometry.knots_key, geometry.radii_key, degree, grid.key),
        geometry, grid)
