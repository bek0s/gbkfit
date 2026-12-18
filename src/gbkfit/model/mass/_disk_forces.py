"""
The forces of axisymmetric mass disks anywhere, the radial force
F_R(R, z) = -dPhi/dR and the vertical force F_z(R, z) = -dPhi/dz (for
the vertical equilibrium 'galaxy' of the disks of a galaxy,
see traits.DispersionEquilibrium), from the pull of their rings off
their plane, as their circular velocity in it (see _disk_gravity).

A disk is a stack of thin sheets, at the heights h of its density
rho(a, h): F(R, z) = int F_s[rho(., h)](R, z - h) dh, with the field of
a sheet of the surface density sigma(a)

    F_s,R(R, zeta) = -G / R int sigma(a) 2 a / D [K(m)
                     - E(m) (a^2 - R^2 + zeta^2)
                     / ((a - R)^2 + zeta^2)] da,
    F_s,z(R, zeta) = -G zeta int sigma(a) 4 a E(m)
                     / (((a - R)^2 + zeta^2) D) da,

D^2 = (a + R)^2 + zeta^2 and m = 4 a R / D^2 (F_s,R is the kernel of the
thick disks of _disk_gravity; F_s,z follows from int_0^2pi dphi / (A - B
cos phi)^1.5 = 4 E(m) / ((A - B) sqrt(A + B))). F_s,R is even in zeta
and continuous across the sheet: C = F_s,R. F_s,z is odd, and jumps
across the sheet from 2 pi G sigma(R) to -2 pi G sigma(R), the pull of
an infinite sheet (with the mean of the two sides where sigma jumps,
e.g. at the edge of the disk): F_s,z = -2 pi G sigma(R) sign(zeta) +
C(R, zeta), with C continuous. C is tabulated at each radius on heights
of geometric widths (_ZETAS), from the surface density at the density
points of the panels of its radii by weights that depend on the geometry
only (see _rings), and interpolated cubically in ln |zeta|; the jumps of
the sheets of a thick disk add up to the pull of its slab, -4 pi G
int_0^z rho(R, h) dh, by quadrature on [0, z], and C to the quadrature
over the heights of its density (see _rings.HeightGrid). The integrals
over a are those of _rings, where the kernels peak within |zeta| of R:
to about 5e-5 of the force (the interpolation of C). The radial force of
a sheet has a kink at it, -2 pi G sigma'(R) |zeta|, between the heights
of the quadrature of a thick disk: its radial force is to about 1e-3
(3e-3 near the centre of a disk a third as thick as its scale length,
2026-10-20; 0.15% of its rotation). In the plane of a disk (z = 0), its
radial force is that of its circular velocity
(see disks.MassDisk.forces).

Far from a disk, beyond its tables (more than 5 outer radii from its
plane), its force is that of the multipole series of its mass
(see _FarField), of the even orders to 16: the series converges outside
the sphere that holds the mass, and its terms fall there at least as
5^-l, so that its error is below about 1e-11 of the force.

Alternative (not taken): the potential as a multipole series of the
density, with the analytic part of Kuijken & Dubinski (1995), Phi_s = 4
pi G Sigma(r) H(z) (r the spherical radius, H'' the pdf of the height),
which holds the jump at the plane, split off: one series for every mass,
about 0.3 s a step, and the jeans dispersion within about 1e-4 at the
order 64 (the error falls as order^-2.4, from the kink of the rest at
the plane), of flaring disks too with H following their thickness. But
beyond the sphere of the radius of a sharp edge of a disk (e.g. of one
that follows a component, whose density jumps to 0 beyond its last
ring), Phi_s is 0 where the disk is not, so that the series alone must
follow the edge: the dispersion there is off by up to 70%, whatever the
order (2026-10-20, a thin exponential disk cut at 15 kpc).
"""

import dataclasses
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.sparse
import scipy.special

from gbkfit.constants import G
from . import _quadrature
from ._cache import cached
from ._rings import (
    Geometry, HeightGrid, Panels, check_pdfs, from_key, height_grid,
    height_grid_of, thick_kernel, to_key)
from .base import Axis


# The heights zeta of the tables of C (see the module docstring),
# relative to the outer radius of the disk: 32 per decade from 1e-9 to
# 16 (beyond the heights of a thick disk, see HeightGrid, and of the
# points asked for); below, C falls linearly to 0 (odd, the vertical
# force) or stays (even, the radial force)
_ZETAS = np.geomspace(1e-9, 16, 327)
_LN_ZETAS = np.log(_ZETAS)

# The highest point (relative to the outer radius of the disk) whose
# force the tables reach, with the heights of a thick disk; beyond, the
# far field (see _FarField)
_MAX_HEIGHT = 5.0

# The far field of a disk (see _FarField): its multipoles of the even
# orders to _FAR_ORDER, the powers 2j (and 2p) of its moments
# int rho R^2j z^2p dV, and the coefficients of the solid harmonics,
# r^l P_l(cos theta) = sum_j c[l / 2, j] R^2j z^(l - 2j), of R the
# radius and z the height
_FAR_ORDER = 16
_FAR_ORDERS = np.arange(0, _FAR_ORDER + 1, 2)
FAR_POWERS = 2 * np.arange(len(_FAR_ORDERS))
_SOLID = np.array([[
    (-1) ** j * scipy.special.factorial(order)
    / (4 ** j * scipy.special.factorial(j) ** 2
       * scipy.special.factorial(order - 2 * j)) if 2 * j <= order else 0.0
    for j in range(len(_FAR_ORDERS))] for order in _FAR_ORDERS])


@dataclasses.dataclass(frozen=True)
class SheetWeights:
    """
    The weights of the sheets of a disk of outer radius 1 at given
    radii, for one force: C_j(zeta_n) = G weights[j, n] @ sigma at the
    density points (see the module docstring), and the mean polynomials
    at each radius (means[j] @ sigma, see _mean_basis; for the jump of
    the vertical force, and the density of the slab of a thick disk).
    """
    weights: np.ndarray
    means: np.ndarray


@cached
def sheet_weights(
        knots_key: bytes, radii_key: bytes, degree: int, axis: Axis
) -> SheetWeights:
    """
    Return the weights of the sheets of a disk for a force, of the keys
    of its knots and radii (see _rings.Geometry) and the degree of its
    polynomials.
    """
    radii = from_key(radii_key)
    panels = Panels.from_knots(from_key(knots_key), degree)
    kernel = _KERNELS[axis]
    weights = np.array([
        -panels.integral(R, lambda a, d: kernel(
            a[..., None], d[..., None], R, _ZETAS))
        for R in radii])
    means = np.array([_mean_basis(panels, R) for R in radii])
    if axis == 'z':
        # C: the jump of the sheet taken out, above it
        weights += 2 * np.pi * means[..., None]
    return SheetWeights(
        np.ascontiguousarray(weights.transpose(0, 2, 1)), means)


def _vertical_kernel(
        a: np.ndarray, d: np.ndarray, R: float, zeta: np.ndarray
) -> np.ndarray:
    """
    Return zeta 4 a E(m) / ((d^2 + zeta^2) sqrt((a + R)^2 + zeta^2)),
    the vertical pull of the ring at a of a sheet on the point at the
    height zeta above it (per G and surface density), d = a - R apart
    (to keep its precision near R).
    """
    near2 = d ** 2 + zeta ** 2
    far2 = (a + R) ** 2 + zeta ** 2
    return zeta * 4 * a * scipy.special.ellipe(1 - near2 / far2) \
        / (near2 * np.sqrt(far2))


def _radial_kernel(
        a: np.ndarray, d: np.ndarray, R: float, zeta: np.ndarray
) -> np.ndarray:
    """
    Return 2 a / (R D) [K(m) - E(m) (a^2 - R^2 + zeta^2) / (d^2 +
    zeta^2)], the radial pull of the ring at a of a sheet on the point
    at the height zeta above it (per G and surface density;
    see _vertical_kernel), 0 on the axis.
    """
    if R == 0:
        return np.zeros(np.broadcast_shapes(np.shape(a), np.shape(zeta)))
    return thick_kernel(R, a, d, zeta) / (2 * R)


_KERNELS = dict(R=_radial_kernel, z=_vertical_kernel)


def _mean_basis(panels: Panels, R: float) -> np.ndarray:
    """
    Return the polynomials of the panels at R, as a row over the density
    points: those of its panel, or at a knot, the mean of those of the
    panels on its two sides (none beyond the edges of the disk); at the
    centre, those of the first panel (the axis is no edge).
    """
    out = np.zeros(panels.size)
    inside = np.flatnonzero((panels.lo < R) & (R < panels.hi))
    sides = inside if inside.size \
        else np.flatnonzero((panels.lo == R) | (panels.hi == R))
    share = 1.0 if inside.size or R == 0 else 0.5
    for panel in sides:
        out[panels.indices[panel]] += \
            share * panels.basis(panel, np.array([R]))[0]
    return out


def catmull_rom(u: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the rows and the coefficients of the cubic (Catmull-Rom)
    interpolation at the positions u (any shape; in steps of a uniform
    grid of n rows, from its first) of values on the grid: arrays of the
    shape of u and 4, of the rows i - 1 to i + 2 about i = floor(u)
    (held within 1 and n - 3, where they exist).
    """
    i = np.clip(np.floor(u).astype(int), 1, n - 3)
    t = (u - i)[..., None]
    coefficients = np.concatenate((
        t * (-1 + t * (2 - t)), 2 + t * t * (-5 + 3 * t),
        t * (1 + t * (4 - 3 * t)), t * t * (t - 1)), axis=-1) / 2
    return i[..., None] + np.arange(-1, 3), coefficients


def _zeta_rows(
        zeta: np.ndarray, odd: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the rows of _ZETAS and their coefficients that interpolate C
    at the heights zeta (relative to the outer radius of the disk; any
    sign, C odd or even in it): cubic in ln |zeta| (see catmull_rom);
    below _ZETAS[0], linear to 0 if odd, else its value there. Arrays of
    the shape of zeta and 4, the sign of zeta in the coefficients if
    odd.
    """
    size = np.abs(zeta)
    step = _LN_ZETAS[1] - _LN_ZETAS[0]
    rows, coefficients = catmull_rom(
        (np.log(np.maximum(size, _ZETAS[0])) - _LN_ZETAS[0]) / step,
        len(_ZETAS))
    low = (size < _ZETAS[0])[..., None]
    rows = np.where(low, 0, rows)
    lowest = size / _ZETAS[0] if odd else np.ones_like(size)
    coefficients = np.where(
        low, np.array([1.0, 0, 0, 0]) * lowest[..., None], coefficients)
    if not odd:
        return rows, coefficients
    return rows, coefficients * np.sign(zeta)[..., None]


def _interpolate(
        tables: np.ndarray,
        columns: np.ndarray,
        zeta: np.ndarray,
        odd: bool
) -> np.ndarray:
    """
    Return C at points from its tables at _ZETAS (an array of shape
    (len(_ZETAS), radii)): the heights zeta of the points
    (see _zeta_rows; a flat array), and the column of the radius of
    each.
    """
    rows, coefficients = _zeta_rows(zeta, odd)
    return np.sum(coefficients * tables[rows, columns[:, None]], axis=-1)


@dataclasses.dataclass(frozen=True)
class ThickPlan:
    """
    How the sheets and the slab of a thick disk are summed at the points
    of one radius (see _Stack.thick), from its geometry: the sum of C of
    its sheets at +h and -h, times the weights of the heights, as a
    sparse map of the table of C at the radius (sheets: of shape
    (points, len(_ZETAS) * heights)); and the quadrature of the slab
    between the sorted |z| of the points and the edges of the panels of
    its heights, which resolve the density (nodes and weights on each
    interval from the last, relative to the outer radius of the disk,
    and the index of the |z| of each point among the edges of the
    intervals).
    """
    sheets: scipy.sparse.csr_array
    nodes: np.ndarray
    weights: np.ndarray
    order: np.ndarray


@cached
def thick_plan(points_key: bytes, odd: bool, heights_key: bytes) -> ThickPlan:
    """
    Return the plan of the heights of the points of a key (relative to
    the outer radius of the disk, see _rings.to_key) for a force, odd
    (vertical) or even (radial), and the grid of the heights of a key.
    """
    z = from_key(points_key)
    heights = height_grid_of(heights_key)
    npoints, nheights = len(z), len(heights.nodes)
    sheets = []
    for side in (-1, 1):
        rows, coefficients = _zeta_rows(z[:, None] + side * heights.nodes, odd)
        sheets.append(scipy.sparse.csr_array(
            ((coefficients * heights.weights[:, None]).ravel(), (
                np.repeat(np.arange(npoints), nheights * 4),
                (rows * nheights + np.arange(nheights)[:, None]).ravel())),
            shape=(npoints, len(_ZETAS) * nheights)))
    # Without the edges, one interval [0, |z|] far wider than the disk
    # missed its density: e.g. 4778 for -2.97 (km/s)^2/kpc at one outer
    # radius above the centre of a disk of hz / R_out = 1 / 400
    edges, at = np.unique(
        np.concatenate((heights.edges, np.abs(z))), return_inverse=True)
    nodes, weights = _quadrature.panel_nodes(
        np.stack((edges[:-1], edges[1:]), axis=-1), 8)
    return ThickPlan(
        sheets[0] + sheets[1], nodes, weights, at[len(heights.edges):])


class _Stack:
    """
    The points (R, z) (kpc, flat arrays) at which a force of a disk is
    evaluated from its tables (within _MAX_HEIGHT of its plane), the
    index of the radius of each among those of the tables of its sheets
    (inverse), the outer radius of the disk, the unit of the heights of
    the tables (scale), the force (axis), and the heights of its sheets,
    of a thick disk (grid): the sums of the sheets of the disk there
    (see the module docstring).
    """

    def __init__(
            self,
            z: np.ndarray,
            inverse: np.ndarray,
            scale: float,
            axis: Axis,
            grid: HeightGrid
    ):
        self._z = z
        self._inverse = inverse
        self._scale = scale
        self._axis = axis
        self._grid = grid

    def thin(self, tables: np.ndarray, means: np.ndarray) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thin disk of the tables C
        (per G, an array of shape (len(_ZETAS), radii)) and the mean
        surface densities (Msun/kpc^2) at the radii of the tables.
        """
        z, columns = self._z, self._inverse
        if self._axis == 'R':
            return G * _interpolate(tables, columns, z / self._scale, False)
        return G * (
            _interpolate(tables, columns, z / self._scale, True)
            - 2 * np.pi * means[columns] * np.sign(z))

    def thick(
            self,
            tables: Callable[[int], np.ndarray],
            slab: Callable[[int, np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thick disk of the tables C
        of the sheets at the heights of its grid (per G, an array of
        shape (len(_ZETAS), heights) for the index of a radius of the
        tables) and its density (Msun/kpc^3) at the radius of an index
        and the heights (kpc) of an array (slab; the vertical force only
        takes it, for the pull of the slab).
        """
        scale = self._scale
        vertical = self._axis == 'z'
        out = np.zeros_like(self._z)
        for index in np.unique(self._inverse):
            points = self._inverse == index
            z = self._z[points]
            plan = thick_plan(to_key(z, scale), vertical, self._grid.key)
            # The sheets at +h and -h (without their jumps); for the
            # vertical force, the pull of the slab, int_0^|z| rho(R, h)
            # dh, summed between the sorted heights
            sheets = plan.sheets @ tables(index).ravel()
            if not vertical:
                out[points] = G * scale * sheets
                continue
            density = slab(index, scale * plan.nodes.ravel()).reshape(
                plan.nodes.shape)
            column = np.concatenate(
                ([0.0], np.cumsum(np.sum(density * plan.weights, axis=1))))
            out[points] = G * scale * (
                sheets - 4 * np.pi * column[plan.order] * np.sign(z))
        return out


def _legendre(mu: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the Legendre polynomials P_0 to P_n at mu, and their
    derivatives: two arrays of shape (n + 1,) + the shape of mu.
    """
    p = np.zeros((n + 1,) + mu.shape)
    dp = np.zeros_like(p)
    p[0], p[1], dp[1] = 1, mu, 1
    for k in range(1, n):
        p[k + 1] = ((2 * k + 1) * mu * p[k] - k * p[k - 1]) / (k + 1)
        dp[k + 1] = dp[k - 1] + (2 * k + 1) * p[k]
    return p, dp


def _multipoles(moments: np.ndarray) -> np.ndarray:
    """
    Return the multipoles M_l = int rho r^l P_l(cos theta) dV of a disk,
    of the orders _FAR_ORDERS, from its moments int rho R^2j z^2p dV (an
    array of j by p, of R the radius and z the height; see _SOLID).
    """
    return np.array([
        sum(_SOLID[i, j] * moments[j, i - j] for j in range(i + 1))
        for i in range(len(_FAR_ORDERS))])


@cached
def _radial_weights(knots_key: bytes, degree: int) -> np.ndarray:
    """
    Return the weights of the radial moments of a disk of outer radius
    1: 2 pi int sigma(a) a^(2j + 1) da = weights[j] @ sigma at its
    density points, for j to _FAR_ORDER / 2 (exact: Gauss-Legendre on
    its panels).
    """
    panels = Panels.from_knots(from_key(knots_key), degree)
    a, w, basis = panels.far_quadrature(np.ones(len(panels.lo), dtype=bool))
    powers = a[..., None] ** (FAR_POWERS + 1)
    weights = np.zeros((panels.size, len(_FAR_ORDERS)))
    np.add.at(
        weights, panels.indices,
        2 * np.pi * np.einsum('pn,pnj,nq->pqj', w, powers, basis))
    return weights.T


def _vertical_moments(grid: HeightGrid) -> np.ndarray:
    """
    Return the vertical moments of the heights of a thick disk of outer
    radius 1: int pdf(h) h^2p dh over both sides = moments[p] @ pdf at
    the heights of the grid.
    """
    return 2 * grid.weights * grid.nodes ** FAR_POWERS[:, None]


class _FarField:
    """
    A force of a disk at points far from it (beyond its tables, see the
    module docstring), from its multipole series, Phi = -G sum_l M_l
    P_l(cos theta) / r^(l + 1) (of the even orders: a disk is symmetric
    about its plane), at the spherical radius r and the polar angle
    theta of each point:

        F_R = -G sum_l M_l sin(theta) P'_(l + 1)(cos theta) / r^(l + 2),
        F_z = -G sum_l (l + 1) M_l P_(l + 1)(cos theta) / r^(l + 2).
    """

    def __init__(self, R: np.ndarray, z: np.ndarray, axis: Axis):
        r = np.hypot(R, z)
        p, dp = _legendre(z / r, _FAR_ORDER + 1)
        orders = _FAR_ORDERS[:, None]
        decay = r ** -(orders + 2.0)
        if axis == 'R':
            self._terms = -R / r * dp[_FAR_ORDERS + 1] * decay
        else:
            self._terms = -(orders + 1) * p[_FAR_ORDERS + 1] * decay

    def force(self, moments: np.ndarray) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of the disk of the moments
        (see _multipoles; Msun kpc^(2j + 2p)).
        """
        return G * _multipoles(moments) @ self._terms


def near_points(z: np.ndarray, scale: float) -> np.ndarray:
    """
    Return whether each point of the heights z (kpc) is near a disk of
    the outer radius scale (kpc): within the reach of its tables (the
    others take its far field, see SheetForce).
    """
    return np.abs(z) <= _MAX_HEIGHT * scale


class SheetForce:
    """
    A force of a disk at given points (R, z) (kpc, flat arrays): at the
    points near it (near), of its sheets (see the module docstring), of
    the tables of C at the radius of each (the index of that radius in
    its tables: inverse), and at the others, of its far field (see
    _FarField). Its heights are those of the density of a thick disk (of
    its grid, see _rings.HeightGrid; heights in kpc), and its outer
    radius (scale, kpc) the unit of the heights of its tables.
    """

    def __init__(
            self,
            R: np.ndarray,
            z: np.ndarray,
            near: np.ndarray,
            inverse: np.ndarray,
            scale: float,
            axis: Axis,
            grid: HeightGrid
    ):
        self._near = near
        self._scale = scale
        self._grid = grid
        self._stack = _Stack(z[near], inverse, scale, axis, grid)
        self._far = _FarField(R[~near], z[~near], axis)
        self._vertical = _vertical_moments(grid) \
            * scale ** (FAR_POWERS + 1.0)[:, None]
        self.heights = grid.nodes * scale

    def _joined(
            self, inside: np.ndarray, moments: np.ndarray) -> np.ndarray:
        """
        Return the forces at the points near it (inside) and far from
        it (of its moments, see _multipoles), in the order of the
        points.
        """
        out = np.empty(self._near.shape)
        out[self._near] = inside
        out[~self._near] = self._far.force(moments)
        return out


class DiskForce(SheetForce):
    """
    A force of a disk at given points, from the pull of its rings
    (see the module docstring; build it with disk_force): from its
    surface densities at the radii of its density points (radii), and
    for a thick disk, at the heights of its density (heights,
    see SheetForce).
    """

    def __init__(
            self,
            weights: SheetWeights,
            radial: np.ndarray,
            geometry: Geometry,
            R: np.ndarray,
            z: np.ndarray,
            near: np.ndarray,
            axis: Axis,
            grid: HeightGrid
    ):
        super().__init__(
            R, z, near, geometry.inverse, geometry.scale, axis, grid)
        self._weights = weights
        self._radial = radial * geometry.scale ** (FAR_POWERS + 2.0)[:, None]
        self.radii = geometry.points

    def thin(self, sigma: np.ndarray) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thin disk of the surface
        density (Msun/kpc^2) at the density points.
        """
        weights = self._weights
        moments = np.zeros((len(FAR_POWERS),) * 2)
        moments[:, 0] = self._radial @ sigma
        return self._joined(
            self._stack.thin(
                (weights.weights @ sigma).T, weights.means @ sigma),
            moments)

    def thick(
            self,
            sigmas: np.ndarray,
            pdfs: np.ndarray,
            pdfs_at: Callable[[np.ndarray, np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thick disk of the density
        sum_i sigmas[i] pdfs[i].

        Parameters
        ----------
        sigmas : np.ndarray
            The surface densities (Msun/kpc^2) of its terms at the
            density points: an array of shape (n, len(radii)).
        pdfs : np.ndarray
            The pdf of the height (1/kpc) of each term at the density
            points and the heights: an array that broadcasts to the
            shape (n, len(radii), len(heights)).
        pdfs_at : callable
            The pdfs of the height of the terms at the radii R and the
            heights z (kpc) of two arrays: an array that broadcasts to
            the shape (n, len(R), len(z)).

        Raises
        ------
        ModelEvaluationError
            If a pdf does not integrate to 1 over the heights where its
            surface density is not 0 (see _rings.check_pdfs).
        """
        weights = self._weights
        pdfs = np.broadcast_to(pdfs, sigmas.shape + (len(self._grid.nodes),))
        check_pdfs(sigmas, pdfs, self._scale, self._grid)
        rho = np.sum(sigmas[..., None] * pdfs, axis=0)

        def slab(index: int, heights: np.ndarray) -> np.ndarray:
            # The density of the sheets: of the polynomials at the
            # radius, on the density at the density points
            basis = weights.means[index]
            used = np.flatnonzero(basis)
            at = np.broadcast_to(
                pdfs_at(self.radii[used], heights),
                (len(sigmas), len(used), len(heights)))
            return np.einsum(
                'p,tp,tph->h', basis[used], sigmas[:, used], at)
        return self._joined(
            self._stack.thick(
                lambda index: weights.weights[index] @ rho, slab),
            self._radial @ rho @ self._vertical.T)


def disk_force(
        axis: Axis,
        knots: np.ndarray,
        R: np.ndarray,
        z: np.ndarray,
        degree: int = 1,
        cuts: npt.ArrayLike = (),
        keep: bool = True
) -> DiskForce:
    """
    Return the radial ('R') or the vertical ('z') force of a disk at the
    points (R, z) (kpc, of two arrays of one shape), from the pull of
    its rings: its density is a polynomial in radius of the degree on
    each panel between the knots (kpc, increasing, from the inner to the
    outer edge of the disk) and 0 outside them; the pdfs of the height
    of a thick one end at the cuts (kpc, above its plane;
    see _rings.HeightGrid), if any. Its weights are kept in the cache,
    unless keep is False (of knots that change with the values of
    parameters, whose entries would push out the others).
    """
    R = np.asarray(R, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    near = near_points(z, float(knots[-1]))
    geometry = Geometry.from_knots(knots, R[near], degree)
    sheets = sheet_weights if keep else sheet_weights.__wrapped__
    radial = _radial_weights if keep else _radial_weights.__wrapped__
    return DiskForce(
        sheets(geometry.knots_key, geometry.radii_key, degree, axis),
        radial(geometry.knots_key, degree), geometry, R, z, near, axis,
        height_grid(cuts, geometry.scale))
