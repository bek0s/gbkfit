"""
The numerics of the exponential disk, Sigma = M / (2 pi rd^2) exp(-R /
rd), whose tables of the disk of M = rd = 1 scale to any disk.

Its circular velocity, v^2 = G M / rd F(R / rd), of the Hankel transform
of its surface density (Binney & Tremaine 2008, 2.165), with T the
transform of the pdf of its height of eta = hz / rd (1 for a thin disk):

    F(x) = x int_0^inf q J1(q x) (1 + q^2)^(-3/2) T(q eta) dq,

by the integral of J1 (see bessel_j1_integral), tabulated in x and eta
for each vertical law (see vcirc2_shape).

Its forces off its plane, of its sheets (see _disk_forces), from the
tables C of the disk of M = rd = 1 (see ExponentialForce): to about
1e-4 near it and 1e-3 far from it (where its pull is weak), within 866
rd of its axis; beyond, its far field.
"""

import functools
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.special

from . import _quadrature
from ._disk_forces import (
    FAR_POWERS, SheetForce, catmull_rom, near_points, sheet_weights)
from ._rings import Geometry, check_pdfs, height_grid
from .base import Axis


# The integrals of J1 (see bessel_j1_integral): integrated between the
# first zeros of J1(u), with Gauss-Legendre nodes in each interval, and
# in the first one in panels of geometric widths from u = 1e-9 (where
# the integrand of a small R has its structure)
_J1_NINTERVALS = 160
_J1_NNODES = 12
_J1_NPANELS = 40
# The partial sums averaged repeatedly, for the alternating tail
_J1_NAVERAGE = 12

# The log grid on which smooth radial functions are computed before they
# are interpolated (see on_log_grid): points per decade
_LOG_GRID_DENSITY = 32

# The table of the shape of thick exponential disks of each vertical law
# (see vcirc2_shape): ln F on grids of ln x (32 points per decade) and
# ln eta, interpolated by a bicubic spline (to about 1e-6, relative)
_SHAPE_X = np.geomspace(1e-4, 1e4, 257)
_SHAPE_ETA = np.geomspace(1e-3, 1, 49)

# The tables C of the sheets of an exponential disk of M = rd = 1
# (see ExponentialForce): at the radii x = R / rd of _FORCE_X, on the
# heights of _disk_forces relative to its outer radius _FORCE_EXTENT (it
# is cut there, below exp(-40) of its centre), of polynomials of degree
# 8 on panels of width rd / 2
_FORCE_EXTENT = 40.0
_FORCE_X = np.concatenate(([0], np.geomspace(1e-4, 1e3, 113)))
_LN_FORCE_X = np.log(_FORCE_X[1:])

# The radial moments of the exponential disk of M = rd = 1, int Sigma
# R^2j dA = (2j + 1)! (for its far field; without its cut, which changes
# the force there far below 1e-11)
_FORCE_MOMENTS = scipy.special.factorial(FAR_POWERS + 1)

# A transform of a pdf of the height, T(k), of the wavenumber (the units
# of the inverse of the scale height)
_Transform = Callable[[np.ndarray], np.ndarray]


def _j1_nodes() -> tuple[np.ndarray, np.ndarray]:
    """
    Return the nodes u of the panels between the first zeros of J1(u)
    (an array of shape (panels, nodes); the first _J1_NPANELS panels
    cover the first interval), and their weights times u J1(u).
    """
    zeros = scipy.special.jn_zeros(1, _J1_NINTERVALS)
    first = np.concatenate(
        ([0], np.geomspace(1e-9 * zeros[0], zeros[0], _J1_NPANELS)))
    edges = np.concatenate((first, zeros[1:]))
    u, w = _quadrature.panel_nodes(
        np.stack((edges[:-1], edges[1:]), axis=-1), _J1_NNODES)
    return u, w * u * scipy.special.j1(u)


_J1_U, _J1_WEIGHTS = _j1_nodes()


def bessel_j1_integral(R: np.ndarray, g: _Transform) -> np.ndarray:
    """
    Return the integral of k J1(k R) g(k) over k from 0 to infinity, for
    each R (0 at R = 0), for a smooth g of g(0) = 1 that falls at least
    like k^-1.5 (to about 1e-10, relative, for the thin exponential disk
    at R / rd from 1e-3 to 1e3).

    With u = k R, it is the integral of u J1(u) g(u / R) / R^2: summed
    between the zeros of J1(u), where the terms alternate in sign, and
    the last partial sums averaged repeatedly (the Euler transform of
    the tail).
    """
    R = np.asarray(R, dtype=float)
    out = np.zeros_like(R)
    positive = R > 0
    radii = R[positive]
    panels = np.sum(
        _J1_WEIGHTS * g(_J1_U / radii[:, None, None]), axis=-1)
    terms = np.concatenate(
        (panels[:, :_J1_NPANELS].sum(axis=1, keepdims=True),
         panels[:, _J1_NPANELS:]), axis=1)
    sums = np.cumsum(terms, axis=-1)[:, -_J1_NAVERAGE:]
    while sums.shape[1] > 1:
        sums = (sums[:, 1:] + sums[:, :-1]) / 2
    out[positive] = sums[:, 0] / radii ** 2
    return out


def on_log_grid(
        x: np.ndarray, f: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """
    Return a positive function f, smooth in ln x, at x > 0: computed on
    a geometric grid that covers x (_LOG_GRID_DENSITY points per
    decade), and interpolated by a cubic spline of ln f in ln x.
    """
    x = np.asarray(x, dtype=float)
    lo, hi = x.min() / 1.5, x.max() * 1.5
    grid = np.geomspace(lo, hi, max(
        4, int(np.ceil(_LOG_GRID_DENSITY * np.log10(hi / lo))) + 1))
    spline = scipy.interpolate.CubicSpline(np.log(grid), np.log(f(grid)))
    return np.exp(spline(np.log(x)))


def vcirc2_shape_direct(x: np.ndarray, transform: _Transform) -> np.ndarray:
    """
    Return F(x) of the circular velocity (see the module docstring) at
    each x, of the transform T(q) of the pdf of the height in units of
    1 / rd, computed directly.
    """
    return x * bessel_j1_integral(
        x, lambda q: (1 + q ** 2) ** -1.5 * transform(q))


@functools.lru_cache(maxsize=None)
def _vcirc2_shape_table(
        transform: Callable[[np.ndarray, float], np.ndarray]
) -> scipy.interpolate.RectBivariateSpline:
    """
    Return the table of F (see vcirc2_shape) of the transform of a
    vertical law, T(k, h).
    """
    table = [
        vcirc2_shape_direct(_SHAPE_X, functools.partial(transform, h=eta))
        for eta in _SHAPE_ETA]
    return scipy.interpolate.RectBivariateSpline(
        np.log(_SHAPE_ETA), np.log(_SHAPE_X), np.log(table))


def vcirc2_shape(
        x: np.ndarray,
        transform: Callable[[np.ndarray, float], np.ndarray],
        eta: float
) -> np.ndarray:
    """
    Return F(x) of the circular velocity (see the module docstring) at x
    > 0, of the transform T(k, h) of a vertical law and eta = hz / rd:
    from its table where the table covers x and eta (to about 1e-6), and
    otherwise on a log grid (see on_log_grid).
    """
    out = np.empty_like(x)
    inside = (x >= _SHAPE_X[0]) & (x <= _SHAPE_X[-1]) \
        & (_SHAPE_ETA[0] <= eta <= _SHAPE_ETA[-1])
    if inside.any():
        out[inside] = np.exp(_vcirc2_shape_table(transform).ev(
            np.log(eta), np.log(x[inside])))
    if not inside.all():
        out[~inside] = on_log_grid(
            x[~inside], lambda xs: vcirc2_shape_direct(
                xs, functools.partial(transform, h=eta)))
    return out


@functools.lru_cache(maxsize=2)
def _force_tables(axis: Axis) -> np.ndarray:
    """
    Return the tables C of the exponential disk of M = rd = 1 (per G)
    for a force: an array of shape (len(_FORCE_X), heights).
    """
    knots = np.arange(0, _FORCE_EXTENT + 0.25, 0.5)
    geometry = Geometry.from_knots(knots, _FORCE_X, 8)
    # Its weights once, uncached: about 200 MB
    weights = sheet_weights.__wrapped__(
        geometry.knots_key, geometry.radii_key, 8, axis)
    sigma = np.exp(-geometry.points) / (2 * np.pi)
    return (weights.weights @ sigma)[geometry.inverse]


def _force_tables_at(x: np.ndarray, axis: Axis) -> np.ndarray:
    """
    Return the tables C of the exponential disk of M = rd = 1 at the
    radii x for a force (see _force_tables): cubic in ln x
    (see _disk_forces.catmull_rom), linear in x below _FORCE_X[2]; an
    array of shape (heights, len(x)).
    """
    tables = _force_tables(axis)
    # The rows of x > 0 are on a uniform grid of ln x, from row 1
    step = _LN_FORCE_X[1] - _LN_FORCE_X[0]
    rows, coefficients = catmull_rom(
        (np.log(np.maximum(x, _FORCE_X[1])) - _LN_FORCE_X[0]) / step + 1,
        len(_FORCE_X))
    low = x <= _FORCE_X[2]
    k = (x[low] > _FORCE_X[1]).astype(int)
    t = (x[low] - _FORCE_X[k]) / (_FORCE_X[k + 1] - _FORCE_X[k])
    rows[low] = k[:, None] + np.array([0, 1, 1, 1])
    coefficients[low] = np.stack(
        (1 - t, t, np.zeros_like(t), np.zeros_like(t)), axis=-1)
    return np.einsum('rk,rkh->hr', coefficients, tables[rows])


class ExponentialForce(SheetForce):
    """
    A force of an exponential disk at given points, of any scale length
    rd: from the tables C of the disk of M = rd = 1, which scale
    (see _force_tables; the weights of its rings would change with rd),
    within 866 rd of its axis (_FORCE_X[-2], the last radius their cubic
    reaches) and 5 outer radii of its plane, and its far field beyond
    (see SheetForce). Build it with exponential_force.
    """

    def __init__(
            self,
            R: np.ndarray,
            z: np.ndarray,
            rd: float,
            axis: Axis,
            cuts: npt.ArrayLike = ()
    ):
        scale = _FORCE_EXTENT * rd
        near = near_points(z, scale) & (R <= _FORCE_X[-2] * rd)
        radii, inverse = np.unique(R[near] / rd, return_inverse=True)
        super().__init__(
            R, z, near, inverse, scale, axis, height_grid(cuts, scale))
        self._tables = _force_tables_at(radii, axis)
        self._sigma = np.exp(-radii) / (2 * np.pi)
        self._radii = radii * rd
        self._rd = rd
        self._radial = _FORCE_MOMENTS * rd ** FAR_POWERS

    def thin(self, mass: float) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thin disk of the mass
        (Msun).
        """
        unit = mass / self._rd ** 2
        moments = np.zeros((len(FAR_POWERS),) * 2)
        moments[:, 0] = mass * self._radial
        return self._joined(
            self._stack.thin(unit * self._tables, unit * self._sigma),
            moments)

    def thick(
            self,
            mass: float,
            pdf: np.ndarray,
            pdf_at: Callable[[np.ndarray, np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Return the force ((km/s)^2/kpc) of a thick disk of the mass
        (Msun) and the pdf of the height (1/kpc) at the heights, the
        same at every radius, also given by pdf_at
        (see _disk_forces.DiskForce.thick).

        Raises
        ------
        ModelEvaluationError
            If the pdf does not integrate to 1 over the heights
            (see _rings.check_pdfs).
        """
        unit = mass / self._rd ** 2
        check_pdfs(np.ones(1), pdf[None], self._scale, self._grid)

        def slab(index: int, heights: np.ndarray) -> np.ndarray:
            radius = self._radii[index:index + 1]
            return unit * self._sigma[index] * np.broadcast_to(
                pdf_at(radius, heights), (1, 1, len(heights)))[0, 0]
        return self._joined(
            self._stack.thick(
                lambda index: unit * self._tables[:, index, None] * pdf,
                slab),
            mass * np.outer(self._radial, self._vertical @ pdf))


def exponential_force(
        axis: Axis, R: np.ndarray, z: np.ndarray, rd: float,
        cuts: npt.ArrayLike = ()
) -> ExponentialForce:
    """
    Return the radial ('R') or the vertical ('z') force of an
    exponential disk of the scale length rd (kpc) at the points (R, z)
    (kpc, of two arrays of one shape), whose pdf of the height, if
    thick, ends at the cuts (kpc, above its plane;
    see _rings.HeightGrid), if any.
    """
    return ExponentialForce(
        np.asarray(R, dtype=float).ravel(),
        np.asarray(z, dtype=float).ravel(), rd, axis, cuts)
