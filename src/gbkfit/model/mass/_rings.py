"""
The pull of the rings of axisymmetric disks, which their gravity in
their plane (see _disk_gravity) and their forces off it
(see _disk_forces) integrate: the kernels of a ring, the panels of the
radii on which the density is a polynomial, the integral of a kernel
over them, the heights of thick disks, and the keys of the cache of
their weights.

The radii are cut into panels at knots, where the profile may have
kinks (e.g. the nodes of a linear profile). On each panel, the density
is the polynomial of a given degree through its values at the
Gauss-Lobatto points of the panel (degree 1: linear between the knots),
so that the integral of a kernel against it is a linear map of the
density at those points (the density points): weights that depend on
the geometry only, kept in the cache of _cache, relative to the outer
radius of the disk. The weights integrate the kernel against each
polynomial of the panels: by Gauss-Legendre quadrature on the panels far
from R, and on the panels near R on sub-panels of geometric widths
toward R, where a kernel peaks, or has a logarithm and a pole (whose
principal value is exact, see Panels.integral).
"""

import dataclasses
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.special

from gbkfit.params import ModelEvaluationError
from . import _quadrature
from ._cache import cached


# The resolution of the keys of the cache: lengths relative to the outer
# radius of a disk are rounded to multiples of 2^-40
KEY_RESOLUTION = 2.0 ** 40

# The quadrature of the far panels (Gauss-Legendre on [-1, 1]), and of
# the near ones (on [0, 1], toward 0: sub-panels of geometric widths)
_FAR_X, _FAR_W = np.polynomial.legendre.leggauss(16)
_NEAR_T, _NEAR_W = _quadrature.panel_nodes(
    np.concatenate(([0], np.geomspace(1e-12, 1, 30))), 10)

# The most far panels that are integrated at once. The kernels at the
# points of all panels and at all heights would take over 100 MB for
# each radius of a disk of many rings, and the radii are in threads.
_FAR_PANELS = 32

# The edges of the panels of the heights of thick disks
# (see HeightGrid), in units of the outer radius of the disk: of
# geometric widths from 1e-9 to 10
_HEIGHT_EDGES = np.concatenate(([0], np.geomspace(1e-9, 10, 22)))

# How close to 1 the integral of a height pdf over the heights must be
_PDF_TOLERANCE = 1e-6


def rounded(x: npt.ArrayLike, scale: float = 1.0) -> np.ndarray:
    """
    Return lengths x relative to scale (the outer radius of a disk),
    rounded to the resolution of the keys of the cache, in its units.
    """
    return np.round(np.asarray(x, dtype=float) / scale * KEY_RESOLUTION)


def to_key(x: npt.ArrayLike, scale: float = 1.0) -> bytes:
    """Return the key of the cache of lengths x (see rounded)."""
    return rounded(x, scale).tobytes()


def from_key(key: bytes) -> np.ndarray:
    """Return the relative lengths of a key of the cache."""
    return np.frombuffer(key) / KEY_RESOLUTION


@dataclasses.dataclass(frozen=True)
class HeightGrid:
    """
    The heights of a thick disk, in units of its outer radius, and the
    weights of a quadrature over them (of one side of its plane):
    Gauss-Legendre points of 8 on panels of geometric widths from 1e-9
    to 10, split at the heights where its pdfs of the height end (its
    cuts: e.g. the zmax of the density height traits of the component it
    follows, beyond which they are 0), so that each panel holds a smooth
    piece of them. (A pdf cut within a panel would integrate there only
    to about its jump times the width of the panel: e.g. to 1.0002 for a
    sech2 cut at 3.75 scale heights.) The key of the cuts names the grid
    in the cache of the weights.
    """
    edges: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    key: bytes


def height_grid(cuts: npt.ArrayLike = (), scale: float = 1.0) -> HeightGrid:
    """
    Return the heights of a thick disk of the outer radius scale (kpc),
    whose pdfs of the height end at the cuts (kpc, above its plane;
    see HeightGrid): those within the panels of its heights, rounded as
    the keys of the cache are.
    """
    relative = np.asarray(cuts, dtype=float).ravel() / scale
    inside = relative[
        (relative > _HEIGHT_EDGES[1]) & (relative < _HEIGHT_EDGES[-1])]
    return height_grid_of(np.unique(rounded(inside)).tobytes())


@cached
def height_grid_of(key: bytes) -> HeightGrid:
    """Return the height grid of the cuts of a key (see height_grid)."""
    edges = np.unique(np.concatenate((_HEIGHT_EDGES, from_key(key))))
    nodes, weights = _quadrature.panel_nodes(edges, 8)
    return HeightGrid(edges, nodes, weights, key)


def check_pdfs(
        sigmas: np.ndarray, pdfs: np.ndarray, scale: float, grid: HeightGrid
) -> None:
    """
    Raise ModelEvaluationError if a pdf of the height (at the heights of
    the grid times scale, the outer radius of the disk) does not
    integrate to 1 (within _PDF_TOLERANCE, and not NaN) over them where
    its surface density is not 0: the heights do not resolve it (e.g.
    heavy tails, or a scale height below about 1e-8 of the outer radius
    of the disk).
    """
    mass = 2 * scale * (pdfs @ grid.weights)
    unresolved = ~(np.abs(mass - 1) <= _PDF_TOLERANCE) & (sigmas != 0)
    if np.any(unresolved):
        worst = mass[unresolved][np.argmax(np.abs(mass[unresolved] - 1))]
        raise ModelEvaluationError(
            f"a height pdf of a thick disk integrates to {worst} over the "
            f"heights of its gravity, not 1: its heights are not resolved "
            f"(e.g. heavy tails, or a scale height below 1e-8 of the outer "
            f"radius of the disk)")


def thin_kernel(
        R: npt.ArrayLike, a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """
    Return 2 [a K / (a + R) - (a E - R) / d]: the pull of the ring at a
    (per G and surface density) without its pole -2 R / d, with a
    logarithm at a = R only (d = a - R, given apart to keep its
    precision near R).
    """
    p = (d / (a + R)) ** 2
    e = scipy.special.ellipe(1 - p)
    return 2 * (a * scipy.special.ellipkm1(p) / (a + R)
                - (R * (e - 1) + d * e) / d)


def thick_kernel(
        R: npt.ArrayLike, a: np.ndarray, d: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """
    Return 4 a / D [K - E (a^2 - R^2 + h^2) / (d^2 + h^2)]: the pull of
    the ring at a and h (per G and density), for h > 0 (d = a - R,
    see thin_kernel).
    """
    d2 = (a + R) ** 2 + h ** 2
    near2 = d ** 2 + h ** 2
    p = near2 / d2
    return 4 * a / np.sqrt(d2) * (
        scipy.special.ellipkm1(p)
        - scipy.special.ellipe(1 - p) * (d * (a + R) + h ** 2) / near2)


def vertical_kernel(
        a: np.ndarray, d: np.ndarray, R: npt.ArrayLike, zeta: np.ndarray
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


# A kernel of a ring: its values at the radii a of an array, of
# d = a - R (see thin_kernel), of the shape of a and some trailing axes
Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclasses.dataclass(frozen=True)
class Panels:
    """
    The panels between knots, with the density a polynomial of a degree
    on each: their edges, the Gauss-Lobatto points of the polynomials
    (on [-1, 1]), and the index of the density point of each of them on
    each panel (the panels share their edges).
    """
    lo: np.ndarray
    hi: np.ndarray
    nodes: np.ndarray
    indices: np.ndarray

    @classmethod
    def from_knots(cls, knots: np.ndarray, degree: int) -> Panels:
        """
        Return the panels between knots, of polynomials of a degree.
        """
        npanels = len(knots) - 1
        indices = np.arange(npanels)[:, None] * degree \
            + np.arange(degree + 1)
        return cls(knots[:-1], knots[1:], _gauss_lobatto(degree + 1), indices)

    @property
    def size(self) -> int:
        """Return the number of the density points."""
        return int(self.indices[-1, -1]) + 1

    def points(self) -> np.ndarray:
        """Return the radii of the density points."""
        width = self.hi - self.lo
        points = self.lo[:, None] + (self.nodes + 1) / 2 * width[:, None]
        return np.concatenate((points[:, :-1].ravel(), self.hi[-1:]))

    def basis(self, panel: int, a: np.ndarray) -> np.ndarray:
        """
        Return the polynomials of a panel at the radii a: an array of
        shape (len(a), degree + 1).
        """
        lo, hi = self.lo[panel], self.hi[panel]
        return _lagrange(self.nodes, 2 * (a - lo) / (hi - lo) - 1)

    def near(self, R: float) -> np.ndarray:
        """
        Return whether each panel is near R: not farther from R than its
        width.
        """
        distance = np.maximum(np.maximum(self.lo - R, R - self.hi), 0)
        return distance <= self.hi - self.lo

    def far_quadrature(
            self, panels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the quadrature points of far panels, given by their
        indices, and their weights (arrays of shape (panels, points)),
        and the polynomials of the panels at them (an array of shape
        (points, degree + 1)).
        """
        lo = self.lo[panels, None]
        width = self.hi[panels, None] - lo
        return (lo + (_FAR_X + 1) / 2 * width, _FAR_W / 2 * width,
                _lagrange(self.nodes, _FAR_X))

    def near_quadrature(
            self, panel: int, R: float
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Return the quadrature of a near panel, graded toward R: in two
        pieces if R is inside it, else in one graded toward its end
        nearest R. For each piece, its points a, a - R (apart, to keep
        its precision), their weights, and the polynomials of the panel
        at them.
        """
        lo, hi = self.lo[panel], self.hi[panel]
        if R <= lo:
            pieces = [(lo, hi - lo)]
        elif R >= hi:
            pieces = [(hi, lo - hi)]
        else:
            pieces = [(R, lo - R), (R, hi - R)]
        quadrature = []
        for end, length in pieces:
            # From the end, over the signed length
            offset = _NEAR_T * length
            a = end + offset
            quadrature.append((
                a, (end - R) + offset, _NEAR_W * abs(length),
                self.basis(panel, a)))
        return quadrature

    def integral(
            self, R: float, kernel: Kernel, pole: float = 0.0
    ) -> np.ndarray:
        """
        Return the weights of the integral over a of a kernel at R, plus
        a pole at R (its principal value), times the density:

            int [kernel(a, a - R) + pole / (a - R)] sigma(a) da

        = weights @ sigma at the density points, an array of shape
        (points,) + T for a kernel of trailing axes T (e.g. heights).
        """
        near = self.near(R)
        far = np.flatnonzero(~near)
        # At least one block: an empty one has the trailing axes too
        rows = np.concatenate([
            self._far_rows(panels, R, kernel, pole)
            for panels in np.array_split(far, len(far) // _FAR_PANELS + 1)])
        out = np.zeros((self.size,) + rows.shape[2:])
        np.add.at(out, self.indices[far], rows)
        for panel in np.flatnonzero(near):
            pieces = self.near_quadrature(panel, R)
            row = sum(np.einsum('n...,n,nq->q...', kernel(a, d), w, basis)
                      for a, d, w, basis in pieces)
            if pole:
                pv = self._principal_value(panel, R, pieces)
                row = row + pole * _with_axes(pv, row.ndim)
            out[self.indices[panel]] += row
        return out

    def _far_rows(
            self, panels: np.ndarray, R: float, kernel: Kernel, pole: float
    ) -> np.ndarray:
        """
        Return the weights of the integral of a kernel and a pole at R
        (see integral) over each of the given panels, which are far from
        R: an array of shape (panels, degree + 1) + T.
        """
        a, w, basis = self.far_quadrature(panels)
        values = kernel(a, a - R)
        if pole:
            values = values + _with_axes(pole / (a - R), values.ndim)
        return np.einsum('pn...,pn,nq->pq...', values, w, basis)

    def _principal_value(
            self,
            panel: int,
            R: float,
            pieces: list[tuple[np.ndarray, ...]]
    ) -> np.ndarray:
        """
        Return the weights of PV int sigma(a) / (a - R) da on a panel
        near R, of its quadrature (see near_quadrature): by subtraction
        of the polynomial L at R, int (L - L(R)) / (a - R) da plus L(R)
        ln|a - R| at its ends (the ln 0 at a knot R cancels with that of
        the panel on its other side).
        """
        lo, hi = self.lo[panel], self.hi[panel]
        at_R = self.basis(panel, np.array([R]))[0] if lo <= R <= hi else 0
        weights = sum((w / d) @ (basis - at_R) for _, d, w, basis in pieces)
        if hi > R >= lo:
            weights += at_R * np.log(hi - R)
        if lo < R <= hi:
            weights -= at_R * np.log(R - lo)
        return weights


def _with_axes(values: np.ndarray, ndim: int) -> np.ndarray:
    """Return an array with axes of 1 added at its end, up to ndim."""
    return values.reshape(values.shape + (1,) * (ndim - values.ndim))


def _gauss_lobatto(n: int) -> np.ndarray:
    """Return the n Gauss-Lobatto points on [-1, 1]."""
    legendre = np.polynomial.legendre.Legendre.basis(n - 1)
    inner = np.sort(legendre.deriv().roots().real)
    return np.concatenate(([-1], inner, [1]))


def _lagrange(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Return the Lagrange polynomials of the nodes at the points x: an
    array of shape (len(x), len(nodes)).
    """
    out = np.ones((len(x), len(nodes)))
    for i, node in enumerate(nodes):
        others = np.delete(nodes, i)
        out[:, i] = np.prod(
            (x[:, None] - others) / (node - others), axis=1)
    return out


@dataclasses.dataclass(frozen=True)
class Geometry:
    """
    The geometry of a disk at given radii: its outer radius (scale), the
    radii of its density points, the keys of the cache of its knots and
    of its radii (each once), relative to its outer radius, and the
    index of each radius in its radii. Radii closer than the resolution
    of the cache are one.
    """
    scale: float
    points: np.ndarray
    knots_key: bytes
    radii_key: bytes
    inverse: np.ndarray

    @classmethod
    def from_knots(
            cls, knots: np.ndarray, radii: np.ndarray, degree: int
    ) -> Geometry:
        """
        Return the geometry of the panels between knots, of polynomials
        of a degree, at the radii.
        """
        knots = np.asarray(knots, dtype=float)
        scale = float(knots[-1])
        radii_rounded, inverse = np.unique(
            rounded(radii, scale), return_inverse=True)
        return cls(
            scale, Panels.from_knots(knots, degree).points(),
            to_key(knots, scale), radii_rounded.tobytes(), inverse)
