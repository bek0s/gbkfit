"""
The scalar field of Hu-Sawicki f(R) gravity about an axisymmetric
galaxy: its quasi-static equation, solved on a grid in the spherical
radius and the latitude (see FieldGrid), and the gradient that gives its
fifth force.

Of w = f_R / fbar_R (fbar_R < 0, the field of the background at the
epoch of the galaxy), in physical units (Hu & Sawicki 2007;
Oyaizu 2008):

    laplacian(w) = -a (w^(-1/(n+1)) - 1) + b rho

with a = Rbar / (3 |fbar_R|), b = 8 pi G / (3 c^2 |fbar_R|), Rbar the
Ricci scalar of the background at the epoch and rho the density that
sources the field. Its fifth force is

    (c^2 / 2) grad(f_R) = -(c^2 |fbar_R| / 2) grad(w)

Where the field is unscreened (w ~ 1), it is a third of the Newtonian
force within the Compton wavelength sqrt((n + 1) / a); where it is
screened (w ~ 0, where the density is high enough), it vanishes.
"""

import logging

import numpy as np
import scipy.interpolate
import scipy.sparse
import scipy.sparse.linalg

from gbkfit.params import ModelEvaluationError
from ._field_grid import DLNR, NLAT, CellMasses, FieldGrid, VectorField


_log = logging.getLogger(__name__)

# The field is solved on grids coarse to fine, each from the solution of
# the previous (its screened region in place): of cells this many times
# as large as the finest (see DLNR and NLAT)
_COARSENINGS = (8, 4, 2, 1)

# The Newton iterations of the solution on each grid: at most this many,
# until no change of ln w exceeds the tolerance; w grows at most by a
# factor of 1 + step (linear in w), and shrinks at most by e
_MAX_ITERATIONS = 200
_TOLERANCE = 1e-9


def field_gradient(
        rmax: float,
        masses: CellMasses,
        a: float,
        b: float,
        n: float
) -> VectorField:
    """
    Return the gradient of the field w = f_R / fbar_R of a mass
    (see the module), solved to an outer radius.

    The source of each cell of the grid is its mean density, of its mass
    (that within the inner radius sources nothing). At the outer edge,
    beyond the Compton wavelength, w is in equilibrium with the density
    of the outer cells:

        a (w^(-1/(n+1)) - 1) = b rho

    Parameters
    ----------
    rmax : float
        The outer radius (kpc).
    masses : CellMasses
        The masses of the cells, of the mass that sources the field.
    a, b : float
        The constants of the field equation (kpc^-2 and kpc / Msun).
    n : float
        The index n of Hu & Sawicki.

    Returns
    -------
    VectorField
        The gradient (dw/dR, dw/dz) (kpc^-1) at any points (R, z) (kpc),
        0 beyond the outer radius.

    Raises
    ------
    ModelEvaluationError
        If the Newton iterations do not converge.

    References
    ----------
    Hu W., Sawicki I., 2007, PRD 76, 064004 (arXiv:0705.1158)
    Oyaizu H., 2008, PRD 78, 123523 (arXiv:0807.2449)
    """
    grid, u = None, None
    for coarsening in _COARSENINGS:
        finer = FieldGrid(rmax, coarsening * DLNR, NLAT // coarsening)
        initial = None if grid is None else _interpolated(grid, u, finer)
        u, w_out = _solve(finer, masses, a, b, n, initial)
        grid = finer
    return grid.gradient(np.exp(u).reshape(grid.shape), w_out)


def _solve(
        grid: FieldGrid,
        masses: CellMasses,
        a: float,
        b: float,
        n: float,
        initial: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ln w at the centres of the cells of a grid (flat) and w at
    its outer edge (see field_gradient), by Newton iterations from an
    initial ln w. By default, those start from the larger of the field
    in equilibrium with the density of each cell, where it is screened,
    and that of the equation linear in w - 1, where it is not:

        laplacian(w) = a (w - 1) / (n + 1) + b rho
    """
    power = -1 / (n + 1)
    matrix, boundary = grid.flux_matrix()
    # The masses at both sides of the plane, the volumes above it
    density = masses(grid.r_edges, grid.b_edges) / (2 * grid.volumes)
    w_out = (1 + b * density[-1] / a) ** -(n + 1)
    boundary = boundary * np.tile(w_out, grid.shape[0])
    volumes = grid.volumes.ravel()
    source = b * density.ravel()
    u = initial
    if u is None:
        shifted = matrix - scipy.sparse.diags_array(volumes * a / (n + 1))
        linear = 1 + scipy.sparse.linalg.spsolve(
            shifted.tocsc(),
            volumes * source - boundary - matrix @ np.ones(volumes.size))
        u = np.maximum(-(n + 1) * np.log1p(source / a),
                       np.log(np.maximum(linear, np.finfo(float).tiny)))
    for iteration in range(1, _MAX_ITERATIONS + 1):
        w = np.exp(u)
        residual = (matrix @ w + boundary
                    + volumes * (a * (w ** power - 1) - source))
        jacobian = (matrix @ scipy.sparse.diags_array(w)
                    - scipy.sparse.diags_array(
                        volumes * a / (n + 1) * w ** power))
        step = scipy.sparse.linalg.spsolve(jacobian.tocsc(), -residual)
        u = u + np.where(
            step > 0, np.log1p(np.maximum(step, 0)), np.maximum(step, -1))
        if np.max(np.abs(step)) < _TOLERANCE:
            _log.debug(
                f"the field on {grid.shape} cells converged in {iteration} "
                f"iterations")
            return u, w_out
    raise ModelEvaluationError(
        f"the scalar field of f(R) did not converge in {_MAX_ITERATIONS} "
        f"iterations")


def _interpolated(
        grid: FieldGrid, u: np.ndarray, finer: FieldGrid
) -> np.ndarray:
    """
    Return ln w at the centres of the cells of a finer grid (flat), from
    its values at those of a grid (flat): linear in ln r and the
    latitude, the nearest beyond its centres.
    """
    axes = (np.log(grid.r), grid.b)
    interpolate = scipy.interpolate.RegularGridInterpolator(
        axes, u.reshape(grid.shape))
    lnr, b = np.meshgrid(
        np.clip(np.log(finer.r), axes[0][0], axes[0][-1]),
        np.clip(finer.b, axes[1][0], axes[1][-1]), indexing='ij')
    return interpolate(np.stack([lnr, b], axis=-1)).ravel()
