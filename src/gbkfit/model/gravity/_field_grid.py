"""
The grid of a field about an axisymmetric galaxy, in the spherical
radius and the latitude of its meridional plane (see FieldGrid): its
cells, the integrals of the laplacian of a field over them, and the
gradient of a field of its values at their centres.
"""

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import scipy.interpolate
import scipy.sparse


# A vector field in the meridional plane: its components along R and z
# at points (R, z) (e.g. a gradient, or forces per unit mass)
VectorField: TypeAlias = Callable[
    [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

# The masses (Msun) in the cells between the spheres of radii and the
# latitudes (from the plane) of edges, at both sides of the plane
CellMasses: TypeAlias = Callable[[np.ndarray, np.ndarray], np.ndarray]

# The finest cells of the grids: their width in ln r and the number of
# latitudes (twice as fine changes the forces of QUMOND by less than
# 1e-3)
DLNR = 0.04
NLAT = 40

# The cells of the grids: log-spaced in radius from the inner radius
# (kpc); in latitude, from the plane to the pole, finer near the plane:
#
#     b_k = pi / 2 sinh(beta k / n) / sinh(beta)
_RMIN = 0.01
_BETA = 5.0


class FieldGrid:
    """
    A grid of a field from near the centre of a galaxy (its inner
    radius) to an outer radius, above its plane (the field below it is
    its mirror image), in cells between radii and latitudes.

    Parameters
    ----------
    rmax : float
        The outer radius (kpc), at which the field is given
        (see flux_matrix).
    dlnr : float
        The width of the cells in ln r.
    nlat : int
        The number of latitudes.

    Attributes
    ----------
    r_edges, b_edges : ndarray
        The radii (kpc) and the latitudes (radians, from the plane) of
        the edges of the cells.
    r, b : ndarray
        Those of their centres.
    shape : tuple of int
        The numbers of cells along the radius and the latitude,
        (nr, nlat).
    volumes : ndarray
        The volumes of the cells (kpc^3), of that shape.
    radial_areas : ndarray
        The areas of the spheres between the cells (kpc^2), from the
        inner edge to the outer, of shape (nr + 1, nlat).
    polar_areas : ndarray
        The areas of the cones between the cells (kpc^2), from the plane
        to the pole, of shape (nr, nlat + 1).
    """

    def __init__(self, rmax: float, dlnr: float, nlat: int):
        nr = int(np.ceil(np.log(rmax / _RMIN) / dlnr))
        self.r_edges = np.geomspace(_RMIN, rmax, nr + 1)
        self.b_edges = np.pi / 2 * np.sinh(
            _BETA * np.arange(nlat + 1) / nlat) / np.sinh(_BETA)
        self.r = np.sqrt(self.r_edges[1:] * self.r_edges[:-1])
        self.b = (self.b_edges[1:] + self.b_edges[:-1]) / 2
        self.shape = (nr, nlat)
        cubes = np.diff(self.r_edges ** 3)
        sines = np.diff(np.sin(self.b_edges))
        self.volumes = 2 * np.pi / 3 * np.outer(cubes, sines)
        # The areas of the spheres, 2 pi r^2 (sin b2 - sin b1), and of
        # the cones, 2 pi cos(b) r (r2 - r1)
        self.radial_areas = 2 * np.pi * self.r_edges[:, None] ** 2 * sines
        self.polar_areas = 2 * np.pi * np.cos(self.b_edges) * (
            self.r * np.diff(self.r_edges))[:, None]

    def flux_matrix(self) -> tuple[scipy.sparse.csr_array, np.ndarray]:
        """
        Return the integrals of the laplacian of a field over the cells,
        as a matrix K and the coefficients k of the outer edge: those
        are K w + k w_out, of the field w at the centres of the cells
        (flat, the radius first) and w_out at the outer edge (at the
        latitudes of the cells), with no flux through the inner edge,
        the plane and the pole.

        Returns
        -------
        matrix : csr_array
            The matrix K.
        boundary : ndarray
            The coefficients k.
        """
        nr, nb = self.shape
        index = np.arange(nr * nb).reshape(nr, nb)
        # The areas of the edges between the cells, over the distances
        # between their centres: along the radius, and along the
        # latitude, of the gradient dw / (r db)
        radial = self.radial_areas[1:-1] / np.diff(self.r)[:, None]
        polar = (self.polar_areas[:, 1:-1]
                 / (self.r[:, None] * np.diff(self.b)))
        rows = np.concatenate([
            index[:-1].ravel(), index[:, :-1].ravel()])
        cols = np.concatenate([
            index[1:].ravel(), index[:, 1:].ravel()])
        values = np.concatenate([radial.ravel(), polar.ravel()])
        outer = self.radial_areas[-1] / (self.r_edges[-1] - self.r[-1])
        diagonal = -np.bincount(
            np.concatenate([rows, cols]), np.concatenate([values, values]),
            minlength=nr * nb)
        diagonal[index[-1]] -= outer
        matrix = scipy.sparse.coo_array(
            (np.concatenate([values, values, diagonal]),
             (np.concatenate([rows, cols, np.arange(nr * nb)]),
              np.concatenate([cols, rows, np.arange(nr * nb)]))),
            shape=(nr * nb, nr * nb)).tocsr()
        boundary = np.zeros(nr * nb)
        boundary[index[-1]] = outer
        return matrix, boundary

    def edge_gradients(
            self, w: np.ndarray, w_out: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the gradient of a field across the edges of the cells,
        of its values at their centres and at the outer edge; none
        across the inner edge, the plane and the pole.

        Parameters
        ----------
        w : ndarray
            The field at the centres of the cells, of shape (nr, nlat).
        w_out : ndarray
            The field at the outer edge, at the latitudes of the cells.

        Returns
        -------
        radial : ndarray
            dw/dr across the spheres, from the inner edge to the outer,
            of shape (nr + 1, nlat).
        polar : ndarray
            dw / (r db) across the cones, from the plane to the pole, of
            shape (nr, nlat + 1).
        """
        nr, nb = self.shape
        radial = np.zeros((nr + 1, nb))
        radial[1:-1] = np.diff(w, axis=0) / np.diff(self.r)[:, None]
        radial[-1] = (w_out - w[-1]) / (self.r_edges[-1] - self.r[-1])
        return radial, self._polar_gradients(w, self.r[:, None])

    def gradient(self, w: np.ndarray, w_out: np.ndarray) -> VectorField:
        """
        Return the gradient of a field, of its values at the centres of
        the cells and at the outer edge.

        At the centres of the cells, it is the mean of the gradients
        across their edges; at the outer edge, that across it and that
        along it. It is linear between them (from 0 at the centre of the
        galaxy, and in the plane and at the pole as the mirror images
        give), and 0 beyond the outer edge.

        Parameters
        ----------
        w, w_out : ndarray
            See edge_gradients.

        Returns
        -------
        VectorField
            The gradient (dw/dR, dw/dz) at any points (R, z) (kpc).
        """
        radial, polar = self.edge_gradients(w, w_out)
        outer = self._polar_gradients(w_out, self.r_edges[-1])
        dr = np.vstack([midpoints(radial, 0), radial[-1]])
        db = np.vstack([midpoints(polar, 1), midpoints(outer, 0)])
        cos, sin = np.cos(self.b), np.sin(self.b)
        # Nodes: the centre of the galaxy, the plane and the pole
        nr, nb = self.shape
        nodes_R = np.zeros((nr + 2, nb + 2))
        nodes_z = np.zeros((nr + 2, nb + 2))
        nodes_R[1:, 1:-1] = cos * dr - sin * db
        nodes_z[1:, 1:-1] = sin * dr + cos * db
        nodes_R[1:, 0] = nodes_R[1:, 1]
        nodes_z[1:, -1] = nodes_z[1:, -2]
        axes = (np.concatenate([[0], self.r, self.r_edges[-1:]]),
                np.concatenate([[0], self.b, [np.pi / 2]]))
        interpolate_R = scipy.interpolate.RegularGridInterpolator(
            axes, nodes_R, bounds_error=False, fill_value=0)
        interpolate_z = scipy.interpolate.RegularGridInterpolator(
            axes, nodes_z, bounds_error=False, fill_value=0)

        def gradient(
                R: np.ndarray, z: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            R, z = np.broadcast_arrays(
                np.asarray(R, dtype=float), np.asarray(z, dtype=float))
            # The values of a list of points, in arrays of the shape of
            # R and z (0-d of a scalar point: the sign is applied in
            # place, as a ufunc returns a scalar of 0-d arrays)
            points = np.stack(
                [np.hypot(R, z), np.arctan2(np.abs(z), np.abs(R))],
                axis=-1).reshape(-1, 2)
            grad_R = interpolate_R(points).reshape(R.shape)
            grad_z = interpolate_z(points).reshape(R.shape)
            grad_z *= np.sign(z)
            return grad_R, grad_z

        return gradient

    def _polar_gradients(
            self, w: np.ndarray, r: np.ndarray | float
    ) -> np.ndarray:
        """
        Return dw / (r db) of a field across the cones between the
        latitudes of the cells, from the plane to the pole (0 there), of
        its values at their latitudes (the last axis) at radii r.
        """
        polar = np.zeros(w.shape[:-1] + (self.shape[1] + 1,))
        polar[..., 1:-1] = np.diff(w, axis=-1) / (r * np.diff(self.b))
        return polar


def midpoints(values: np.ndarray, axis: int) -> np.ndarray:
    """Return the means of the neighbouring values along an axis."""
    n = values.shape[axis]
    return (values.take(range(1, n), axis)
            + values.take(range(n - 1), axis)) / 2
