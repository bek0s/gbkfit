"""
The evaluation of components on the host, in numpy (the points and the
particles), as the native kernels evaluate the disks: where positions
on the sky fall on the grid, the opacity in front of them, and the
spectra of their lines.
"""

import numpy as np
import scipy.special

from .depth import DepthPlanes
from .plan import NativeGrid


# The half-width of the window of channels of a line, in its
# dispersions: the light beyond it (6e-7 of it) is left out
_LINE_WINDOW = 5


def sky_to_grid(
        x: np.ndarray, y: np.ndarray, grid: NativeGrid
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return positions or vectors on the sky (x and y) along the x and y
    axes of the grid, which is rotated by spat_rota (as the kernels,
    see gmodel_vector_to_grid).
    """
    rota = np.radians(grid['spat_rota'])
    return (x * np.cos(rota) + y * np.sin(rota),
            -x * np.sin(rota) + y * np.cos(rota))


def grid_pixels(
        x: np.ndarray, y: np.ndarray, grid: NativeGrid
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return positions on the sky (arcsec) in pixels along the x and y
    axes of the grid: whole numbers at the centres of the pixels, 0 at
    the first.
    """
    gx, gy = sky_to_grid(x, y, grid)
    return ((gx - grid['spat_zero'][0]) / grid['spat_step'][0],
            (gy - grid['spat_zero'][1]) / grid['spat_step'][1])


def planes_of(grid: NativeGrid) -> DepthPlanes:
    """
    Return the planes of the grid, those of its slab of a depth axis
    (see NativeGrid).
    """
    slab = slice(grid['slab_zero'], grid['slab_zero'] + grid['spat_size'][2])
    if 'planes' in grid:
        return DepthPlanes(*(values[slab] for values in grid['planes']))
    zero, step = grid['spat_zero'][2], grid['spat_step'][2]
    return DepthPlanes(
        zero + step * np.arange(slab.start, slab.stop),
        np.full(grid['spat_size'][2], step))


def planes_at(
        depths: np.ndarray | float, grid: NativeGrid
) -> np.ndarray:
    """
    Return where depths along the line of sight (arcsec, away from the
    viewer) are along the depth axis of the grid, in planes from the
    first of the whole axis: whole numbers at their middles (as the
    kernels, see gmodel_depth_to_plane).
    """
    depths = np.asarray(depths)
    if 'planes' not in grid:
        return (depths - grid['spat_zero'][2]) / grid['spat_step'][2]
    positions, lengths = grid['planes']
    z = np.searchsorted(positions - lengths / 2, depths, side='right') - 1
    z = np.maximum(z, 0)
    return z + (depths - positions[z]) / lengths[z]


def optical_depths(
        columns: np.ndarray,
        depths: np.ndarray | float,
        grid: NativeGrid,
        pixels: tuple[np.ndarray, ...] = ()
) -> np.ndarray:
    """
    Return the optical depth in each cube of opacity from the viewer to
    the given depths along lines of sight (arcsec, away from the
    viewer; of shape (ncubes, *depths.shape)), from that from the
    viewer to the far side of each voxel (columns, of shape
    (ncubes, nz, ...)), at the given pixels of its other axes (index
    arrays, if any). The absorbers of each voxel are spread uniformly
    along it, as in the kernels (see gmodel_optical_depth): it is 0 in
    front of the grid, that of the whole line of sight behind it, and
    NaN at a NaN depth.
    """
    size = grid['spat_size'][2]
    # The position from the near side of the grid (in voxels), and its
    # voxel
    p = np.clip(planes_at(depths, grid) + 0.5, 0, size)
    z = np.minimum(np.nan_to_num(p).astype(int), size - 1)
    far = columns[(slice(None), z, *pixels)]
    front = np.where(
        z > 0, columns[(slice(None), np.maximum(z - 1, 0), *pixels)], 0)
    return front + (p - z) * (far - front)


def line_window(sigmas: np.ndarray, grid: NativeGrid) -> int:
    """
    Return the half-width of the window of channels of lines of the
    given dispersions (km/s) on the spectral axis of the grid
    (see line_spectra): _LINE_WINDOW dispersions of the widest, and a
    channel more.
    """
    return int(np.ceil(
        _LINE_WINDOW * np.max(sigmas, initial=0) / grid['spec_step'])) + 1


def line_spectra(
        centres: np.ndarray,
        sigmas: np.ndarray,
        half: int,
        grid: NativeGrid
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the light of lines of the given centres and dispersions
    (km/s) on the spectral axis of the grid, per unit flux, in a window
    of half channels on each side of their centres (see line_window),
    and those channels: both of shape (n, 2 half + 1), the channels off
    the axis -1 and without light. Each channel has the mean of the
    Gaussian of its line over it; a line of no dispersion is all in the
    channel that holds its centre.
    """
    size, step, zero = grid['spec_size'], grid['spec_step'], grid['spec_zero']
    nearest = np.rint((centres - zero) / step).astype(int)
    channels = nearest[:, None] + np.arange(-half, half + 1)
    lower = zero + (channels - 0.5) * step
    edges = np.stack([lower, lower + step]) - centres[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        cdf = 0.5 * (1 + scipy.special.erf(
            edges / (np.sqrt(2) * sigmas[:, None])))
    # A line of no dispersion: a step at its centre
    cdf = np.where(sigmas[:, None] > 0, cdf, edges > 0)
    light = (cdf[1] - cdf[0]) / step
    off = (channels < 0) | (channels >= size)
    return np.where(off, 0, light), np.where(off, -1, channels)
