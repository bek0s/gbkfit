"""
The maps of the extra outputs of the components, on the 3d grid of
their evaluation: on the device for those of native kernels (ExtraMaps),
on the host for those evaluated there, the points and the particles
(HostMaps, host_maps).
"""

import logging
from typing import Any

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from .plan import NativeGrid


_log = logging.getLogger(__name__)

# The extra outputs of the motion of a component: its velocity (on the
# line of sight), its parts along the x and y axes of the grid and the
# line of sight, and its dispersion
_MOTION_KEYS = ('vdata', 'vxdata', 'vydata', 'vzdata', 'ddata')


def _weighted_mean(weighted_sum: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """
    Return the mean of each voxel from its weighted sum; NaN without
    weight.
    """
    return np.divide(
        weighted_sum, weight, out=np.full_like(weighted_sum, np.nan),
        where=weight != 0)


def _log_sums(out_extra: dict[str, Any], density_key: str) -> None:
    """
    Log the sums of the absolute values of the main maps, if debug
    messages are logged (each sums a whole map).
    """
    if not _log.isEnabledFor(logging.DEBUG):
        return
    for key in (density_key, 'vdata', 'ddata'):
        if key in out_extra:
            sumabs = np.nansum(np.abs(out_extra[key]))
            _log.debug(f"sum(abs({key})): {sumabs}")


class ExtraMaps:
    """
    The maps of the extra outputs that the plan of a component writes,
    on its 3d grid (each if asked for): the density of the component,
    the means of its velocity (on the line of sight, and as a vector)
    and of its dispersion, weighted by the absolute density (the kernels
    add to their weighted sums and to the sum of the weights), and its
    density after the opacity that dims it.
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            grid: NativeGrid,
            density: bool,
            velocity: bool,
            dispersion: bool,
            opacity: bool
    ):
        shape = tuple(grid['spat_size'][::-1])

        def zeros(planes: tuple[int, ...] = ()) -> DeviceArray:
            array = driver.mem_alloc_d(planes + shape, dtype)
            driver.mem_fill(array, 0)
            return array

        self._driver = driver
        self._density = zeros() if density else None
        self._velocity = zeros() if velocity else None
        # Its parts along the x and y axes and the line of sight
        self._vector = zeros((3,)) if velocity else None
        self._dispersion = zeros() if dispersion else None
        self._weight = zeros() if velocity or dispersion else None
        self._opacity = zeros() if opacity else None

    def native(self) -> dict[str, DeviceArray | None]:
        """
        Return the maps as the native evaluation functions take them.
        """
        return dict(
            rdata_cmp=self._density, ordata_cmp=self._opacity,
            vdata_cmp=self._velocity, ddata_cmp=self._dispersion,
            vdweight_cmp=self._weight, vvec_cmp=self._vector)

    def collect(self, out_extra: dict[str, Any], density_key: str) -> None:
        """
        Add the maps to the extra outputs: the density by density_key
        (e.g. 'bdata' for light, 'odata' for dust), the velocity
        ('vdata'), its parts along the axes of the grid ('vxdata',
        'vydata', 'vzdata'), the dispersion ('ddata') and the density
        after the opacity ('obdata').
        """
        driver = self._driver
        if self._density is not None:
            out_extra[density_key] = driver.mem_copy_d2h(self._density)
        if self._weight is not None:
            weight = driver.mem_copy_d2h(self._weight)
        if self._velocity is not None:
            out_extra['vdata'] = _weighted_mean(
                driver.mem_copy_d2h(self._velocity), weight)
        if self._vector is not None:
            vector = driver.mem_copy_d2h(self._vector)
            for axis, part in zip('xyz', vector):
                out_extra[f'v{axis}data'] = _weighted_mean(part, weight)
        if self._dispersion is not None:
            out_extra['ddata'] = _weighted_mean(
                driver.mem_copy_d2h(self._dispersion), weight)
        if self._opacity is not None:
            out_extra['obdata'] = driver.mem_copy_d2h(self._opacity)
        _log_sums(out_extra, density_key)


def depth_planes(depths: np.ndarray, grid: NativeGrid) -> np.ndarray:
    """
    Return the planes of the grid (of its slab, see NativeGrid) that
    hold the given depths along the line of sight (arcsec, away from the
    viewer): those nearest them, which can be off the grid; 0 without a
    depth axis.
    """
    if grid['spat_step'][2] == 0:
        return np.zeros(np.shape(depths), int)
    return np.floor(
        (np.asarray(depths) - grid['spat_zero'][2]) / grid['spat_step'][2]
        + 0.5).astype(int) - grid['slab_zero']


class HostMaps:
    """
    The maps of the extra outputs of a component evaluated on the host
    (a point, particles), as ExtraMaps holds those of the native
    kernels: its light (as its density, 'bdata'), its light after the
    opacity that dims it (if the grid has opacity: dimmed), and if it
    moves (on a spectral axis that sees its lines: moves) the means of
    its velocity (on the line of sight, and as a vector) and of its
    dispersion, weighted by its absolute light. Its points of light add
    to them (see add), which then go to the outputs (see collect).
    """

    def __init__(self, grid: NativeGrid, dimmed: bool, moves: bool):
        self._grid = grid
        self._shape = tuple(grid['spat_size'][::-1])
        nvoxels = int(np.prod(self._shape))
        self._light = np.zeros(nvoxels)
        self._dimmed = np.zeros(nvoxels) if dimmed else None
        # The weighted sums of the velocity, its parts along the axes
        # and the dispersion, and the sum of the weights
        self._motion = np.zeros((6, nvoxels)) if moves else None

    def add(
            self,
            xs: np.ndarray,
            ys: np.ndarray,
            depths: np.ndarray,
            light: np.ndarray,
            dimmed: np.ndarray | None = None,
            velocity: np.ndarray | None = None,
            vector: np.ndarray | None = None,
            dispersion: np.ndarray | None = None
    ) -> None:
        """
        Add points of light to the maps: in the pixels (xs, ys) of the
        grid at their depths along the line of sight (arcsec, away from
        the viewer; those off the grid, or off its slab, are left out),
        their light, and that after the opacity (dimmed) if the maps
        have it; if they move, their velocities on the line of sight,
        their vectors (of shape (3, n): along the x and y axes of the
        grid and the line of sight, without the systemic velocity) and
        their dispersions (the arguments broadcast together).
        """
        size_x, size_y, size_z = self._grid['spat_size']
        zs = depth_planes(depths, self._grid)
        xs, ys, zs = np.broadcast_arrays(xs, ys, zs)
        kept = (zs >= 0) & (zs < size_z)
        voxels = (zs[kept] * size_y + ys[kept]) * size_x + xs[kept]
        nvoxels = self._light.size

        def summed(values: np.ndarray) -> np.ndarray:
            values = np.broadcast_to(values, kept.shape)[kept]
            return np.bincount(voxels, values, minlength=nvoxels)

        self._light += summed(light)
        if self._dimmed is not None:
            self._dimmed += summed(dimmed)
        if self._motion is not None:
            weight = np.abs(light)
            for row, values in enumerate(
                    (velocity, *vector, dispersion, 1)):
                self._motion[row] += summed(weight * values)

    def collect(
            self,
            driver: Driver,
            dtype: np.dtype,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None
    ) -> None:
        """
        Add the light to the light of the galaxy in the outputs
        ('bdata', and that after the opacity, 'obdata'), those it has,
        and the maps to the extra outputs, if wanted, as
        ExtraMaps.collect does: the light ('bdata'), that after the
        opacity ('obdata'), the velocity ('vdata'), its parts along the
        axes of the grid ('vxdata', 'vydata', 'vzdata') and the
        dispersion ('ddata').
        """

        def host(values: np.ndarray) -> np.ndarray:
            return values.reshape(self._shape).astype(dtype)

        dimmed = self._light if self._dimmed is None else self._dimmed
        for key, values in (('bdata', self._light), ('obdata', dimmed)):
            target = outputs.get(key)
            if target is not None:
                driver.math_add(
                    target, driver.mem_copy_h2d(host(values)), out=target)
        if out_extra is None:
            return
        out_extra['bdata'] = host(self._light)
        if self._dimmed is not None:
            out_extra['obdata'] = host(self._dimmed)
        if self._motion is not None:
            *sums, weight = self._motion
            for key, values in zip(_MOTION_KEYS, sums):
                out_extra[key] = host(_weighted_mean(values, weight))
        _log_sums(out_extra, 'bdata')


def host_maps(
        grid: NativeGrid,
        outputs: dict[str, DeviceArray | None],
        out_extra: dict[str, Any] | None,
        moves: bool
) -> HostMaps | None:
    """
    Return the maps of a component evaluated on the host (see HostMaps)
    for its outputs (see ComponentPlan.evaluate_emission), if it has
    maps to add to: if its extra outputs are wanted, or the outputs have
    the light of its galaxy ('bdata', 'obdata'); with its light after
    the opacity if they have opacity ('odata'). None otherwise.
    """
    if out_extra is None and outputs.get('bdata') is None \
            and outputs.get('obdata') is None:
        return None
    return HostMaps(grid, outputs.get('odata') is not None, moves)
