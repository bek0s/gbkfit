"""
The pixels around the narrow peaks of smooth components (draw_peaks). A
smooth component samples its light at the centres of the pixels: they
miss a peak that is narrower than a pixel (e.g. the centre of a Sersic
profile, or a small blob of a disk), or count it for far too much of the
pixel. Those pixels are drawn again, on a grid of their own whose points
crowd together at the peak (PeakArea), and take their means.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from ._host import grid_pixels, planes_at, planes_of
from .depth import DepthPlanes
from .plan import NativeGrid, PixelPoint


# The pixels (and planes) on each side of that of a peak that are drawn
# again. They take their means up to _FULL pixels from the peak, and
# from there on less and less of them, to none past the last: a pixel
# does not jump as a peak moves across the grid.
_REACH = 4
_FULL = 3.5
_SIZE = 2 * _REACH + 1
_PIXELS = np.arange(_SIZE)

# The widths of a peak (in pixels, see Peak) between which its pixels
# come to take their means: the centres of the pixels sample a wider one
# well enough (an exponential of a scale of 5 pixels, a Gaussian of
# 0.8). In between, the pixels do not jump as the width changes.
_WIDTHS = 0.15, 0.25

# The change of the light over the width of a peak, as a power of e: it
# is small, to tell a sharp peak from a round one
PEAK_CHANGE = 0.05

# The distances from a peak (in pixels), from its width on, where it
# splits its columns and rows of pixels into cells, each with the two
# points of Gauss-Legendre (from its middle, in its widths). The light
# of a spike within the first is too little to matter.
_CELLS = 0.02 * 2.5 ** np.arange(6)
_GAUSS = np.array([-0.5, 0.5]) / np.sqrt(3)

# The same of its planes (in planes), each cell a plane: a component of
# a thin layer has the light of the whole length of each
_PLANES = 0.02 * 1.25 ** np.arange(25)

# The outputs of a component on the voxels of a grid, not on its pixels
# (see the native Outputs): of its fields, those of a volume
_VOXEL_OUTPUTS = (
    'rdata', 'ordata', 'fields', 'rdata_cmp', 'ordata_cmp', 'vdata_cmp',
    'ddata_cmp', 'vdweight_cmp', 'vvec_cmp')


class Peak(NamedTuple):
    """
    A peak of a smooth component on the sky (see NativePlan.peaks).

    Attributes
    ----------
    x, y : float
        Where it is on the sky (arcsec).
    depth : float
        Its depth along the line of sight (arcsec, away from the
        viewer).
    width : float
        The distance from it over which the light changes by a factor
        exp(PEAK_CHANGE) (arcsec): next to nothing for a spike (e.g. of
        a Sersic profile of a high index).
    compact : bool
        Whether the light is even away from it along the line of sight
        too, as that of a spheroid: then only the voxels around it are
        drawn again, not all of the lines of sight through its pixels.
        The light of a disk or a cone is a layer, and a peak goes
        through it.
    """
    x: float
    y: float
    depth: float
    width: float
    compact: bool = False


class PeakArea:
    """
    The pixels around a peak, and the grid that draws them again. Its
    columns and rows crowd together at the peak (and at others in these
    pixels). For a component with a depth, so do its planes. If it is of
    some planes alone (see Peak.compact), a second grid (rest) has the
    others, of the pixels as they are.

    Parameters
    ----------
    driver : Driver
        The driver.
    dtype : np.dtype
        The floating type of the evaluation.
    grid : NativeGrid
        The grid of the pixels.
    corner : tuple of int
        The first pixel along x and y. The area can go past the edges of
        the grid.
    share : np.ndarray
        How much each pixel takes its mean, from 0 to 1 (rows, columns).
    peaks : np.ndarray
        The positions of the peaks along x, y and z (in pixels and
        planes of the grid, whole at their centres), a column for each.
    width : float
        The width of the narrowest (in pixels).
    planes : slice, optional
        The planes that are drawn again, of a component with a depth.
    compact : bool
        Whether the light is that of compact peaks alone (see Peak).
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            grid: NativeGrid,
            corner: tuple[int, int],
            share: np.ndarray,
            peaks: np.ndarray,
            width: float,
            planes: slice | None,
            compact: bool
    ):
        (nx, ny, _), (dx, dy, _), (x0, y0, _) = (
            grid['spat_size'], grid['spat_step'], grid['spat_zero'])
        cells = _CELLS[_CELLS > width]
        points, lengths, owners = _points(peaks[:2], cells, corner, _SIZE)
        # Its pixels that are on the grid: there, and among its own
        x, y = (
            slice(max(start, 0), min(start + _SIZE, size))
            for start, size in zip(corner, (nx, ny)))
        own_x, own_y = (
            slice(axis.start - start, axis.stop - start)
            for axis, start in zip((x, y), corner))
        self._driver = driver
        self._dtype = dtype
        self._backend = driver.native_class('Cubes', dtype)
        self._pixels = y, x
        self._planes = planes
        self._share = share[own_y, own_x]
        # The weights of the columns and rows of its grid in the means
        # of its pixels (pixels, columns or rows)
        self._weights = (
            owners[0, own_x] * lengths[0], owners[1, own_y] * lengths[1])
        columns = points.shape[1]
        arrays = dict(
            points_x=x0 + dx * points[0], points_y=y0 + dy * points[1],
            x_weights=self._weights[0], y_weights=self._weights[1],
            share=self._share)
        if planes is None:
            self._arrays = arrays = self._to_device(arrays)
            self.grid: NativeGrid = grid | dict(
                spat_size=(columns, columns, grid['spat_size'][2]),
                points_x=arrays['points_x'], points_y=arrays['points_y'])
            self.rest: NativeGrid | None = None
            return
        # Its planes: those of a layer each fill their cell, as it can
        # be thinner than that. The first, at their front, has no
        # length: the opacity in front of the next is its own.
        points_z, lengths, owners = (values[0] for values in _points(
            peaks[2:], cells if compact else _PLANES[_PLANES > width],
            (planes.start,), planes.stop - planes.start, gauss=compact))
        points_z = np.append(planes.start - 0.5, points_z)
        lengths = np.append(0, lengths)
        self._far_sides = planes.start + np.cumsum(lengths)
        self._owners = np.insert(owners, 0, 0, axis=1)
        # (the plane of each; the first is at the near side of its own)
        own = np.clip(
            np.rint(points_z), planes.start, planes.stop - 1).astype(int)
        pixels = planes_of(grid)
        drawn = DepthPlanes(
            pixels.positions[own]
            + (points_z - own) * pixels.lengths[own],
            lengths * pixels.lengths[own])
        # The rest: its own planes there have no length, and so no light
        rest = DepthPlanes(pixels.positions, pixels.lengths.copy())
        rest.lengths[planes] = 0
        self._arrays = arrays = self._to_device(arrays | dict(
            points_z=drawn.positions, depths=drawn.lengths,
            owners=self._owners, rest_points_z=rest.positions,
            rest_depths=rest.lengths))
        self.grid = grid | dict(
            spat_size=(columns, columns, len(points_z)), slab_zero=0,
            points_x=arrays['points_x'], points_y=arrays['points_y'],
            points_z=arrays['points_z'], depths=arrays['depths'],
            planes=drawn)
        self.rest = None if not rest.lengths.any() else grid | dict(
            spat_size=(
                x.stop - x.start, y.stop - y.start, grid['spat_size'][2]),
            spat_zero=(
                x0 + dx * x.start, y0 + dy * y.start, grid['spat_zero'][2]),
            slab_zero=0, points_z=arrays['rest_points_z'],
            depths=arrays['rest_depths'], planes=rest)

    def of(self, name: str, data: DeviceArray) -> DeviceArray:
        """
        Return a view of its pixels in an output on the grid, of the
        given name, or of its voxels, if the output has some and its
        planes crowd together.
        """
        if self._on_voxels(name):
            return data[(..., self._planes, *self._pixels)]
        return data[(..., *self._pixels)]

    def blank(self, name: str, data: DeviceArray) -> DeviceArray:
        """
        Return an output on its grid, of zeros, for one on the grid of
        the pixels.
        """
        columns, rows, planes = self.grid['spat_size']
        shape = data.shape[:-2] + (rows, columns)
        if self._on_voxels(name):
            shape = data.shape[:-3] + (planes, rows, columns)
        output = self._driver.mem_alloc_d(shape, data.dtype)
        self._driver.mem_fill(output, 0)
        return output

    def opacity(self, cubes: DeviceArray) -> DeviceArray:
        """
        Return the optical depth from the viewer to the far side of each
        voxel of its grid, from those of the grid of the pixels (see
        ComponentPlan.evaluate_emission), whose absorbers are spread
        uniformly in each voxel.
        """
        matmul = self._driver.math_matmul
        x_owners, y_owners = (weights > 0 for weights in self._weights)
        cubes = matmul(
            matmul(self._upload(y_owners.T), cubes[(..., *self._pixels)]),
            self._upload(x_owners))
        if self._planes is None:
            return cubes
        # Each far side is in a voxel, between the far sides of the one
        # before (none, for the first) and of itself
        nz = cubes.shape[1]
        sides = np.clip(self._far_sides, 0, nz)
        voxels = np.minimum(sides.astype(int), nz - 1)
        rows = np.arange(len(sides))
        weights = np.zeros((len(sides), nz + 1))
        weights[rows, voxels] = voxels + 1 - sides
        weights[rows, voxels + 1] = sides - voxels
        return self._over_planes(self._upload(weights[:, 1:]), cubes)

    def rest_opacity(self, cubes: DeviceArray) -> DeviceArray:
        """Return that of its grid of the rest (see opacity)."""
        return cubes[(..., *self._pixels)].copy()

    def add_means(
            self,
            name: str,
            data: DeviceArray,
            before: DeviceArray,
            drawn: DeviceArray
    ) -> None:
        """
        Give its pixels of an output what they have without its grid
        (before) and the means of what the component adds there (drawn).
        """
        arrays = self._arrays
        y, x = self._pixels
        planes = slice(None)
        if self._on_voxels(name):
            drawn = self._over_planes(arrays['owners'], drawn)
            planes = self._planes
        # Cube by cube, whose planes are next to each other
        cubes = [_cubes(values) for values in (drawn, before, data)]
        for cube_drawn, cube_before, cube in zip(*cubes):
            self._backend.means(
                (x.start, y.start), arrays['x_weights'], arrays['y_weights'],
                arrays['share'], cube_drawn, cube_before, cube[planes])

    def write_fields(self, data: DeviceArray, drawn: DeviceArray) -> None:
        """
        Give its pixels of the fields of the march of radiative transfer
        (see FieldsLayout) those of the light on its grid (drawn): the
        mean light, and its mean velocity, its dispersion, and its mean
        position or line opacity. The march draws one Gaussian of them
        for each voxel, not the sum of the lines of the points of the
        grid, whose shape can be another (see SceneEvaluation).
        """
        driver = self._driver
        pixels = self.of('fields', data)
        x_weights, y_weights = self._weights
        means = y_weights @ self._moments(driver.mem_copy_d2h(drawn)) \
            @ x_weights.T
        if self._planes is not None:
            means = np.einsum('zp,...pyx->...zyx', self._owners, means)
        moments = (1 - self._share) * self._moments(
            driver.mem_copy_d2h(pixels)) + self._share * means
        light = moments[0]
        fields = np.divide(
            moments, light, out=np.zeros_like(moments), where=light != 0)
        fields[2] = np.sqrt(np.maximum(fields[2] - fields[1] ** 2, 0))
        fields[0] = light
        if self._planes is not None:
            fields[3:] = moments[3:]
        driver.mem_copy_d2d(
            driver.mem_copy_h2d(fields.astype(data.dtype)), pixels)

    def _on_voxels(self, name: str) -> bool:
        """
        Check whether its grid has an output on its own planes, not on
        those of the grid of the pixels, or on its pixels.
        """
        return self._planes is not None and name in _VOXEL_OUTPUTS

    def _moments(self, fields: np.ndarray) -> np.ndarray:
        """
        Return the sums that the fields of the light add up as (see
        write_fields): the light, its velocities and their squares, and
        its positions, or its line opacity.
        """
        light, velocity, dispersion, *others = np.asarray(fields, float)
        if self._planes is None:
            # (a layer has no position where it has no light)
            others = [np.where(light != 0, light * z, 0) for z in others]
        return np.stack([
            light, light * velocity,
            light * (velocity ** 2 + dispersion ** 2), *others])

    def _over_planes(
            self, weights: DeviceArray, data: DeviceArray
    ) -> DeviceArray:
        """
        Return the weighted sums of an output along its planes, of the
        weights (sums, planes).
        """
        *others, planes, rows, columns = data.shape
        sums = self._driver.math_matmul(
            weights, data.reshape(*others, planes, rows * columns))
        return sums.reshape(*others, len(weights), rows, columns)

    def _upload(self, values: np.ndarray) -> DeviceArray:
        """Return values on the device, of the evaluation's type."""
        return self._driver.mem_copy_h2d(
            np.ascontiguousarray(values, self._dtype))

    def _to_device(
            self, arrays: dict[str, np.ndarray]
    ) -> dict[str, DeviceArray]:
        """Return arrays on the device (see _upload), in one copy."""
        values = self._upload(np.concatenate(
            [array.ravel() for array in arrays.values()]))
        views, end = {}, 0
        for name, array in arrays.items():
            start, end = end, end + array.size
            view = values[start:end]
            views[name] = view if array.ndim == 1 \
                else view.reshape(array.shape)
        return views


def widest_peak(grid: NativeGrid) -> float:
    """
    Return the width (arcsec; see Peak) from which on the centres of the
    pixels of a grid sample a peak well enough.
    """
    return _WIDTHS[1] * min(map(abs, grid['spat_step'][:2]))


def draw_peaks(
        driver: Driver,
        dtype: np.dtype,
        grid: NativeGrid,
        point: PixelPoint,
        peaks: Sequence[Peak],
        volume: bool,
        outputs: dict[str, DeviceArray | None],
        draw: Callable[[NativeGrid, dict[str, DeviceArray | None]], None]
) -> None:
    """
    Draw a smooth component at a point of the pixels of a grid, with the
    means of the pixels around its narrow peaks.

    Parameters
    ----------
    driver : Driver
        The driver.
    dtype : np.dtype
        The floating type of the evaluation.
    grid : NativeGrid
        The grid.
    point : PixelPoint
        The point.
    peaks : Sequence of Peak
        The peaks of the component (see widest_peak).
    volume : bool
        Whether the component has a depth (see FieldsLayout).
    outputs : dict
        The outputs of the kernels, by name (see the native Outputs).
    draw : callable
        What adds the component to outputs on a grid, at the centres of
        its pixels: draw(grid, outputs).
    """
    deep = volume and grid['spat_step'][2] != 0
    areas = _areas(driver, dtype, grid, peaks, deep)
    opacity = outputs.get('opacity')
    written = {
        name: data for name, data in outputs.items()
        if data is not None and name not in ('opacity', 'opacity_ratios')}
    before = [
        {name: area.of(name, data).copy() for name, data in written.items()}
        for area in areas]
    draw(point.of(grid), outputs)
    for area, kept in zip(areas, before):
        drawn = {
            name: area.blank(name, data) for name, data in written.items()}
        draw(area.grid, outputs | drawn | dict(
            opacity=None if opacity is None else area.opacity(opacity)))
        # (the outputs on the voxels are those of its own voxels alone)
        rest = {
            name: data for name, data in kept.items()
            if name not in _VOXEL_OUTPUTS}
        if area.rest is not None and rest:
            draw(area.rest, dict.fromkeys(outputs) | rest | dict(
                opacity=None if opacity is None
                else area.rest_opacity(opacity),
                opacity_ratios=outputs.get('opacity_ratios')))
        for name, data in written.items():
            if name == 'fields':
                area.write_fields(data, drawn[name])
            else:
                area.add_means(name, data, kept[name], drawn[name])


class _Placed(NamedTuple):
    """
    A peak that is too narrow for a grid: its position there (in pixels
    and planes, whole at their centres), its width (in pixels), and
    whether it is compact (see Peak).
    """
    x: float
    y: float
    z: float
    width: float
    compact: bool


def _placed(grid: NativeGrid, peaks: Sequence[Peak]) -> list[_Placed]:
    """
    Return the peaks that are too narrow for the pixels of a grid (see
    _WIDTHS), and whose pixels reach it.
    """
    widest = widest_peak(grid)
    narrow = [peak for peak in peaks if peak.width < widest]
    if not narrow:
        return []
    nx, ny, _ = grid['spat_size']
    deep = grid['spat_step'][2] != 0
    xs, ys = grid_pixels(
        np.array([peak.x for peak in narrow]),
        np.array([peak.y for peak in narrow]), grid)
    placed = []
    for x, y, peak in zip(xs.tolist(), ys.tolist(), narrow):
        # (nor is one that is not a number)
        if not (-_REACH < x + 0.5 < nx + _REACH
                and -_REACH < y + 0.5 < ny + _REACH):
            continue
        z = float(planes_at(peak.depth, grid)) - grid['slab_zero'] \
            if deep else 0.0
        width = _WIDTHS[1] * peak.width / widest
        placed.append(_Placed(x, y, z, width, peak.compact))
    # (one of those that are the same, e.g. of traits of the same scale)
    return list(dict.fromkeys(placed))


def _areas(
        driver: Driver,
        dtype: np.dtype,
        grid: NativeGrid,
        peaks: Sequence[Peak],
        deep: bool
) -> list[PeakArea]:
    """
    Return the areas of the peaks that are too narrow for the pixels of
    a grid; deep for a component with a depth, on a grid with a depth
    axis. A pixel near several peaks is of the area of the nearest,
    whose grid crowds together at the others too.
    """
    placed = _placed(grid, peaks)
    areas = []
    for peak in placed:
        near = [
            other for other in placed
            if abs(other.x - peak.x) < _SIZE and abs(other.y - peak.y) < _SIZE]
        x, y, z, width, compact = np.array(near).T
        # How far the pixels are from each peak (the larger of the
        # distances along x and y), and the largest share by any
        corner = round(peak.x) - _REACH, round(peak.y) - _REACH
        apart_x = np.abs(_PIXELS + corner[0] - x[:, None])
        apart_y = np.abs(_PIXELS + corner[1] - y[:, None])
        distances = np.maximum(apart_x[:, None, :], apart_y[:, :, None])
        full, last = _WIDTHS
        shares = _smooth_step((last - width) / (last - full))[
            :, None, None] * _smooth_step(
                (_REACH + 0.5 - distances) / (_REACH + 0.5 - _FULL))
        own = distances.argmin(axis=0) == near.index(peak)
        nz = grid['spat_size'][2]
        planes = slice(0, nz) if deep else None
        if deep and compact.all():
            planes = slice(
                max(round(z.min()) - _REACH, 0),
                min(round(z.max()) + _REACH + 1, nz))
        if own.any() and (planes is None or planes.start < planes.stop):
            areas.append(PeakArea(
                driver, dtype, grid, corner, shares.max(axis=0) * own,
                np.stack([x, y, z]), width.min(), planes,
                bool(compact.all())))
    return areas


def _cubes(data: DeviceArray) -> DeviceArray:
    """Return a view of an output as cubes (an image has one plane)."""
    planes = data.shape[-3] if data.ndim > 2 else 1
    return data.reshape(-1, planes, *data.shape[-2:])


def _smooth_step(t: np.ndarray) -> np.ndarray:
    """Return a step from 0 at t = 0 to 1 at 1, without kinks."""
    t = np.minimum(np.maximum(t, 0), 1)
    return t * t * (3 - 2 * t)


def _points(
        peaks: np.ndarray,
        distances: np.ndarray,
        starts: tuple[int, ...],
        size: int,
        gauss: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return points that crowd together at peaks along some axes, each of
    a stretch of its pixel, from the cells that the peaks split the
    pixels into: at their edges, at the peaks, and at distances on both
    sides.

    Parameters
    ----------
    peaks : np.ndarray
        The positions of the peaks (in pixels), (axes, peaks).
    distances : np.ndarray
        The distances (in pixels).
    starts : tuple of int
        The first pixel along each axis.
    size : int
        The number of pixels.
    gauss : bool, optional
        Whether each cell has two points, those of Gauss-Legendre, or
        one, in its middle.

    Returns
    -------
    points, lengths : np.ndarray
        The points (in pixels) and the lengths of their stretches, both
        (axes, points).
    owners : np.ndarray
        Whether each is in each pixel, (axes, pixels, points).
    """
    axes = len(peaks)
    first = np.array(starts)[:, None] - 0.5
    around = peaks[:, :, None] + np.concatenate(
        [-distances, [0.0], distances])
    around = np.minimum(
        np.maximum(around.reshape(axes, -1), first), first + size)
    edges = np.sort(np.concatenate(
        [first + np.arange(size + 1), around], axis=1), axis=1)
    lengths = edges[:, 1:] - edges[:, :-1]
    points = edges[:, :-1] + lengths / 2
    pixels = first + 0.5 + np.arange(size)
    owners = np.rint(points)[:, None, :] == pixels[:, :, None]
    if gauss:
        points = points[:, :, None] + _GAUSS * lengths[:, :, None]
        points = points.reshape(axes, -1)
        lengths = lengths.repeat(2, axis=1) / 2
        owners = owners.repeat(2, axis=2)
    return points, lengths, owners
