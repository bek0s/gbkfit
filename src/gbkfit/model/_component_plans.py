"""
The plans of the components of a galaxy on the grid of an observation,
which the evaluations of the galaxy share (see GalaxyPlan and
TransferPlan): the plans of the components it evaluates, the cubes of
opacity of its absorbers, and the parameters of each component.
"""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Grid, GridData
from gbkfit.params import ParamValues
from .components.base import Bounded
from .components.plan import (
    Absorbing, DepthAxis, NativeGrid, OpacityCubes, PixelPoint, SceneTarget,
    Truncated)
from .components.stage import ComponentState
from .extras import Extras

if TYPE_CHECKING:
    from .galaxy import Galaxy


_log = logging.getLogger(__name__)

# The voxels whose light the resolution of the light checks: those with
# at least this share of the light of the brightest voxel of their
# component (see ComponentPlans.light_resolution)
_BRIGHT = 0.05

# Where the grid of the extra outputs of the components is
# (see ComponentPlans.extra)
_ON_THE_GRID = (
    "On the pixels of the observation (finer by its option oversampling), "
    "along the line of sight if it has a depth axis (z = 0 at the plane of "
    "the galaxy, away from the viewer), or else in an image.")

# The axes of the parts of the velocity as a vector (see vxdata), and
# what they are
_VECTOR_AXES = dict(
    x="the x axis of the grid",
    y="the y axis of the grid",
    z="the line of sight (away from the viewer)")
_VECTOR_DESCRIPTION = (
    "The part along {axis} of the velocity of {whose} in each voxel, as a "
    "vector (km/s; the mean weighted by {weight} there; without the "
    "systemic velocity, which vdata has: along the line of sight, vzdata "
    "is vdata less it).")

# The units of the extra outputs: of velocities, and of none
_KM_S = astropy.units.km / astropy.units.s
_DIMENSIONLESS = astropy.units.dimensionless_unscaled

# The titles, the descriptions and the units (None for the light, whose
# unit the plans do not know) of the extra outputs of each component, by
# name, and of their totals over the components of a galaxy
# (see ComponentPlans.add_extras)
_COMPONENT_EXTRAS = dict(
    bdata=(
        "Brightness",
        "The light that the component emits in each voxel, before any "
        "opacity.", None),
    odata=(
        "Optical depth of dust at V",
        "The optical depth at V of the dust of the component in each "
        "voxel.", _DIMENSIONLESS),
    vdata=(
        "Velocity",
        "The line-of-sight velocity of the component in each voxel (km/s; "
        "the mean weighted by its density there).", _KM_S),
    ddata=(
        "Velocity dispersion",
        "The velocity dispersion of the component in each voxel (km/s; "
        "the mean weighted by its density there).", _KM_S),
    obdata=(
        "Dimmed brightness",
        "The light of the component in each voxel after the opacity that "
        "dims it there.", None)) | {
    f'v{axis}data': (
        f"Velocity along {axis}", _VECTOR_DESCRIPTION.format(
            axis=desc, whose="the component", weight="its density"), _KM_S)
    for axis, desc in _VECTOR_AXES.items()}
_TOTAL_EXTRAS = dict(
    total_bdata=(
        "Total brightness",
        "The light that the components of the galaxy emit in each voxel, "
        "before any opacity.", None),
    total_obdata=(
        "Total dimmed brightness",
        "The light of the components of the galaxy in each voxel after the "
        "opacity that dims it there.", None),
    total_odata=(
        "Total optical depth of dust at V",
        "The optical depth at V of the dust of the components of the galaxy "
        "in each voxel.", _DIMENSIONLESS)) | {
    f'total_v{axis}data': (
        f"Total velocity along {axis}", _VECTOR_DESCRIPTION.format(
            axis=desc, whose="the components of the galaxy",
            weight="their brightness"), _KM_S)
    for axis, desc in _VECTOR_AXES.items()}


def galaxy_extra_fields(ncomponents: int) -> int:
    """
    Return the most fields on the grid (on its depth axis, if it has
    one) that the extra outputs of a galaxy of the given number of
    components that it draws hold (see ComponentPlans.add_extras): one
    of each kind for each component, and for several, one of each total.

    Parameters
    ----------
    ncomponents : int
        The number of the components that it draws.

    Returns
    -------
    int
        The number of fields.
    """
    totals = len(_TOTAL_EXTRAS) if ncomponents > 1 else 0
    return ncomponents * len(_COMPONENT_EXTRAS) + totals


def _total_vector(extras: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """
    Return the velocity as a vector of the given extra outputs of
    components that move (vxdata ...), the mean weighted by their
    brightness (bdata); NaN where none has any.
    """
    weights = [np.abs(extra['bdata']) for extra in extras]
    weight = sum(weights)
    total = {}
    for axis in _VECTOR_AXES:
        weighted = sum(
            np.where(w > 0, w * extra[f'v{axis}data'], 0)
            for w, extra in zip(weights, extras))
        total[f'v{axis}data'] = np.divide(
            weighted, weight, out=np.full_like(weight, np.nan),
            where=weight > 0)
    return total


class ComponentPlans:
    """
    The plans of the components of a galaxy on the grid of an
    observation: the x and y axes of its data, and a depth axis along
    the line of sight (or none: the plane of the sky), with the spectral
    axis of its data (or that of an image). It plans the given emitters,
    whose light is evaluated, and the components with dust (the
    absorbers: all of them, since they absorb whatever the observation
    sees; the line opacity of an emitter is that of its own lines,
    see LineOpacity). Each component has its parameters, and those that
    its galaxy gives it (see GalaxyStage).

    The absorbers add the optical depth of each voxel to the cubes of
    opacity, as the given OpacityCubes hold the dust
    (see opacity_cubes).

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy: its components, and its redshift, which places the
        lines of the emitters (see Component.plan).
    target : SceneTarget
        What the scene asks of it: the driver, the grids, the floating
        type, the lines or the band, and the unit of the data, which the
        light of the emitters takes (see Component.plan).
    depth : DepthAxis, optional
        The depth axis, if any.
    emitters : Sequence of int
        The indices of the components whose light is evaluated.
    cubes : OpacityCubes
        How the cubes of opacity hold the dust of the absorbers, and
        that of other galaxies, which dims the light of the emitters
        (see opacity_cubes).

    Attributes
    ----------
    driver : Driver
        The driver.
    dtype : np.dtype
        The floating type.
    native_grid : NativeGrid
        The grid of the native evaluation functions.
    emitters : tuple of int
        The indices of the emitters.
    absorbers : tuple of int
        The indices of the absorbers.
    plans : dict of int to ComponentPlan
        The plan of each emitter and absorber, by index.
    ratios : dict of int to np.ndarray
        For each emitter, the ratios of the cubes of opacity at the
        wavelength of each of its lines or its band (an array of shape
        (nrows, ncubes)), or None without dust.
    ncubes : int
        The number of cubes of opacity (0 without dust).

    Raises
    ------
    ValueError
        If the light of an emitter has a unit that cannot become that of
        the data (see Component.plan), or there is no depth axis and
        components have opacity (a scene with opacity has one,
        see Scene.evaluation).
    TypeError
        If a component whose opacity dims the light of the others has a
        plan that evaluates no opacity (see Absorbing).
    """

    def __init__(
            self,
            galaxy: Galaxy,
            target: SceneTarget,
            depth: DepthAxis | None,
            emitters: Sequence[int],
            cubes: OpacityCubes
    ):
        components = galaxy.components()
        driver, grid, spectral = target.driver, target.spatial, target.spectral
        redshift = galaxy.redshift()
        absorbers = tuple(cubes.deposits)
        if absorbers and depth is None:
            raise ValueError(
                "components with opacity need a grid with a depth axis")
        self._galaxy = galaxy
        self._grid = grid
        self._spectral = spectral
        self._depth = depth
        self.driver = driver
        self.dtype = target.dtype
        self.native_grid = native_grid(
            driver, target.dtype, grid, spectral, depth)
        # Where the voxels of the extra outputs are among the planes
        self._voxels = slice(None) if depth is None else depth.voxels()
        self.emitters = tuple(emitters)
        self.absorbers = absorbers
        self.ratios = cubes.ratios
        self.ncubes = cubes.ncubes
        self._deposits = cubes.deposits
        # The plans of the emitters, and of the absorbers that do not
        # emit here
        self.plans = {}
        for i in emitters:
            try:
                self.plans[i] = components[i].plan(
                    target, True, self.ratios[i], redshift, galaxy.turn())
            except ValueError as e:
                raise ValueError(f"{components[i].label(i)}: {e}") from e
        self.plans |= {
            i: components[i].plan(
                target, False, None, redshift, galaxy.turn())
            for i in absorbers if i not in self.plans}
        # And those of the absorbers again, as what they are
        self._absorbing: dict[int, Absorbing] = {}
        for i in absorbers:
            if not isinstance(plan := self.plans[i], Absorbing):
                raise TypeError(
                    f"{components[i].label(i)}: its opacity dims the light "
                    f"of the others, but its plan evaluates no opacity "
                    f"(see Absorbing)")
            self._absorbing[i] = plan

    def params(self, params: ParamValues) -> dict[int, ParamValues]:
        """
        Return the values of the parameters of each component it
        evaluates (by its own names), by index, from those of the
        galaxy (see Galaxy.seen_values).
        """
        return {
            i: self._galaxy.seen_values(i, params)
            for i in sorted(self.plans)}

    def evaluate_opacity(
            self,
            params: dict[int, ParamValues],
            states: dict[int, ComponentState],
            grid: NativeGrid,
            point: PixelPoint,
            odata: DeviceArray,
            extras: dict[int, dict[str, Any]] | None
    ) -> None:
        """
        Add the optical depth of each voxel of the grid of the absorbers
        to the cubes of opacity odata (of shape (ncubes, nz, ny, nx)),
        at a point of the pixels, each with the parameters of its index
        in params and what its galaxy gives it, its state, if any (see
        GalaxyState). With extras, the extra outputs of each absorber go
        to extras[index].
        """
        for i in self.absorbers:
            cube, scale = self._deposits[i]
            extra = {} if extras is not None else None
            self._absorbing[i].evaluate_opacity(
                params[i], grid, odata[cube], float(scale[0]), extra,
                states.get(i), point)
            if extras is not None:
                extras.setdefault(i, {}).update(extra)

    def warn_light(
            self,
            params: dict[int, ParamValues],
            states: dict[int, ComponentState]
    ) -> None:
        """
        Log a warning for each component it evaluates, with the
        parameters of each by index (see params) and the states of
        those that have one (see GalaxyStage.evaluate), whose extent
        cuts more than 1% of its light on a grid with a depth axis
        (see Bounded.extent_cut), or whose light is not as deep as the
        voxels of that (see Bounded.light_depth), and where an option of
        a component shapes it rather than holds it (see Truncated).
        """
        components = self._galaxy.components()
        for i, plan in self.plans.items():
            component = components[i]
            label = components[i].label(i)
            if self._depth is not None and isinstance(component, Bounded):
                cut = component.extent_cut(params[i])
                if cut is not None:
                    _log.warning(
                        f"{label}: its {cut.option} cuts {cut.share:.1%} of "
                        f"its light: {cut.option} shapes it; raise it")
                # (one that is turned is only looked at)
                deep = component.light_depth(params[i]) \
                    if self._galaxy.turn() is None else None
                if deep is not None and deep < self._depth.step:
                    _log.warning(
                        f"{label}: the voxels do not resolve its light "
                        f"along the line of sight, {deep:.2g} arcsec deep; "
                        f"lower the step of the depth axis (the option "
                        f"depth: {{step: ...}} of the observation) from "
                        f"{self._depth.step:g} to that or less")
            if isinstance(plan, Truncated):
                plan.warn_truncation(params[i], states.get(i), label)

    def light_resolution(
            self,
            values: dict[int, ParamValues],
            extras: dict[int, dict[str, Any]],
            smoothing: float
    ) -> float:
        """
        Return how finely the depth axis resolves the velocity of the
        light of the emitters, with the values of their parameters and
        their extra outputs (extras, by index: the light, velocity and
        dispersion of each voxel, 'bdata', 'vdata' and 'ddata'): the
        largest change of the velocity between adjacent voxels along a
        line of sight, where both are bright (see _BRIGHT), over the
        width of the lines there, that of their dispersion (the smaller
        of the two) and the given spectral smoothing of the instrument
        (km/s) in quadrature, on the spectral axis
        (see ComponentPlan.line_values; the widest scale of the lines of
        each emitter). Lines of no width are left out; 0 without
        adjacent bright voxels (e.g. without a depth axis).
        """
        worst = 0.0
        for i in self.emitters:
            extra = extras.get(i, {})
            if 'vdata' not in extra or 'ddata' not in extra:
                continue
            j, v, s = (
                extra[key][self._voxels]
                for key in ('bdata', 'vdata', 'ddata'))
            j = np.abs(j)
            scale = np.abs(self.plans[i].line_values(values[i])[:, 1]).max()
            bright = j >= _BRIGHT * j.max(initial=0)
            with np.errstate(divide='ignore', invalid='ignore'):
                width = np.hypot(
                    scale * np.minimum(s[1:], s[:-1]), smoothing)
                ratio = scale * np.abs(v[1:] - v[:-1]) / width
            ratio = ratio[bright[1:] & bright[:-1] & (width > 0)]
            worst = max(worst, float(ratio.max(initial=0)))
        return worst

    def add_extras(
            self,
            out_extra: Extras,
            extras: dict[int, dict[str, Any]],
            totals: dict[str, np.ndarray],
            depth_zero: float | None = None
    ) -> None:
        """
        Add the extra outputs of each component (extras, by index: e.g.
        'bdata', see _COMPONENT_EXTRAS) to out_extra, with the id
        'component': its name, or its position if it has none
        (e.g. 'component0'); and their totals over several components
        ('total_*', see _TOTAL_EXTRAS; the total of one would be its own
        output): the given ones (of the light of several emitters), the
        optical depth at V of the absorbers ('total_odata') and the
        velocity as a vector of the emitters that move, weighted by
        their brightness ('total_vxdata' ...); with the given position
        of the first voxel of the depth axis, if not that of the axis
        (see extra).
        """
        components = self._galaxy.components()
        for index, extra in extras.items():
            label = components[index].label(index)
            for key, value in extra.items():
                title, description, unit = _COMPONENT_EXTRAS[key]
                out_extra.add(
                    key, self.extra(value, depth_zero, unit), title,
                    f"{description} {_ON_THE_GRID}", component=label)
        if len(self.absorbers) > 1:
            totals = dict(odata=sum(
                extras[i]['odata'] for i in self.absorbers)) | totals
        movers = [
            extra for extra in extras.values()
            if 'vxdata' in extra and 'bdata' in extra]
        if len(movers) > 1:
            totals = totals | _total_vector(movers)
        for name, total in totals.items():
            title, description, unit = _TOTAL_EXTRAS[f'total_{name}']
            out_extra.add(
                f'total_{name}', self.extra(total, depth_zero, unit), title,
                f"{description} {_ON_THE_GRID}")

    def extra(
            self,
            data: np.ndarray,
            depth_zero: float | None = None,
            unit: gbkfit.units.AnyUnit | None = None
    ) -> GridData:
        """
        Return an extra output on the grid: an image without a depth
        axis, a cube with one (along the line of sight, from z = 0 at
        the plane of the galaxy), whose first voxel is at the given
        position (arcsec; by default, that of the depth axis; it differs
        for the galaxies that a march evaluates together,
        see TransferPlan).
        """
        grid = self._grid
        if self._depth is None:
            return GridData(
                data.reshape(data.shape[-2:]), grid.coords, None, unit)
        depth = self._depth
        zero = depth.zero if depth_zero is None else depth_zero
        coords = grid.coords._replace(
            step=tuple(grid.coords.step) + (depth.step,),
            rpix=tuple(grid.coords.rpix) + (-zero / depth.step,),
            rval=tuple(grid.coords.rval) + (0.0,), spectral=None)
        return GridData(data[self._voxels], coords, None, unit)

    def output_extra(
            self, data: np.ndarray, unit: gbkfit.units.AnyUnit | None = None
    ) -> GridData:
        """
        Return an extra output of the shape of the output on the grid:
        an image (2d data), or a cube along the spectral axis (3d data).
        """
        coords = self._grid.coords
        if data.ndim == 2:
            return GridData(data, coords, None, unit)
        spectral = self._spectral.coords
        return GridData(data, coords._replace(
            step=tuple(coords.step) + tuple(spectral.step),
            rpix=tuple(coords.rpix) + tuple(spectral.rpix),
            rval=tuple(coords.rval) + tuple(spectral.rval),
            spectral=spectral.spectral), 2, unit)


def native_grid(
        driver: Driver,
        dtype: np.dtype,
        grid: Grid,
        spectral: Grid,
        depth: DepthAxis | None
) -> NativeGrid:
    """
    Return the grid of the native evaluation functions: the x and y axes
    of the grid, the depth axis (size 1 and step 0 without one) and the
    spectral axis; the planes of a depth axis that goes on beyond its
    voxels are on the driver too, in the given floating type.
    """
    if depth is None:
        depth = DepthAxis(1, 0, 0)
    native = NativeGrid(
        spat_size=tuple(grid.size[:2]) + (depth.nplanes(),),
        spat_step=tuple(grid.coords.step[:2]) + (depth.step,),
        spat_zero=tuple(grid.zero()[:2]) + (depth.zero,),
        spat_rota=grid.coords.rota,
        slab_zero=0,
        spec_size=spectral.size[0],
        spec_step=spectral.coords.step[0],
        spec_zero=spectral.zero()[0])
    if depth.ends:
        planes = depth.planes()
        native |= dict(
            points_z=driver.mem_copy_h2d(planes.positions.astype(dtype)),
            depths=driver.mem_copy_h2d(planes.lengths.astype(dtype)),
            planes=planes)
    return native
