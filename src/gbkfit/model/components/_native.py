"""
What the components evaluated by native kernels share (the disks, the
cones and the spheroids): the plans of their evaluation (NativePlan),
with their parameter values in one buffer (BufferedPlan, ParamBuffer)
and the maps of their extra outputs (see ExtraMaps); what they
evaluate of their light (light_setup); and the plan of a component made
of one (NativeComponentPlan).
"""

import abc
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from gbkfit.params import ParamValues
from ..geometries import systemic_velocity
from ._maps import ExtraMaps
from .peaks import Peak, draw_peaks
from .plan import (
    PIXEL_CENTRE, ComponentPlan, FieldsLayout, NativeGrid, PixelPoint,
    SceneTarget, native_arguments)
from .roles import Light
from .stage import ComponentState
from .tracers import LightSetup


class ParamBuffer:
    """
    Values in named groups of the given sizes, packed in one host buffer
    and its device copy, so that they are copied to the device at once.
    """

    def __init__(self, driver: Driver, dtype: np.dtype, sizes: dict[str, int]):
        self._driver = driver
        self._values = driver.mem_alloc_s(sum(sizes.values()), dtype)
        self._host, self._device = {}, {}
        start = 0
        for name, size in sizes.items():
            self._host[name] = self._values[0][start:start + size]
            self._device[name] = self._values[1][start:start + size]
            start += size

    def __contains__(self, name: str) -> bool:
        """Check whether it has a group."""
        return name in self._host

    def host(self, name: str) -> np.ndarray:
        """Return the host memory of a group."""
        return self._host[name]

    def device(self, name: str) -> DeviceArray:
        """Return the device memory of a group."""
        return self._device[name]

    def copy_to_device(self) -> None:
        """Copy all the values to the device."""
        self._driver.mem_copy_h2d(*self._values)


class NativePlan(abc.ABC):
    """
    The evaluation of a component by native kernels on a driver and
    dtype, which owns the memory it needs: what the plan of its
    component needs of it (see NativeComponentPlan).
    """

    @abc.abstractmethod
    def evaluate(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            lines: np.ndarray | None = None,
            rdata_scale: float = 1.0,
            image_scale: float = 1.0,
            state: ComponentState | None = None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        """
        Add the component to the outputs. grid has the grid of the
        native evaluation functions (see NativeGrid), with the point of
        each pixel where the component samples its light, if it does at
        points (see samples_points; without its weight), and outputs the
        arrays they add to (all optional): the cubes of opacity they
        read ('opacity') with their ratios ('opacity_ratios'), the
        'image' (whose light is times image_scale) or 'scube', the 3d
        density ('rdata', times rdata_scale) and density after the
        opacity ('ordata'), or instead of the light, the fields of the
        march, which they write ('fields', see fields_layout).
        density_key names the density map in the extra outputs
        (e.g. 'bdata' for light, 'odata' for dust; see ExtraMaps). lines
        has the offset, scale and flux of each emission line (an array
        of shape (nlines, 3); see the native GridArgs), if the plan has
        lines, and state the state of the component in the evaluation
        (see ComponentStage.state), if it has one.
        """

    @abc.abstractmethod
    def samples_points(self) -> bool:
        """
        Return whether it samples its light at the centres of the pixels
        (see ComponentPlan.samples_points).
        """

    @abc.abstractmethod
    def fields_layout(self) -> FieldsLayout:
        """
        Return how the component holds its fields for the march of
        radiative transfer (see the native FieldsArgs::fields).
        """


class BufferedPlan(NativePlan):
    """
    A NativePlan whose native description reads the parameter values of
    its component, and the offset, scale and flux of each emission line
    it adds to spectral cubes ('lines'), from one buffer (see
    ParamBuffer), written on the host and copied to the device at once.
    sizes has the number of values of each group of parameters, nlines
    the number of its lines (0 without them), and line_opacity whether
    it has line opacity (a field of each line in the march of radiative
    transfer).
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            sizes: dict[str, int],
            nlines: int,
            line_opacity: bool
    ):
        self._driver = driver
        self._dtype = dtype
        self._nlines = nlines
        self._line_opacity = line_opacity
        self._buffer = ParamBuffer(driver, dtype, sizes | dict(lines=3 * nlines))
        self._lines_h = self._buffer.host('lines').reshape(nlines, 3)
        self._lines_d = self._buffer.device('lines').reshape(nlines, 3) \
            if nlines else None
        self._backend = driver.native_class('Components', dtype)()
        self._grid_class = driver.native_class('Grid', dtype)
        self._outputs_class = driver.native_class('Outputs', dtype)

    def samples_points(self) -> bool:
        # The smooth components do; clouds override this
        return True

    @abc.abstractmethod
    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        """
        Return the peaks of its density on a grid, at the values of its
        parameters: those that the centres of the pixels do not sample
        well (see peaks.draw_peaks), and any wider ones (see
        peaks.widest_peak).
        """

    def fields_layout(self) -> FieldsLayout:
        # A volume fills the voxels with j, v, s and its line opacity: a
        # field of each line it evaluates
        nk = self._fields_lines()
        return FieldsLayout(layer=False, nslots=3 + nk, line_opacity=nk > 0)

    def _fields_lines(self) -> int:
        """
        Return the number of fields of its line opacity: one for each
        line it evaluates, if it has line opacity.
        """
        return self._nlines if self._line_opacity else 0

    def _write_lines(self, lines: np.ndarray | None) -> None:
        """
        Write the values of its lines into the host memory, if given
        (an array of shape (nlines, 3)).
        """
        if lines is not None:
            self._lines_h[:] = lines

    def _evaluate_native(
            self,
            evaluate: Callable[[Any, Any], None],
            grid: NativeGrid,
            point: PixelPoint,
            peaks: Sequence[Peak],
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            rdata_scale: float,
            image_scale: float,
            *,
            velocity: bool,
            dispersion: bool
    ) -> None:
        """
        Evaluate the component (see evaluate), and the pixels around its
        peaks, if it samples its light at points (see peaks): call
        evaluate with the native grid and outputs (the outputs, the
        device memory of its lines and the scales; see the native Grid
        and Outputs), with the maps of its extra outputs if they are
        wanted (see ExtraMaps), which then go to out_extra: its density,
        and its velocity and dispersion if it has them (velocity and
        dispersion) and the evaluation sees them: on a spectral axis, of
        its lines (an image, without lines, sees none, see LightSetup).
        """
        maps = None
        if out_extra is not None:
            kinematics = self._lines_d is not None
            maps = ExtraMaps(
                self._driver, self._dtype, grid, density=True,
                velocity=velocity and kinematics,
                dispersion=dispersion and kinematics,
                opacity=outputs.get('opacity') is not None)
            outputs = outputs | maps.native()

        def draw(
                grid: NativeGrid, outputs: dict[str, DeviceArray | None]
        ) -> None:
            evaluate(
                self._grid_class(**native_arguments(grid)),
                self._outputs_class(
                    **outputs, lines=self._lines_d, rdata_scale=rdata_scale,
                    image_scale=image_scale))

        if self.samples_points():
            # The light at the centre of a pixel is far from its mean
            # where it has a sharp peak: those pixels are drawn again
            draw_peaks(
                self._driver, self._dtype, grid, point, peaks,
                not self.fields_layout().layer, outputs, draw)
        else:
            draw(grid, outputs)
        if maps is not None:
            maps.collect(out_extra, density_key)


def light_setup(
        light: Light | None,
        target: SceneTarget,
        emits: bool,
        redshift: float,
        opacity_lines: Sequence[int] = ()
) -> LightSetup:
    """
    Return what the plan of a component evaluates of its light, as the
    scene asks (see SceneTarget and View.setup): nothing if it does not
    emit (e.g. the opacity of its dust alone).
    """
    if not emits:
        return LightSetup()
    return target.view.setup(
        light, target.spectral, target.data_unit, redshift, opacity_lines)


class NativeComponentPlan(ComponentPlan):
    """
    The evaluation of a component made of one disk, cone or spheroid:
    its plan (see NativePlan), which adds its light to the outputs,
    dimmed by the opacity with the given ratios (see Component.plan), or
    its optical depth to a cube of opacity. Its light is that of its
    lines (where each is on the spectral axis at its systemic velocity),
    or in an image, that of its band, of their fluxes (see LightSetup).
    With line opacity and a unit, the fields of the opacity of each line
    are times its scale to brightness temperature, as its coefficients
    are 1/S in 1/K.
    """

    def __init__(
            self,
            driver: Driver,
            plan: NativePlan,
            light: LightSetup,
            opacity_ratios: np.ndarray | None = None
    ):
        self._driver = driver
        self._plan = plan
        self._light = light
        # The ratios of its rows follow the systemic velocities: their
        # host array changes in place at each evaluation,
        # see opacity_cubes
        self._opacity_ratios_h = opacity_ratios
        self._opacity_ratios = None
        if opacity_ratios is not None:
            self._opacity_ratios = driver.mem_copy_h2d(opacity_ratios)

    def line_values(self, params: ParamValues) -> np.ndarray:
        return self._light.line_values(params)

    def samples_points(self) -> bool:
        return self._plan.samples_points()

    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        # The flux of each line, or of the image, times the weight
        lines = None
        if self._light.lines is not None:
            lines = self.line_values(params) * (1, 1, point.weight)
        odata = outputs.get('odata')
        if odata is not None:
            self._driver.mem_copy_h2d(
                self._opacity_ratios_h, self._opacity_ratios)
        plan_outputs = dict(
            image=outputs.get('image'),
            scube=outputs.get('scube'),
            rdata=outputs.get('bdata'),
            opacity=odata,
            opacity_ratios=self._opacity_ratios if odata is not None
            else None,
            ordata=outputs.get('obdata'))
        self._plan.evaluate(
            params, grid, plan_outputs, out_extra, 'bdata', lines,
            image_scale=self._image_scale(params) * point.weight, state=state,
            point=point)

    def fields_layout(self) -> FieldsLayout:
        return self._plan.fields_layout()

    def evaluate_fields(
            self,
            params: ParamValues,
            grid: NativeGrid,
            fields: DeviceArray,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        self._driver.mem_fill(fields, 0)
        self._plan.evaluate(
            params, grid, dict(fields=fields), out_extra, 'bdata',
            state=state, point=point)
        if self._light.opacity_scales is not None:
            # The fields of line opacity follow those of the light, its
            # velocity and its dispersion: one for each line
            scales = self._light.opacity_scales(systemic_velocity(params))
            for row, scale in enumerate(scales):
                slot = fields[3 + row]
                self._driver.math_mul(slot, slot.dtype.type(scale), out=slot)

    def evaluate_opacity(
            self,
            params: ParamValues,
            grid: NativeGrid,
            odata: DeviceArray,
            scale: float,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        """
        Add its optical depth times scale to a cube of opacity
        (see Absorbing): the density of the component is its optical
        depth.
        """
        self._plan.evaluate(
            params, grid, dict(rdata=odata), out_extra, 'odata',
            rdata_scale=scale, state=state, point=point)

    def _image_scale(self, params: ParamValues) -> float:
        """
        Return the flux of the light of an image: the sum of the fluxes
        of its rows (see Fluxes; of its band, or of the lines of an
        image of lines); 1 in a spectral cube, whose lines have theirs.
        """
        if self._light.lines is not None:
            return 1.0
        return float(np.sum(self._light.fluxes(params)))
