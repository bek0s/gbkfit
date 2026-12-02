"""
What the components evaluated by native kernels share (the disks, the
cones and the spheroids): the plans of their evaluation (NativePlan),
with their parameter values in one buffer (ParamBuffer) and the maps
of their extra outputs (evaluate_native, see ExtraMaps); what they
evaluate of their light (light_pdescs, light_setup); and the plan of a
component made of one (NativeComponentPlan).
"""

import abc
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Grid
from gbkfit.params import ParamDesc, ParamValues
from ._common import systemic_velocity
from ._maps import ExtraMaps
from ._units import DataUnit
from .base import ComponentPlan, ComponentState, FieldsLayout, NativeGrid
from .roles import Light
from .tracers import LightSetup, View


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

    def host(self, name: str) -> np.ndarray:
        """Return the host memory of a group."""
        return self._host[name]

    def device(self, name: str) -> DeviceArray:
        """Return the device memory of a group."""
        return self._device[name]

    def copy_to_device(self) -> None:
        """Copy all the values to the device."""
        self._driver.mem_copy_h2d(*self._values)


def evaluate_native(
        evaluate: Callable[[dict[str, Any]], None],
        driver: Driver,
        dtype: np.dtype,
        grid: NativeGrid,
        outputs: dict[str, DeviceArray | None],
        out_extra: dict[str, Any] | None,
        density_key: str,
        lines: DeviceArray | None,
        rdata_scale: float,
        image_scale: float,
        *,
        velocity: bool,
        dispersion: bool
) -> None:
    """
    Evaluate a component natively (see NativePlan.evaluate): call
    evaluate with the keyword arguments of its native evaluation
    function (the grid, the outputs, the device memory of its lines and
    the scales), with the maps of its extra outputs if they are wanted
    (see ExtraMaps), which then go to out_extra: its density, and its
    velocity and dispersion if it has them (velocity and dispersion) and
    the evaluation sees them: on a spectral axis, of its lines (an
    image, without lines, sees none, see LightSetup).
    """
    maps = None
    if out_extra is not None:
        kinematics = lines is not None
        maps = ExtraMaps(
            driver, dtype, grid, density=True,
            velocity=velocity and kinematics,
            dispersion=dispersion and kinematics,
            opacity=outputs.get('opacity') is not None)
    evaluate(
        grid | outputs | (maps.native() if maps is not None else {})
        | dict(lines=lines, rdata_scale=rdata_scale, image_scale=image_scale))
    if maps is not None:
        maps.collect(out_extra, density_key)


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
            state: ComponentState | None = None
    ) -> None:
        """
        Add the component to the outputs. grid has the grid of the
        native evaluation functions (see NativeGrid), and outputs the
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
        pass

    @abc.abstractmethod
    def fields_layout(self) -> FieldsLayout:
        """
        Return how the component holds its fields for the march of
        radiative transfer (see the native FieldsArgs::fields).
        """
        pass


def light_pdescs(
        pdescs: dict[str, ParamDesc], light: Light | None
) -> dict[str, ParamDesc]:
    """
    Return the parameters of the light of a component (the flux ratios
    of its lines or bands, see Light), if it emits, which must have
    other names than its parameters (pdescs). Raise ValueError if they
    do not.
    """
    if light is None:
        return {}
    spectrum = light.spectrum()
    if repeated := sorted(set(spectrum.pdescs()) & set(pdescs)):
        raise ValueError(
            f"the parameters of the {spectrum.option} have the names of "
            f"other parameters: {repeated}; rename the {spectrum.option}")
    return spectrum.pdescs()


def light_setup(
        light: Light | None,
        view: View,
        spectral: Grid,
        emits: bool,
        data_unit: DataUnit | None,
        redshift: float,
        opacity_lines: Sequence[int] = ()
) -> LightSetup:
    """
    Return what the plan of a component evaluates of its light, seen in
    the view (see View.setup): nothing if it does not emit (e.g. the
    opacity of its dust alone).
    """
    if not emits:
        return LightSetup()
    return view.setup(light, spectral, data_unit, redshift, opacity_lines)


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
        self._fluxes = light.fluxes
        self._opacity_scales = light.opacity_scales
        # (the ratios of its rows follow the systemic velocities: their
        # host array changes in place at each evaluation,
        # see opacity_cubes)
        self._opacity_ratios_h = opacity_ratios
        self._opacity_ratios = None
        if opacity_ratios is not None:
            self._opacity_ratios = driver.mem_copy_h2d(opacity_ratios)
        # The offset, scale and flux of each line (set at each
        # evaluation)
        self._lines = light.lines
        self._rows = None if self._lines is None \
            else np.zeros((len(self._lines), 3))

    def line_values(self, params: ParamValues) -> np.ndarray:
        if self._lines is None:
            return np.array([[0.0, 0.0, self._image_scale(params)]])
        self._rows[:, :2] = self._lines(systemic_velocity(params))
        self._rows[:, 2] = self._fluxes(params)
        return self._rows

    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None
    ) -> None:
        lines = self.line_values(params) if self._lines is not None \
            else None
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
            image_scale=self._image_scale(params), state=state)

    def fields_layout(self) -> FieldsLayout:
        return self._plan.fields_layout()

    def evaluate_fields(
            self,
            params: ParamValues,
            grid: NativeGrid,
            fields: DeviceArray,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None
    ) -> None:
        self._driver.mem_fill(fields, 0)
        self._plan.evaluate(
            params, grid, dict(fields=fields), out_extra, 'bdata',
            state=state)
        if self._opacity_scales is not None:
            # (the fields of line opacity follow those of the light, its
            # velocity and its dispersion: one for each line)
            scales = self._opacity_scales(systemic_velocity(params))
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
            state: ComponentState | None
    ) -> None:
        """
        Add its optical depth times scale to a cube of opacity
        (see Absorbing): the density of the component is its optical
        depth.
        """
        self._plan.evaluate(
            params, grid, dict(rdata=odata), out_extra, 'odata',
            rdata_scale=scale, state=state)

    def _image_scale(self, params: ParamValues) -> float:
        """
        Return the flux of the light of an image: the sum of the fluxes
        of its rows (see Fluxes; of its band, or of the lines of an
        image of lines); 1 in a spectral cube, whose lines have theirs.
        """
        if self._lines is not None:
            return 1.0
        return float(np.sum(self._fluxes(params)))
