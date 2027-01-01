"""
Point components: unresolved components (e.g. a nucleus), evaluated on
the host (see PointPlan).
"""

import abc
from collections.abc import Sequence
from typing import Any

import astropy.units
import numpy as np

from gbkfit.config import TypedParser, TypedSerializable, check_options
from gbkfit.driver import DeviceArray, Driver
from gbkfit.params import ParamScalarDesc, ParamValues
from ..geometries import Turn, geometry_pdesc
from ..linearity import Additive, Orbits
from ._host import grid_pixels, line_spectra, line_window, optical_depths
from ._maps import host_maps
from .base import Component, ComponentPart, FrameParams, dump_name
from .lines import Band, Line
from .plan import (
    PIXEL_CENTRE, ComponentPlan, FieldsLayout, NativeGrid, PixelPoint,
    SceneTarget)
from .roles import ContinuumRole, Light, LineRole, light_pdescs, role_options
from .stage import ComponentState
from .tracers import LightSetup


__all__ = [
    'ContinuumPoint',
    'GaussKinematics',
    'LinePoint',
    'Point',
    'PointKinematics',
    'point_kinematics_parser'
]


class PointKinematics(TypedSerializable):
    """
    The kinematics of a point component: the distribution of the
    velocities of its light along the line of sight, which a spectral
    axis sees (its lines, or with the tracer losvd, the velocities of
    its stars; see tracers).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())


class GaussKinematics(PointKinematics):
    """
    A Gaussian distribution of velocities, of the systemic velocity of
    the point (vsys) and the dispersion disp: e.g. the stars of a
    nuclear star cluster, or the broad lines of an active nucleus.
    """

    @staticmethod
    def type() -> str:
        return 'gauss'

    @staticmethod
    def type_title() -> str:
        return 'Gaussian'

    def __init__(self):
        check_options(GaussKinematics.__init__, locals())


point_kinematics_parser = TypedParser(PointKinematics, [
    GaussKinematics], family='point_kinematics',
    family_title='Point kinematics')


def _point_pdescs(
        moves: bool,
        depth: bool,
        flux_unit: astropy.units.UnitBase | None
) -> dict[str, ParamScalarDesc]:
    """
    Return the parameters of a point component: its position (xpos,
    ypos, and depth if it has one) and flux (of the given unit, if
    known), and for one that moves (has kinematics) its systemic
    velocity and dispersion.
    """
    others = dict(
        depth=ParamScalarDesc(
            title='Depth',
            desc="the distance behind the plane of the sky through the "
                 "centre of the galaxy", unit='arcsec', default=0),
        flux=ParamScalarDesc(
            title='Flux',
            desc="the flux of the point (of its first line or band)",
            unit=flux_unit, default=1),
        disp=ParamScalarDesc(
            title='Velocity dispersion',
            desc="the dispersion of its velocities along the line of "
                 "sight", min=0,
            unit='km/s', default=20))
    names = ('xpos', 'ypos') + (('depth',) if depth else ()) + ('flux',) \
        + (('vsys', 'disp') if moves else ())
    return {
        name: others[name] if name in others else geometry_pdesc(name)
        for name in names}


def _pixels(
        params: dict[str, float], grid: NativeGrid
) -> list[tuple[int, int, float]]:
    """
    Return the four pixels (x and y indices) around the position of a
    point on the sky, and the share of its light of each (bilinear);
    those outside the grid are left out.
    """
    px, py = grid_pixels(params['xpos'], params['ypos'], grid)
    x0, y0 = int(np.floor(px)), int(np.floor(py))
    fx, fy = px - x0, py - y0
    size_x, size_y = grid['spat_size'][:2]
    pixels = []
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            if 0 <= x0 + dx < size_x and 0 <= y0 + dy < size_y \
                    and wx * wy > 0:
                pixels.append((x0 + dx, y0 + dy, wx * wy))
    return pixels


class PointPlan(ComponentPlan):
    """
    The evaluation of a point component (e.g. an unresolved nucleus):
    its flux at its position on the sky, shared by the four pixels
    around it (bilinearly), as surface brightness (per unit area, as the
    disks), in the image, or in the spectral cube as its emission lines
    (see Lines), each a Gaussian of its dispersion, of which each
    channel gets its mean over the channel (as the disks do). On a grid
    with a depth axis, the opacity in front of its depth (its parameter
    'depth' if depth, or 0: the plane of the sky through the centre of
    its galaxy) dims it, with its opacity_ratios (see Component.plan).
    Its light is that of the given setup (see LightSetup): of its lines
    on a spectral axis (where each is at its systemic velocity), or in
    an image, of its band. Its extra outputs are those of the disks
    (see HostMaps).
    """

    def __init__(
            self,
            driver: Driver,
            dtype: np.dtype,
            depth: bool,
            opacity_ratios: np.ndarray | None,
            light: LightSetup,
            turn: Turn | None
    ):
        self._driver = driver
        self._dtype = np.dtype(dtype)
        self._depth = depth
        self._opacity_ratios = opacity_ratios
        self._light = light
        self._turn = turn
        # Whether it is seen on a spectral axis, at the velocities of
        # its lines (an image sees it still)
        self._spectral = light.lines is not None

    def line_values(self, params: ParamValues) -> np.ndarray:
        return self._light.line_values(params)

    def samples_points(self) -> bool:
        # Its flux is in the pixels around it
        return False

    def _spectrum(
            self,
            params: dict[str, float],
            grid: NativeGrid,
            transmission: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Return the spectrum of the point, per unit flux, with the
        fraction of the light of each line that the opacity lets through
        (transmission), if any.
        """
        offsets, scales, fluxes = self.line_values(params).T
        if transmission is not None:
            fluxes = fluxes * transmission
        sigmas = scales * abs(params['disp'])
        light, channels = line_spectra(
            offsets + scales * params['vsys'], sigmas,
            line_window(sigmas, grid), grid)
        kept = channels >= 0
        return np.bincount(
            channels[kept], (fluxes[:, None] * light)[kept],
            minlength=grid['spec_size'])

    def _placed(self, params: ParamValues) -> tuple[ParamValues, float]:
        """
        Return the values of its parameters with its position on the
        sky, and its depth, after the turn of its galaxy, if any. Its
        galaxy has turned its position but for its depth.
        """
        depth = params['depth'] if self._depth else 0.0
        if self._turn is None or not depth:
            return params, depth
        x, y, depth = self._turn.vectors(0, 0, depth)
        return dict(params) | dict(
            xpos=params['xpos'] + x, ypos=params['ypos'] + y), float(depth)

    def _motion(self, params: ParamValues) -> dict[str, Any]:
        """
        Return the motion of the point for its maps (see HostMaps.add),
        if it moves (a spectral axis sees its lines): as a whole, at its
        systemic velocity (a vector of 0), of its dispersion.
        """
        if not self._spectral:
            return {}
        return dict(
            velocity=params['vsys'], vector=np.zeros(3),
            dispersion=abs(params['disp']))

    def fields_layout(self) -> FieldsLayout:
        return FieldsLayout(layer=True, nslots=4)

    def evaluate_fields(
            self,
            params: ParamValues,
            grid: NativeGrid,
            fields: DeviceArray,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        # A layer at its depth: at the pixels around it, its share of
        # its light, its velocity and dispersion (none in a band), and
        # its position along the depth axis (in voxels)
        layout = self.fields_layout()
        layer = np.zeros(layout.shape(grid), self._dtype)
        params, depth = self._placed(params)
        brightness = params['flux'] / (
            grid['spat_step'][0] * grid['spat_step'][1])
        velocity, dispersion = (params['vsys'], abs(params['disp'])) \
            if self._spectral else (0.0, 0.0)
        position = (depth - grid['spat_zero'][2]) / grid['spat_step'][2]
        maps = host_maps(grid, {}, out_extra, self._spectral)
        for x, y, weight in _pixels(params, grid):
            layer[:, y, x] = (
                brightness * weight, velocity, dispersion, position)
            if maps is not None:
                maps.add(x, y, depth, brightness * weight,
                         **self._motion(params))
        self._driver.mem_copy_h2d(layer, fields)
        if maps is not None:
            maps.collect(self._driver, self._dtype, {}, out_extra)

    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        driver = self._driver
        image = outputs.get('image')
        scube = outputs.get('scube')
        odata = outputs.get('odata')
        params, depth = self._placed(params)
        # The surface brightness of all the flux in one pixel
        brightness = params['flux'] / (
            grid['spat_step'][0] * grid['spat_step'][1])
        values = None
        if scube is not None:
            values = brightness * self._spectrum(params, grid)
        maps = host_maps(grid, outputs, out_extra, self._spectral)
        for x, y, share in _pixels(params, grid):
            # The fraction of the light of each line (or of the image)
            # that the opacity in front of the point lets through at the
            # pixel
            transmission = None
            if odata is not None:
                columns = driver.mem_copy_d2h(odata[:, :, y, x])
                transmission = np.exp(-self._opacity_ratios @ optical_depths(
                    columns, depth, grid))
            if maps is not None:
                # Its light after the opacity: that of its first line,
                # as the kernels have it
                light = brightness * share
                maps.add(
                    x, y, depth, light,
                    None if transmission is None
                    else light * transmission[0],
                    **self._motion(params))
            if image is not None:
                flux = self.line_values(params)[0, 2]
                if transmission is not None:
                    flux *= transmission[0]
                pixel = image.reshape(-1, *image.shape[-2:])[0, y, x:x + 1]
                driver.math_add(pixel, self._dtype.type(
                    point.weight * brightness * share * flux), out=pixel)
            if scube is not None:
                if transmission is not None:
                    values = brightness * self._spectrum(
                        params, grid, transmission)
                spectrum = scube[:, y, x]
                driver.math_add(spectrum, driver.mem_copy_h2d(
                    (point.weight * share * values).astype(self._dtype)),
                    out=spectrum)
        if maps is not None:
            maps.collect(driver, self._dtype, outputs, out_extra)


class Point(Component, abc.ABC):
    """
    An unresolved component (e.g. a nucleus): its flux at a point; the
    base of the points of lines (LinePoint) and of a continuum
    (ContinuumPoint). It is drawn on the pixels around the point
    (see PointPlan). Its parameters: xpos, ypos, depth (if it has one)
    and flux, the flux ratios of its lines or bands (see Lines and
    Bands), and with kinematics vsys and disp (see GaussKinematics),
    which a spectral axis needs to see its lines. Seen along a line of
    sight with a depth axis, the opacity of its galaxy in front of it
    dims it.

    Parameters
    ----------
    kinematics : PointKinematics, optional
        How its light moves: its distribution of velocities along the
        line of sight; none by default (it does not move).
    depth : bool, optional
        Whether its position along the line of sight is a parameter,
        'depth' (arcsec, away from the viewer, from the plane of the sky
        through the centre of its galaxy); by default, it is in that
        plane (e.g. a nucleus).
    name : str, optional
        Its name (see Component).

    Raises
    ------
    ValueError
        If the lines or bands are not valid, or a flux ratio has the
        name of another parameter.
    """

    shape_name = 'point'
    shape_title = 'Point'
    shape_parts = (
        ComponentPart('kinematics'), ComponentPart('light'),
        ComponentPart('opacity'))

    config_titles = dict(kinematics='Kinematics', depth='Depth a parameter')
    config_start = dict(kinematics=dict(type='gauss'))

    def dump(self) -> dict[str, Any]:
        return (
            dict(type=self.type())
            | dump_name(self)
            | role_options(self.light(), None)
            | ({} if self._kinematics is None else dict(
                kinematics=point_kinematics_parser.dump(self._kinematics)))
            | dict(depth=self._depth))

    def __init__(
            self,
            *,
            light: Light,
            kinematics: PointKinematics | None,
            depth: bool,
            name: str | None
    ):
        # The options are checked by the constructor of the subclass
        super().__init__(name=name, light=light)
        self._kinematics = kinematics
        self._depth = depth
        unit = light.unit()
        own = _point_pdescs(
            kinematics is not None, depth,
            None if unit is None else unit * astropy.units.arcsec ** 2)
        self._pdescs = own | light_pdescs(own, light)

    def depth(self) -> bool:
        """
        Check whether its depth along the line of sight is a parameter.
        """
        return self._depth

    @staticmethod
    def has_height() -> bool:
        return False

    def needs_depth(self, spectral: bool) -> bool:
        return False

    def kinematics(self) -> PointKinematics | None:
        """Return its kinematics, if any."""
        return self._kinematics

    def moves(self) -> bool:
        return self._kinematics is not None

    def frame_params(self) -> FrameParams:
        vsys = 'vsys' if 'vsys' in self._pdescs else None
        return FrameParams('xpos', 'ypos', vsys, None, None)

    def param_owners(self) -> dict[str, tuple[str | int, ...]]:
        # Its dispersion, of its kinematics (its systemic velocity is of
        # its frame, see frame_params)
        owners = super().param_owners()
        if 'disp' in owners:
            owners['disp'] = ('kinematics',)
        return owners

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        return self._pdescs

    def linear_params(self) -> dict[str, Additive | Orbits | str]:
        return dict(flux=Additive())

    def gives_flux(self) -> bool:
        return True

    def flux(self, params: ParamValues, state: ComponentState | None) -> float:
        return float(params['flux'])

    def plan(
            self,
            target: SceneTarget,
            emits: bool,
            opacity_ratios: np.ndarray | None,
            redshift: float,
            turn: Turn | None = None
    ) -> PointPlan:
        # A point is unresolved: on the source plane of a lens, its flux
        # would land in one pixel of the grid, which the rays of the
        # image sample (or miss) at random; its images need the lens
        # equation solved for it instead
        if target.lensed:
            raise ValueError(
                "a point behind a gravitational lens is not supported: its "
                "images need the lens equation solved for it; leave it out "
                "of the components the observation sees")
        # It always emits: it has no opacity, so that a plan of it that
        # does not emit, which would take no unit of the data, is not
        # made
        setup = target.view.setup(
            self.light(), target.spectral, target.data_unit, redshift)
        return PointPlan(
            target.driver, target.dtype, self._depth, opacity_ratios, setup,
            turn)


class LinePoint(LineRole, Point):
    """
    An unresolved component that emits lines (e.g. a nucleus of broad
    lines). It moves with its kinematics, as a spectral axis needs;
    still, images see it.

    See Point and LineRole.
    """

    @staticmethod
    def type() -> str:
        return 'line_point'

    @staticmethod
    def type_title() -> str:
        return 'Point of lines'

    def __init__(
            self,
            kinematics: PointKinematics | None = None,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            depth: bool = False,
            name: str | None = None
    ):
        check_options(LinePoint.__init__, locals())
        super().__init__(
            light=self.make_light(lines, unit), kinematics=kinematics,
            depth=depth, name=name)


class ContinuumPoint(ContinuumRole, Point):
    """
    An unresolved component that emits a continuum (e.g. a nucleus, or a
    star). Still, or moving with its kinematics.

    See Point and ContinuumRole.
    """

    @staticmethod
    def type() -> str:
        return 'continuum_point'

    @staticmethod
    def type_title() -> str:
        return 'Point of continuum'

    def __init__(
            self,
            kinematics: PointKinematics | None = None,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None,
            depth: bool = False,
            name: str | None = None
    ):
        check_options(ContinuumPoint.__init__, locals())
        super().__init__(
            light=self.make_light(bands, unit), kinematics=kinematics,
            depth=depth, name=name)
