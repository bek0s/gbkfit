"""
The renders of galaxies, to see a galaxy as it is built: its maps (its
light, velocity and dispersion, of each component and of all) through an
ideal observation (fine pixels, no PSF, LSF or noise), seen as given or
face-on or edge-on, and its curves (the rotation and dispersion of its
disks, and the circular velocity of its mass), and its cube (of its
components that emit lines, through an ideal cube of channels that hold
their light), of its options as a piece of a project gives them (their
files relative to it) and of values of its parameters; and a galaxy as
an observation of its project sees it (its model, on the grid of the
observation, through its instrument; and the data it is paired with, if
any).
"""

import contextlib
import dataclasses
import functools
import itertools
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Literal

import astropy.units
import numpy as np
import numpy.typing as npt
import ruamel.yaml
import scipy.ndimage

import gbkfit.migration
import gbkfit.model
import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
import gbkfit.units
from gbkfit.config import (
    FORMAT_VERSION, ConfigError, config_text, error_message,
    paths_relative_to)
from gbkfit.dataset import dataset_parser
from gbkfit.driver import Driver, DriverHost
from gbkfit.fitting import weighted_quantiles
from gbkfit.grid import (
    GridData, SpectraData, VelocityConvention, doppler, sky_to_pixel)
from gbkfit.model import (
    Bounded, Component, Extras, Galaxy, GalaxyFunctions, LinePlacement,
    galaxy_parser, orbit_weights, plane_frame)
from gbkfit.observation import (
    ObservationGroup, ObservationSky, observation_parser)
from gbkfit.params import ParamEvaluationError, ParamSpace

from .errors import Invalid
from .galaxies import param_values
from .observations import channels_of, field_of
from .parts import Fluxes, fluxes, part_model, parts_of
from .responses import psf_axes
from .views import Cube, CubeLine
from .workspace import Workspace


_log = logging.getLogger(__name__)

__all__ = [
    'GalaxyExtra',
    'GalaxyRender',
    'GalaxyVolume',
    'HaloScale',
    'Observed',
    'ObservedArray',
    'Placement',
    'Renders',
    'View'
]


# How a galaxy is seen: at the orientation of its parameters, or turned
# as a whole so that its reference plane is face-on or edge-on (the posa
# and incl of that plane then; the major axis of an edge-on one along x;
# see _oriented)
View = Literal['sky', 'face-on', 'edge-on']
_ORIENTATIONS = {'face-on': (0, 0), 'edge-on': (90, 90)}

# The pixels across a render, and the most
_SIZE = 160
_MOST = 512

# The field of a render: this times the largest radius of the galaxy
# (the last node of its disks and cones, or the bounding radius of the
# others), or _FIELD arcsec without one
_MARGIN = 1.15
_FIELD = 20.0

# The most channels of a cube, the light of its lines beyond their mean
# velocities that its channels hold (this many times their dispersion),
# and its channels without any (km/s)
_NCHANNELS = 128
_SIGMAS = 4
_NO_VELOCITIES = (-300.0, 300.0)

# The radii a curve is drawn at, to the largest radius, from just off
# the centre (where some are not defined, e.g. the slope of a density)
_NCURVE = 96

# The reach of the curves of a galaxy of mass alone, which has no
# components to give it a largest radius (kpc): about that of the
# rotation curve of a galaxy
_MASS_REACH = 30.0

# The kinds of the arrays of an observation kept (see ObservedArray)
_OBSERVED_KINDS = ('model', 'data', 'error', 'residual', 'wresidual')

# Lines of a cube nearer to each other than this (km/s; e.g. [OII]) are
# not told apart by the motions of a galaxy: one, for its moments
_APART = 400.0

# The radii the rotation along the major axis is given at, on each side
_NROTATION = 16

# The most samples of a posterior of the bands of curves, and the
# quantiles of their bands (of 1 sigma of a Gaussian)
_NSAMPLES = 100
_BAND = (0.1587, 0.8413)

# The band that a continuum in every band is drawn in: that of the
# optical depths of dust (see ExtinctionLaw)
_V = gbkfit.model.Band('V', '0.55 um')

# The products of a fit that have samples of its parameters, the best
# first, and the most of the samples whose halos are evaluated
_SAMPLES = ('bootstrap', 'posterior', 'laplace')
_NHALO = 1000

# The maps of each component, by the names of the extra outputs of its
# plan (see Extras; the first of them it has): its light, after the
# opacity that dims it, if any, its velocity on the line of sight and in
# the plane of the sky (x, y), and its dispersion
_MAPS = dict(
    light=('obdata', 'bdata'),
    velocity=('vdata',),
    vx=('vxdata',),
    vy=('vydata',),
    dispersion=('ddata',))


class _NoLight(Invalid):
    """
    A galaxy that emits no light (e.g. of mass alone): nothing to map.
    """


@dataclasses.dataclass
class HaloScale:
    """
    A scale of a halo of the mass of a galaxy, which its parameters give
    (e.g. its mass M_200c, of one given by its velocity;
    see GalaxyFunctions.halo_scales): the name of the halo, that of the
    scale ('m200c_halo', as derived values call it), its unit and its
    value (None if the halo has none), and of a fit, its errors below
    and above (None if it has none).
    """
    halo: str
    name: str
    unit: str
    value: float | None
    below: float | None = None
    above: float | None = None


@dataclasses.dataclass
class GalaxyRender:
    """
    A galaxy rendered: the size of its pixels (arcsec) and their number
    across, the centre of its maps on the sky (x, y; arcsec, as the
    model measures positions), its systemic velocity (km/s; None without
    one), its maps by name (ny, nx; 'light',
    'velocity', 'vx', 'vy' and 'dispersion' of all its components, and
    '{component}/{map}' of each that has the map, by its name, or its
    position if it has none, e.g. 'component0/light'; NaN where there is
    no light; none, of a galaxy that emits no light), and its curves by
    name ('radius', arcsec, and the functions of radii of the galaxy at
    them, e.g. 'rotation_gas' and 'vcirc_halo'; see GalaxyFunctions; and
    of each disk its speeds along each direction it has traits along,
    'speed_gas:rad', and its dispersion along each direction if it is
    not isotropic, 'dispersion_gas:tan'), with the problems of the
    curves that could not be drawn; the extra outputs of the evaluation
    (see gbkfit.model.Extras: of each, its name, ids, title,
    description, unit and number of dimensions; see Renders.extra); and
    the scales of the halos of its mass.
    """
    step: float
    size: int
    centre: tuple[float, float]
    vsys: float | None
    maps: dict[str, np.ndarray]
    curves: dict[str, list[float]]
    problems: list[str]
    extras: list[dict[str, Any]]
    halos: list[HaloScale]


@dataclasses.dataclass
class GalaxyVolume:
    """
    The light of a galaxy in 3d, face-on (see Renders.volume): its
    values (nz, ny, nx; the axis z along the axis of its reference
    plane, from below it to above it), the size of its voxels across
    (step) and along z (depth_step; arcsec), and the voxel of that plane
    along z (zero, 0-based; fractional).
    """
    step: float
    depth_step: float
    zero: float
    values: np.ndarray


@dataclasses.dataclass
class GalaxyExtra:
    """
    An extra output of the evaluation of a galaxy (see Renders.extra):
    its name, ids, title, description and unit (as the library gives
    them; '' if none), its values (an array: e.g. a map, ny by nx, or a
    cube with a depth axis, nz by ny by nx), the size of its pixels
    across (step; arcsec) and along its depth (depth_step; None without
    a depth axis), and the centre of its maps on the sky (x, y; arcsec).
    """
    name: str
    ids: dict[str, str]
    title: str
    description: str
    unit: str
    values: np.ndarray
    step: float
    depth_step: float | None
    centre: tuple[float, float]


@dataclasses.dataclass
class _Evaluated:
    """
    A galaxy evaluated through its ideal observations
    (see Renders._evaluate): the galaxy, the values of its parameters,
    the extra outputs of the evaluation, its largest radius, the size of
    its pixels and the centre of its field on the sky (x, y; arcsec).
    """
    galaxy: Galaxy
    values: dict[str, Any]
    extras: Extras
    radius: float
    step: float
    centre: tuple[float, float]


@dataclasses.dataclass
class ObservedArray:
    """
    An array of a galaxy observed: its kind ('model', or 'data' and
    'error', and of a setup 'residual' and 'wresidual': the data minus
    the model, and over the noise the fit counts,
    see gbkfit.setup.evaluation_outputs), its item (e.g. 'spectra',
    'brightness', 'moment1'), its values (a cube, channels by ny by nx,
    or a map, ny by nx), their unit ('' if none is known), and the value
    the observation gives of it (e.g. GridData, with its world
    coordinates; see Observation.output), to write it as the observation
    records it.
    """
    kind: str
    item: str
    values: np.ndarray
    unit: str
    record: Any = None


@dataclasses.dataclass
class Placement:
    """
    Where a galaxy is for an observation: its centre (x, y; arcsec, as
    the model measures positions), its position angle (degrees, as the
    posa of the models) and its systemic velocity as the spectral axis
    of the observation measures it (km/s; see _AxisLine), with the name
    of its parameter, those of its first component with an orientation
    (its components share one), or of its first component (None for what
    it has not, e.g. no lines); and whether they are in the field and in
    the channels of the observation (None for what it or the galaxy has
    not).
    """
    centre: tuple[float, float] | None
    posa: float | None
    velocity: float | None
    vsys: str | None
    in_field: bool | None
    in_channels: bool | None


@dataclasses.dataclass
class RunCurves:
    """
    The curves of a galaxy of a run at its best fit
    (see _curves: 'radius', and each of its functions of radii at them),
    with the problems of those that failed; and of a run with a
    posterior, the band of each curve (none of 'radius'): at each
    radius, the 16th and the 84th percentiles of its values at samples
    of the posterior (nsamples of them; 0, and no bands, without a
    posterior); and the scales of its halos, with their errors.
    """
    curves: dict[str, list[float | None]]
    low: dict[str, list[float | None]]
    high: dict[str, list[float | None]]
    nsamples: int
    problems: list[str]
    halos: list[HaloScale]


@dataclasses.dataclass
class Rotation:
    """
    The rotation of a galaxy along its major axis, as an observation
    sees it (see _major_rotation): at positions along the axis (arcsec
    from its centre, positive towards its position angle, its receding
    side), its systemic velocity and its rotation projected on the line
    of sight, v_sys + v(R) sin i (minus on the other side), as the
    spectral axis of the observation measures them (km/s;
    see _AxisLine).
    """
    positions: list[float]
    velocities: list[float]


@dataclasses.dataclass
class GalaxyCube:
    """
    The cube of a galaxy rendered (see Renders.cube): the cube, where
    the galaxy is for it (see Placement), and its rotation along its
    major axis (see Rotation; None if it has none), as a setup's
    observation of a cube gives them (see Renders.setup_observed).
    """
    cube: Cube
    placement: Placement
    rotation: Rotation | None


@dataclasses.dataclass
class Merits:
    """
    The merits of a setup evaluated (see Renders.setup_observed): the
    reduced chi-square of the data of its observations with data, as a
    fit of its free parameters counts it (see FitStatistics),
    and of each of its observations, in their order, its label and that
    of its data (see Objective.observation_reduced_chi2; NaN without
    data).
    """
    reduced_chi2: float
    observations: list[tuple[str, float]]


@dataclasses.dataclass
class FitCost:
    """
    What a fit of a setup costs (see Renders.fit_cost): the time of a
    model (of all its observations, compared with their data; seconds);
    the models that its fitter evaluates, as far as they are known
    before it runs, in parts of so many models each (of a unit,
    e.g. 'step'; the number of parts, None if it stops at a tolerance;
    see gbkfit.fitting.FitWork); and the refits of its bootstrap, None
    without one.
    """
    seconds: float
    models: int | None
    unit: str | None
    parts: int | None
    refits: int | None


@dataclasses.dataclass
class Observed:
    """
    A galaxy as an observation sees it (see Renders.observed): the type
    of the observation (e.g. 'pixel_spectra'), its arrays (the model of
    each item, and the data and errors of the data, if it has them), the
    velocities of its channels (km/s; None without a spectral axis), the
    lines of the galaxy in its cube, if known (see _cube_lines), and the
    warnings of the library as it set them up (e.g. a PSF narrower
    than the pixels), and its pixels on the sky: their size (x, y;
    arcsec) and the pixel (x, y; 0-based) that the model measures
    positions from, and their rotation (degrees; see Coords); the axes
    of its PSF (see psf_axes; None without one); and where the galaxy is
    for it (see Placement; of a setup, its first galaxy that the
    observation sees; None without one), and of a setup, the rotation of
    that galaxy along its major axis (see Rotation; None if it has
    none), its merits (see Merits; None without data) and the names of
    the parts of its model that can be seen alone (see parts.parts_of).
    """
    type: str
    arrays: list[ObservedArray]
    velocities: np.ndarray | None
    notes: list[str]
    step: tuple[float, float]
    rpix: tuple[float, float]
    rota: float
    psf: tuple[float, float, float | None] | None
    lines: tuple[CubeLine, ...] = ()
    placement: Placement | None = None
    rotation: Rotation | None = None
    merits: Merits | None = None
    parts: list[str] = dataclasses.field(default_factory=list)


class Renders:
    """
    The renders of the galaxies of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        self._card: int | None = 0

    def use(self, driver: Mapping[str, Any] | None) -> None:
        """
        Render on the driver of a configuration from now on: the host
        ({type: host}) or a graphics card ({type: cuda, device: 1}); by
        default (None), on the first card, on which renders of thick
        components, and cubes as deep as they are wide, are many times
        faster. Without the card, they are on the host.
        """
        driver = driver or dict(type='cuda')
        self._card = \
            driver.get('device', 0) if driver['type'] == 'cuda' else None

    def _driver(self) -> Driver:
        """Return the driver of the renders (see use)."""
        return _driver(self._card)

    def galaxy(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            view: View = 'sky',
            size: int = _SIZE,
            field: float | None = None,
            centre: tuple[float, float] | None = None,
            progress: Callable[[str], None] | None = None
    ) -> GalaxyRender:
        """
        Render a galaxy of the options of a piece of a project, at the
        values of its parameters of the given properties (numbers, or
        lists of them for vectors; the defaults for the others), telling
        progress the stage it reaches, if given (e.g. 'evaluating');
        over a field of the given width and centre (arcsec, x and y as
        the model measures them), if given (by default, about the
        galaxy, and as wide as it). A galaxy that emits no light
        (e.g. of mass alone) has its curves but no maps (see _unlit).

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid, or it cannot be
            rendered.
        """
        tell = progress or _quiet
        try:
            seen = self._evaluate(
                project, options, properties, view, size, tell, field,
                centre)
        except _NoLight:
            return self._unlit(project, options, properties, view, size, tell)
        maps = _maps(seen.galaxy, seen.extras)
        tell('drawing the curves')
        curves, problems = _curves(seen.galaxy, seen.values, seen.radius)
        listed = [
            dict(name=x.name, ids=x.ids, title=x.title,
                 description=x.description, unit=_extra_unit(x.value),
                 ndim=int(np.ndim(_extra_values(x.value))))
            for x in seen.extras if _extra_values(x.value) is not None]
        return GalaxyRender(
            seen.step, size, seen.centre, _vsys(seen.galaxy, seen.values),
            maps, curves, problems, listed,
            _halo_scales(seen.galaxy, seen.values))

    def _unlit(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            view: View,
            size: int,
            tell: Callable[[str], None]
    ) -> GalaxyRender:
        """
        Render a galaxy that emits no light (e.g. of mass alone, as the
        rotation curve of a galaxy is fitted by): its curves, to its
        largest radius (of the components it has, which only dim; else
        _MASS_REACH kpc), and no maps.

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid.
        """
        galaxy, radius, step = self._load(project, options, view, size)
        try:
            values = param_values(galaxy, properties)
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e
        tell('drawing the curves')
        curves, problems = _curves(
            galaxy, values, radius if galaxy.components() else None)
        return GalaxyRender(
            step, size, _centre(galaxy, values), _vsys(galaxy, values),
            {}, curves, problems, [], _halo_scales(galaxy, values))

    def volume(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            size: int = _SIZE,
            progress: Callable[[str], None] | None = None
    ) -> GalaxyVolume:
        """
        Render the light of a galaxy in 3d: the brightness of each of
        its components in each voxel of the ideal observation that
        renders its maps (see galaxy), turned as a whole so that its
        reference plane is face-on, z along its axis (see _turn); those
        without a depth axis (e.g. thin disks seen only in bands)
        face-on in the voxels of that plane. Telling progress the stage
        it reaches, if given.

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid, or it cannot be
            rendered.
        """
        tell = progress or _quiet
        seen = self._evaluate(
            project, options, properties, 'sky', size, tell)
        tell('gathering the volume')
        cubes = [
            extra.value for extra in seen.extras
            if extra.name == 'bdata' and 'component' in extra.ids
            and np.ndim(extra.value.data) == 3]
        planes = [
            extra.value for extra in seen.extras
            if extra.name == 'bdata' and 'component' in extra.ids
            and np.ndim(extra.value.data) == 2]
        if cubes:
            coords = cubes[0].coords
            depth_step, zero = float(coords.step[2]), float(coords.rpix[2])
            light = _turned(
                sum(np.asarray(cube.data, dtype=float) for cube in cubes),
                coords, _turn(seen.galaxy, seen.values, 'face-on'),
                np.array([*seen.centre, 0.0]))
        else:
            depth_step, zero = seen.step, 0.0
            light = np.zeros((1, size, size))
        if planes:
            # Without a depth axis, e.g. thin disks seen only in bands:
            # their light face-on, in the plane
            flat = self._evaluate(
                project, options, properties, 'face-on', size, tell)
            plane = int(round(min(max(zero, 0), len(light) - 1)))
            for extra in flat.extras:
                if extra.name == 'bdata' and 'component' in extra.ids \
                        and np.ndim(extra.value.data) == 2:
                    light[plane] += np.asarray(extra.value.data)
        return GalaxyVolume(
            seen.step, depth_step, zero, light.astype(np.float32))

    def extra(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            name: str,
            ids: Mapping[str, str],
            view: View = 'sky',
            size: int = _SIZE,
            progress: Callable[[str], None] | None = None
    ) -> GalaxyExtra:
        """
        Render an extra output of the evaluation of a galaxy (as galaxy
        renders its maps; see gbkfit.model.Extras): that of the name and
        the ids given (e.g. 'vdata' of the component 'gas'), telling
        progress the stage it reaches, if given.

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid, it cannot be
            rendered, or its evaluation has no such output.
        """
        tell = progress or _quiet
        seen = self._evaluate(
            project, options, properties, view, size, tell)
        found = [
            x for x in seen.extras if x.name == name and x.ids == dict(ids)
            and _extra_values(x.value) is not None]
        if not found:
            raise Invalid(f"the galaxy has no extra output {name} of {ids}")
        extra = found[0]
        coords = getattr(extra.value, 'coords', None)
        depth = None if coords is None or len(coords.step) < 3 \
            else float(coords.step[2])
        return GalaxyExtra(
            extra.name, extra.ids, extra.title, extra.description,
            _extra_unit(extra.value),
            np.asarray(_extra_values(extra.value), dtype=np.float32),
            seen.step, depth, seen.centre)

    def _evaluate(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            view: View,
            size: int,
            tell: Callable[[str], None],
            field: float | None = None,
            centre: tuple[float, float] | None = None
    ) -> _Evaluated:
        """
        Evaluate a galaxy of the options of a piece of a project through
        its ideal observations (see _stand_ins), seen as given, over a
        field of a width and centre, if given (see galaxy).

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid, or it cannot be
            evaluated (e.g. it has no component that emits light).
        """
        tell('setting up')
        galaxy, radius, step = self._load(project, options, view, size)
        if field is not None:
            if not field > 0:
                raise Invalid(f"the field must be wider than 0; it is {field}")
            step = field / size
        try:
            values = param_values(galaxy, properties)
            centre = centre or _centre(galaxy, values)
            group = _stand_ins(galaxy, size, step, _rpix(size, step, centre))
            if group is None:
                raise _NoLight("the galaxy has no component that emits light")
            plan = group.plan(self._driver())
            extras = Extras()
            tell('evaluating')
            plan.model_h(_oriented(galaxy, values, view), extras)
        # A mistake of the options or the values, or of the model at
        # them
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e
        return _Evaluated(galaxy, values, extras, radius, step, centre)

    def cube(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            view: View = 'sky',
            size: int = _SIZE,
            progress: Callable[[str], None] | None = None
    ) -> GalaxyCube:
        """
        Render the cube of a galaxy (as galaxy renders its maps): of its
        components that emit lines, through an ideal cube of the pixels
        of its maps, about it, whose channels of velocities (km/s; of
        the rest of the first line named, if any) hold their light: the
        velocities of its maps, each within _SIGMAS times its
        dispersion, of each line, at its redshift (see _cube_axis; at
        most _NCHANNELS channels, of a round width); with where the
        galaxy is for it and its rotation along its major axis (see
        GalaxyCube); telling progress the stage it reaches, if given.

        Raises
        ------
        Invalid
            If the galaxy or the values are not valid, or it has no
            component that emits lines, or it cannot be rendered.
        """
        tell = progress or _quiet
        tell('setting up')
        galaxy, _, step = self._load(project, options, view, size)
        try:
            seen = _moving_lines(galaxy)
            if not seen:
                raise Invalid(
                    "the galaxy has no component that emits lines and "
                    "moves: a cube sees lines at their velocities")
            values = _oriented(galaxy, param_values(galaxy, properties), view)
            rpix = _rpix(size, step, _centre(galaxy, values))
            group = ObservationGroup(
                [galaxy], observation_parser.load(
                    [_lines_cube(seen, size, step, rpix)]),
                seen=[_names(galaxy, seen)])
            extras = Extras()
            tell('evaluating the maps')
            group.plan(self._driver()).model_h(values, extras)
            axis = _cube_axis(galaxy.redshift(), seen)
            low, high = map(float, axis.on_channels(
                _velocity_range(_maps(galaxy, extras))))
            offsets = _line_offsets(seen)
            low, high = low + min(offsets), high + max(offsets)
            width = _round_width((high - low) / (_NCHANNELS - 1))
            low = math.floor(low / width) * width
            nchannels = min(_NCHANNELS, math.ceil((high - low) / width) + 1)
            spectral = dict(size=nchannels, step=width, rpix=0, rval=low)
            group = ObservationGroup(
                [galaxy], observation_parser.load(
                    [_lines_cube(seen, size, step, rpix, spectral)]),
                seen=[_names(galaxy, seen)])
            tell('evaluating the cube')
            data = group.plan(self._driver()).model_h(values)[0]
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e
        cube_values = np.array(data['spectra'].data, dtype=np.float32)
        velocities = low + width * np.arange(nchannels)
        own = _galaxy_values(group, 0, values)
        return GalaxyCube(
            Cube.of(cube_values, velocities, 'km/s', step),
            _placement(galaxy, own, group.observations()[0]),
            _major_rotation(galaxy, own, group.observations()[0]))

    def observed(
            self,
            project: str,
            options: Mapping[str, Any],
            properties: Mapping[str, Any],
            observation: str | Mapping[str, Any],
            dataset: str | Mapping[str, Any] | None = None,
            shift: tuple[float, float] | None = None,
            progress: Callable[[str], None] | None = None
    ) -> Observed:
        """
        Evaluate a galaxy of the options of a piece of a project, at the
        values of its parameters of the given properties (the defaults
        for the others, also of the observation), through an observation
        of the project (by name, or its options, e.g. as it is edited:
        the pieces it names, its PSF, LSF and noise, in place), paired
        with a dataset if given (a piece of the project by name, or its
        options; the data win, as in a setup: their sampling replaces
        that of the observation): its model on the grid of the
        observation, through its instrument and line of sight, the data,
        if any, and where the galaxy is for it (see Placement); without
        the offsets of the observation, if any, which place it among the
        others of a fit; the galaxy moved on the sky by the given shift,
        if any (x, y; arcsec; see _shifted); telling progress the stage
        it reaches, if given.

        Raises
        ------
        Invalid
            If the galaxy, the observation, the dataset or the values
            are not valid, or the observation cannot see the galaxy
            (e.g. a thick disk along a flat line of sight).
        """
        tell = progress or _quiet
        tell('setting up')
        root = self._workspace.path(project)
        notes: list[str] = []
        # The dataset at the place of the observation, as a setup pairs
        # them: the pieces resolved in place
        config: dict[str, Any] = dict(observations=[
            observation if isinstance(observation, str)
            else dict(observation)])
        if dataset is not None:
            config['datasets'] = [dataset]
        try:
            # The notes of the picture: not those of the observation
            # and its data alone, which are their own problems,
            # see Observations.describe
            resolved = gbkfit.project.resolve(
                config, os.path.join(root, 'observe.yaml'),
                gbkfit.project.open(root))
            with paths_relative_to(root):
                data = None if dataset is None else dataset_parser.load(
                    resolved.config['datasets'][0])
                # Alone, its own frame places the galaxy: the library
                # refuses offsets then
                alone = dict(resolved.config['observations'][0])
                alone.pop('offsets', None)
                seen = observation_parser.load([alone], dataset=[data])
            with _noted(notes):
                with paths_relative_to(root):
                    galaxy = galaxy_parser.load(dict(options))
                group = ObservationGroup([galaxy], seen)
                values = _shifted(galaxy, param_values(group, properties), shift)
                plan = group.plan(self._driver())
                tell('evaluating')
                outputs = (
                    gbkfit.setup.evaluation_outputs(
                        plan, [data], None, values, model=True,
                        residuals=False)
                    | gbkfit.setup.data_outputs(plan, [data]))
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e
        observed = _observed(seen[0], outputs, None, notes)
        observed.placement = _placement(galaxy, values, seen[0])
        observed.lines = _cube_lines(seen[0], galaxy, values)
        return observed

    def setup_observed(
            self,
            path: str,
            setup: Mapping[str, Any] | None,
            observation: int,
            part: str | None = None,
            progress: Callable[[str], None] | None = None
    ) -> Observed:
        """
        Evaluate a setup as a fit evaluates it (see _evaluated): its
        model on the grid of its observation of the given index, and of
        an observation with data, the data, their errors and the
        residuals ('residual', and over the noise, 'wresidual'); its
        merits (see Merits); and where its first galaxy that the
        observation sees is for it (see Placement), and its rotation
        along its major axis (see Rotation); telling progress the stage
        it reaches, if given.

        Of a part of the model, by its name (see parts.parts_of), the
        model of its light alone (see parts.part_model), without data
        and merits, at the same values of the parameters (those solved
        are solved for the whole model); and where the part is, and the
        rotation of its galaxy, unless it is another component of it.

        Raises
        ------
        Invalid
            If the setup has an error, or the observation is not one of
            it, or the part not one of its model.
        """
        tell = progress or _quiet
        notes: list[str] = []
        with self._evaluated(
                path, setup, observation, notes, tell) as (loaded, evaluation):
            group = loaded.group()
            seen = group.observations()[observation]
            label = group.observation_label(observation)
            parts = {p.name: p for p in parts_of(group, observation)}
            if part is None:
                chosen = None
                # Of this evaluation, the last of its objective
                merits = _merits(loaded, evaluation)
                outputs = loaded.outputs(evaluation, data=True)
            elif part not in parts:
                raise Invalid(f"the observation sees no part {part!r}")
            else:
                chosen, merits = parts[part], None
                model = part_model(
                    loaded.group_plan(), observation, chosen,
                    evaluation.values)
                outputs = {
                    item: gbkfit.outputs.Output(
                        item, 'model', seen.output(
                            values.data, seen.model_unit(item)[0]),
                        dict(observation=label, item=item))
                    for item, values in model.items()}
        observed = _observed(seen, outputs, label, notes)
        observed.merits = merits
        observed.parts = list(parts)
        if galaxies := group.seen_galaxies(observation):
            # Its values as the observation sees them
            index = galaxies[0] if chosen is None else chosen.galaxy
            component = None if chosen is None else chosen.component
            galaxy = group.galaxies()[index]
            values = _galaxy_values(
                group, index, group.moved(observation, evaluation.values))
            placement = _placement(galaxy, values, seen, component)
            observed.placement = dataclasses.replace(
                placement,
                vsys=group.mappings()[index].get(placement.vsys))
            observed.lines = _cube_lines(seen, galaxy, values)
            if component in (None, _placing_component(galaxy)):
                observed.rotation = _major_rotation(galaxy, values, seen)
        return observed

    def setup_fluxes(
            self,
            path: str,
            setup: Mapping[str, Any] | None,
            observation: int,
            progress: Callable[[str], None] | None = None
    ) -> Fluxes | None:
        """
        Return the fluxes of the light of the model of a setup, as its
        observation of the given index sees it (see parts.fluxes), the
        setup evaluated as a fit evaluates it (see _evaluated); telling
        progress the stage it reaches, if given.

        Raises
        ------
        Invalid
            If the setup has an error, or the observation is not one of
            it.
        """
        with self._evaluated(
                path, setup, observation, [], progress or _quiet
        ) as (loaded, evaluation):
            return fluxes(
                loaded.group_plan(), observation, evaluation.values)

    @contextlib.contextmanager
    def _evaluated(
            self,
            path: str,
            setup: Mapping[str, Any] | None,
            observation: int,
            notes: list[str],
            tell: Callable[[str], None]
    ) -> Iterator[tuple[gbkfit.setup.Setup, gbkfit.setup.SetupEvaluation]]:
        """
        Evaluate a setup as a fit evaluates it (see Setup.evaluate), and
        lend it with its evaluation: of the given options as the file of
        a path (of a project, relative to the workspace; e.g. as it is
        edited), or of the file itself without them (e.g. the best fit
        of a run, its fit/restart.yaml), at the starts of its parameters
        (see ParamSpace.reference), its solved values solved there (a
        file of an older version of the format, e.g. of an older run, in
        the current one; see _current_texts); adding the warnings of the
        library to the notes, and telling the stage it reaches.

        Raises
        ------
        Invalid
            If the setup has an error, or the observation of the given
            index is not one of it.
        """
        tell('setting up')
        filename = self._workspace.path(path)
        try:
            with _noted(notes):
                texts = {filename: config_text(setup)} if setup is not None \
                    else _current_texts(filename)
                description = gbkfit.setup.describe(filename, texts)
                errors = [
                    p for p in description.problems if p.severity == 'error']
                if errors:
                    raise Invalid(str(errors[0]))
                group, space = description.group, description.params
                if group is None or space is None:
                    raise Invalid("the setup has no galaxies and observations")
                if not 0 <= observation < group.nobservations():
                    raise Invalid(
                        f"the setup has no observation {observation}")
                with paths_relative_to(description.root or os.getcwd()):
                    loaded = gbkfit.setup.Setup(
                        group, space, description.likelihoods,
                        driver=self._driver())
                with loaded:
                    tell('evaluating')
                    yield loaded, loaded.evaluate(space.free_reference())
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e

    def fit_cost(
            self,
            path: str,
            setup: Mapping[str, Any],
            progress: Callable[[str], None] | None = None
    ) -> FitCost:
        """
        Return what a fit of a setup of the given options costs, as the
        file of a path of a project (relative to the workspace; e.g. as
        it is edited; see FitCost): the time of its models is measured
        on the driver that the setup itself names, that of the fit
        (see gbkfit.setup.model_seconds); telling progress the stage it
        reaches, if given.

        Raises
        ------
        Invalid
            If the setup has an error, no data or no free parameter, or
            its driver is not of this machine.
        """
        tell = progress or _quiet
        tell('setting up')
        filename = self._workspace.path(path)
        try:
            config = gbkfit.setup.read_config(
                filename, texts={filename: config_text(setup)})
            # The time is that of one model: workers evaluate several
            config.config.pop('workers', None)
            with gbkfit.setup.load(config) as loaded:
                fitter, params = loaded.fitter(), loaded.params()
                work = None if fitter is None else fitter.work(
                    fitter.load_fit_params(params))
                tell('timing')
                seconds = gbkfit.setup.model_seconds(loaded)
                bootstrap = loaded.bootstrap_options()
        except (ConfigError, ValueError, TypeError, RuntimeError,
                ImportError, OSError) as e:
            raise Invalid(error_message(e)) from e
        models, unit, parts = work or (None, None, None)
        return FitCost(
            seconds, models, unit, parts,
            None if bootstrap is None else bootstrap.nsamples())

    def run_curves(
            self,
            run: str,
            samples: int = _NSAMPLES,
            galaxy: int = 0,
            progress: Callable[[str], None] | None = None
    ) -> RunCurves:
        """
        Return the curves of the galaxy of the given index of a run (a
        folder of the workspace) at its best fit (its fit/restart.yaml
        at its starts, of an older version of the format in the current
        one; see _current_texts), and their bands of its posterior, if
        it has one, of at most the given number of its samples, evenly
        spread in their weight, with the scales of its halos
        (see RunCurves); telling progress the stage it reaches, if
        given.

        Raises
        ------
        Invalid
            If the run has no best fit or no such galaxy, or its
            configuration has an error.
        """
        tell = progress or _quiet
        tell('setting up')
        try:
            record = gbkfit.outputs.open(self._workspace.path(run))
            filename = record.filename(record.product('restart_config'))
            description = gbkfit.setup.describe(
                filename, _current_texts(filename))
            errors = [
                p for p in description.problems if p.severity == 'error']
            if errors:
                raise Invalid(str(errors[0]))
            group, space = description.group, description.params
            if group is None or space is None:
                raise Invalid("the run has no galaxies and observations")
            if not 0 <= galaxy < len(group.galaxies()):
                raise Invalid(f"the run has no galaxy {galaxy}")
            model, mapping = group.galaxies()[galaxy], group.mappings()[galaxy]

            def own(values: Mapping[str, Any]) -> dict[str, Any]:
                # The values of the galaxy, by its own names
                return {
                    o: values[n] for o, n in mapping.items() if n in values}
            radius = _radius(model)
            functions = model.plan_functions()
            curves, problems = _curves(
                model, own(space.reference()), radius, functions)
            posteriors = record.products('posterior')
            table = record.read(posteriors[0]) if posteriors else None
            tell('evaluating')
            low, high, count = _bands(
                model, space, own, radius, functions, table, samples,
                [name for name in curves if name != 'radius'])
            halos = _fitted_halos(
                model, space, own, functions, record)
        except (ConfigError, ValueError, TypeError, RuntimeError,
                KeyError, OSError) as e:
            raise Invalid(error_message(e)) from e
        return RunCurves(curves, low, high, count, problems, halos)

    def _load(
            self, project: str, options: Mapping[str, Any], view: View,
            size: int
    ) -> tuple[Galaxy, float, float]:
        """
        Return a galaxy of the options of a piece of a project, its
        largest radius (arcsec) and the size of the pixels of its
        renders of size pixels across (arcsec).

        Raises
        ------
        Invalid
            If the view or the size is not one, or the galaxy is not
            valid.
        """
        if view not in ('sky', *_ORIENTATIONS):
            raise Invalid(f"unknown view {view!r}")
        if not 16 <= size <= _MOST:
            raise Invalid(f"the size must be from 16 to {_MOST}; it is {size}")
        root = self._workspace.path(project)
        try:
            with paths_relative_to(root):
                galaxy = galaxy_parser.load(dict(options))
            radius = _radius(galaxy)
        except (ConfigError, ValueError, TypeError, RuntimeError) as e:
            raise Invalid(error_message(e)) from e
        return galaxy, radius, 2 * _MARGIN * radius / size


@functools.cache
def _driver(card: int | None) -> Driver:
    """
    Return the driver of a graphics card of this machine, as CUDA
    numbers them, once made for this process; of the host for None, or
    if CUDA cannot use the card.
    """
    if card is not None:
        try:
            from gbkfit.driver import DriverCuda
            return DriverCuda(card)
        except Exception as e:  # No CuPy, no GPU, or no CUDA module
            _log.info(f"renders on the host: no GPU ({e})")
    return DriverHost()


def _quiet(stage: str) -> None:
    """Hear the stage of a render, and do nothing with it."""


class _noted:
    """
    Keep the warnings that the library logs in this thread while in it,
    as notes (e.g. of an observation, as it is set up).
    """

    def __init__(self, notes: list[str]):
        self._notes = notes
        self._handler = logging.Handler(logging.WARNING)
        thread = threading.get_ident()
        self._handler.addFilter(lambda record: record.thread == thread)
        self._handler.emit = lambda record: notes.append(record.getMessage())

    def __enter__(self) -> None:
        logging.getLogger('gbkfit').addHandler(self._handler)

    def __exit__(self, *_: object) -> None:
        logging.getLogger('gbkfit').removeHandler(self._handler)


def _item_unit(item: str, light: Any) -> str:
    """
    Return the unit of an item of an observation, of the unit of its
    light (None: unknown): km/s, of moments 1 and 2, else that (of
    moment maps, that of moment 0).
    """
    if item in ('moment1', 'moment2'):
        return 'km/s'
    unit = getattr(light, 'unit', light)
    return '' if unit is None else str(unit)


def _radius(galaxy: Galaxy) -> float:
    """
    Return the largest radius of a galaxy (arcsec): of the last node of
    its disks and cones, or the bounding radius of its other components.
    """
    radii = [
        float(nodes[-1]) for name, nodes in galaxy.constants().items()
        if name == 'rnodes' or name.endswith('_rnodes')]
    radii += [
        cmp.bounding_radius() for cmp in galaxy.components()
        if isinstance(cmp, Bounded)]
    radius = max(radii, default=0.0)
    return radius if radius > 0 else _FIELD


def _rpix(
        size: int, step: float, centre: tuple[float, float]
) -> list[float]:
    """
    Return the reference pixel (x, y; where the model measures positions
    from) of size pixels of a step across a field about a centre.
    """
    return [(size - 1) / 2 - c / step for c in centre]


def _stand_ins(
        galaxy: Galaxy, size: int, step: float, rpix: list[float]
) -> ObservationGroup | None:
    """
    Return the group of the ideal observations of a galaxy, which its
    maps come from (see _maps), of size pixels of the given step and
    reference pixel; None if it has no component that emits light. Each
    component is seen by the one that shows all of it: those that emit
    lines and move by a cube (see _lines_cube), those of still lines by
    an image of lines, the stars that move by a cube of their velocities
    (LOSVD), and the rest that emit in bands by an image (still, or
    stars on orbits whose weights are solved, whose velocities a cube
    does not see; see ObservationSky.orbit_stars), each in its own band
    (see _own_band), where dust of an extinction law dims it. Each is
    evaluated along the line of sight as what it sees needs
    (see Scene.evaluation of gbkfit.model).
    """
    moving = _moving_lines(galaxy)
    lines = [c for c in galaxy.components() if _emits_lines(c)]
    still_lines = [c for c in lines if not c.moves()]
    # The components of a continuum, by their band and whether they move
    stars, still = {}, {}
    for component in galaxy.components():
        if (band := _own_band(component)) is not None:
            of = stars if _moving_stars(component) else still
            of.setdefault(band.name(), (band, []))[1].append(component)
    infos, seen = [], []
    if moving:
        infos.append(_lines_cube(moving, size, step, rpix))
        seen.append(_names(galaxy, moving))
    if still_lines:
        infos.append(_grid_of(
            dict(type='pixel_brightness', tracer=dict(type='lines')),
            size, step, rpix))
        seen.append(_names(galaxy, still_lines))
    for band, components in stars.values():
        infos.append(_grid_of(dict(
            type='pixel_spectra', tracer=dict(type='losvd', band=band.dump()),
            spectral=dict(size=2, step=100, convention='relativistic')),
            size, step, rpix))
        seen.append(_names(galaxy, components))
    for band, components in still.values():
        infos.append(_grid_of(dict(
            type='pixel_brightness',
            tracer=dict(type='continuum', band=band.dump())),
            size, step, rpix))
        seen.append(_names(galaxy, components))
    if not infos:
        return None
    return ObservationGroup(
        [galaxy], observation_parser.load(infos), seen=seen)


def _lines_cube(
        lines: list[Component], size: int, step: float,
        rpix: list[float], spectral: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Return the options of an ideal cube of the components that emit
    lines (see _stand_ins): of the channels of the options of a spectral
    axis given, or else of two, whose velocities its maps hold whatever
    its channels; at the rest of the first line named, if any (in the
    convention then of the rest; else relativistic).
    """
    spectral = dict(spectral or dict(size=2, step=100))
    if (rest := _rest(lines)) is not None:
        spectral['rest'] = rest
    else:
        spectral['convention'] = 'relativistic'
    return _grid_of(
        dict(type='pixel_spectra', spectral=spectral), size, step, rpix)


def _grid_of(
        info: dict[str, Any], size: int, step: float, rpix: list[float]
) -> dict[str, Any]:
    """
    Return the options of an ideal observation with its grid: size
    pixels of the given step, of the reference pixel given.
    """
    return info | dict(size=[size, size], step=[step, step], rpix=rpix)


def _own_band(component: Component) -> gbkfit.model.Band | None:
    """
    Return the band that a component is drawn in: the first of its
    bands, whose light is its density; V, if it emits in every band;
    None if it is not of a continuum.
    """
    light = component.light()
    bands = None if light is None else light.bands()
    if bands is None:
        return None
    return _V if bands.items() is None else bands.items()[0]


def _emits_lines(component: Component) -> bool:
    """Check whether a component emits lines."""
    light = component.light()
    return light is not None and light.lines() is not None


def _moving_lines(galaxy: Galaxy) -> list[Component]:
    """
    Return the components of a galaxy that emit lines and move, which a
    cube sees at their velocities.
    """
    return [c for c in galaxy.components() if _emits_lines(c) and c.moves()]


def _moving_stars(component: Component) -> bool:
    """
    Check whether the stars of a component that emits in bands move, as
    a cube of their velocities (LOSVD) sees them: not on orbits whose
    weights are solved (see ObservationSky.orbit_stars).
    """
    return component.moves() and orbit_weights(component) is None


def _names(galaxy: Galaxy, components: list[Component]) -> list[str] | None:
    """
    Return the names of components of a galaxy, as the option seen of
    its group names them (see ObservationGroup); None for a galaxy of
    one component, which needs no name.
    """
    if len(galaxy.components()) == 1:
        return None
    return [component.name() for component in components]


def _rest(components: list[Any]) -> str | None:
    """
    Return the rest of the first line named by components that emit
    lines, as an option of a spectral axis (its text, in full); None if
    they name none.
    """
    for component in components:
        if lines := component.light().lines().items():
            rest = lines[0].rest()
            unit = gbkfit.units.format_unit(rest.unit)
            return f"{float(rest.value)!r} {unit}"
    return None


def _velocity_range(maps: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """
    Return the velocities (km/s) that hold the light of the maps of a
    galaxy (see _maps): those of each component, each within _SIGMAS
    times its dispersion; _NO_VELOCITIES if it has none.
    """
    lows, highs = [], []
    for name, velocity in maps.items():
        if not name.endswith('velocity'):
            continue
        dispersion = maps.get(name.replace('velocity', 'dispersion'))
        spread = _SIGMAS * np.nan_to_num(dispersion) \
            if dispersion is not None else 0
        finite = np.isfinite(velocity)
        if finite.any():
            lows.append(float(np.min((velocity - spread)[finite])))
            highs.append(float(np.max((velocity + spread)[finite])))
    if not lows or max(highs) <= min(lows):
        return _NO_VELOCITIES
    return min(lows), max(highs)


@dataclasses.dataclass(frozen=True)
class CubeAxis:
    """
    How the velocities of a galaxy (its systemic velocity and its
    motions, km/s) land on the spectral axis of a cube rendered of it
    (see _cube_axis): at the velocity of the axis, in its convention, of
    the Doppler factor shift D(v), shift the 1 + z of its lines at the
    systemic velocity 0 (see LinePlacement).
    """
    convention: VelocityConvention
    shift: float

    def on_channels(self, velocities: npt.ArrayLike) -> np.ndarray:
        """
        Return the velocities of the axis (km/s) where the light of
        velocities of the galaxy (km/s) lands.
        """
        return self.convention.velocity(
            self.shift * doppler(np.asarray(velocities, dtype=float)))


def _cube_axis(redshift: float, components: list[Any]) -> CubeAxis:
    """
    Return how the velocities of a galaxy land on the spectral axis of
    its cube (see _lines_cube), as its lines are placed
    (see LinePlacement and Lines.factors): at the 1 + z of its redshift,
    in the convention of the rest of the first line named by the
    components that emit lines (see VelocityConvention); without names,
    one line at the rest of the axis whatever the redshift, on an axis
    of relativistic velocities.
    """
    rests = _line_rests(components)
    if not rests:
        return CubeAxis(VelocityConvention(), 1.0)
    return CubeAxis(VelocityConvention(rests[0]), 1 + redshift)


def _line_offsets(components: list[Any]) -> list[float]:
    """
    Return the velocities (km/s) of the lines that components emit
    relative to the first line named, in the convention of its rest
    (see VelocityConvention): [0] if they name none.
    """
    rests = _line_rests(components)
    if not rests:
        return [0.0]
    # The rests of lines are in vacuum, as their frequencies
    frequencies = [
        rest.to_value(astropy.units.Hz, astropy.units.spectral())
        for rest in rests]
    return VelocityConvention(rests[0]).velocity_at(frequencies).tolist()


def _line_rests(components: list[Any]) -> list[astropy.units.Quantity]:
    """
    Return the rests of the lines that components emit, in their order.
    """
    return [
        line.rest() for component in components
        for line in component.light().lines().items() or ()]


def _round_width(width: float) -> float:
    """
    Return a round width at least the one given: 1, 2 or 5 times 10^n.
    """
    power = 10 ** math.floor(math.log10(width))
    for lead in (1, 2, 5, 10):
        if lead * power >= width * (1 - 1e-9):
            return lead * power
    return 10 * power


def _observed(
        observation: Any,
        outputs: Mapping[str, Any],
        label: str | None,
        notes: list[str]
) -> Observed:
    """
    Return what an observation sees of an evaluation
    (see Renders.observed): the model, data and errors of its items
    among the outputs (of the observation of the label, if given; else
    all of them), the velocities of its channels, the notes, its
    pixels, its rotation, and its PSF.
    """
    light = observation.data_unit()
    arrays = []
    for output in outputs.values():
        if label is not None and output.ids.get('observation') != label:
            continue
        data = getattr(output.value, 'data', output.value)
        item = output.ids.get('item')
        if output.kind in _OBSERVED_KINDS and item \
                and isinstance(data, np.ndarray) and data.ndim in (2, 3):
            # The residuals over the noise have no unit; the value
            # given holds the values kept, not a copy of its own
            values = np.asarray(data, dtype=np.float32)
            record = output.value._replace(data=values) \
                if isinstance(output.value, (GridData, SpectraData)) else None
            arrays.append(ObservedArray(
                output.kind, item, values,
                '' if output.kind == 'wresidual' else _item_unit(item, light),
                record))
    spectral = observation.spectral()
    velocities = None if spectral is None or spectral.size() is None \
        else spectral.rval() + spectral.step() * (
            np.arange(spectral.size()) - spectral.rpix())
    step, rpix = observation.step(), observation.rpix()
    psf = observation.instrument().psf()
    return Observed(
        observation.type(), arrays, velocities, notes,
        (float(step[0]), float(step[1])), (float(rpix[0]), float(rpix[1])),
        float(observation.rota()), None if psf is None else psf_axes(psf))


def _galaxy_values(
        group: ObservationGroup, index: int, values: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the galaxy of the given index of a group, by
    its own names, of the values of the group (by the group's names).
    """
    return {
        own: values[name]
        for own, name in group.mappings()[index].items() if name in values}


def _placement(
        galaxy: Galaxy, values: Mapping[str, Any], observation: Any,
        component: int | None = None
) -> Placement:
    """
    Return where a galaxy, or a component of it of the given index, is
    for an observation, at the values of its parameters (see Placement).
    """
    frame = _placing_frame(galaxy) if component is None \
        else galaxy.component_frame_params(component)
    x, y, posa = (None, None, None) if frame is None else (
        _first(values, name) for name in (frame.x, frame.y, frame.posa))
    centre = None if x is None or y is None else (x, y)
    vsys = None if frame is None else _first(values, frame.vsys)
    line = None if vsys is None or not _moving_lines(galaxy) \
        else _axis_line(observation, galaxy, vsys)
    velocity = None if line is None else line.on_axis(vsys)
    in_field = None
    if centre is not None and field_of(observation) is not None:
        grid = observation.grid()
        matrix, offset = sky_to_pixel(grid)
        pixel = matrix @ np.asarray(centre) + offset
        in_field = all(
            -0.5 <= float(p) <= n - 0.5 for p, n in zip(pixel, grid.size))
    in_channels = None
    channels = channels_of(observation)
    if velocity is not None and channels is not None:
        low, high = sorted((channels.first, channels.last))
        half = abs(channels.step) / 2
        in_channels = low - half <= velocity <= high + half
    return Placement(
        centre, posa, velocity, None if frame is None else frame.vsys,
        in_field, in_channels)


@dataclasses.dataclass(frozen=True)
class _AxisLine:
    """
    Where the light of a line of a galaxy lands on the spectral axis of
    an observation, in the convention of the axis: that of a velocity v
    of the galaxy (its systemic velocity and its motions, km/s) at
    offset + scale * v (km/s; see gbkfit.model.LinePlacement).
    """
    offset: float
    scale: float

    def on_axis(self, velocities: Any) -> Any:
        """
        Return the velocities of the axis (km/s) where the light of
        velocities of the galaxy (km/s) lands.
        """
        return self.offset + self.scale * velocities


def _axis_line(
        observation: Any, galaxy: Galaxy, vsys: float
) -> _AxisLine | None:
    """
    Return where the line of a galaxy at the rest of the spectral axis
    of an observation (one without a name is at it) lands on the axis,
    with the galaxy at a systemic velocity; None without an axis.
    """
    if not isinstance(observation, ObservationSky) \
            or observation.grid().spectral_axis is None:
        return None
    factors = np.array(
        list(_line_factors(observation, galaxy).values()) or [1.0])
    placement = LinePlacement(factors, observation.grid().spectral())
    return _AxisLine(*placement(vsys)[_at_rest(factors, galaxy)].tolist())


def _at_rest(factors: np.ndarray, galaxy: Galaxy) -> int:
    """
    Return which line of a galaxy is at the rest of a spectral axis, of
    the 1 + z of each on it (see _line_factors): the rest is that of a
    line as emitted, or as observed.
    """
    shifts = np.log(factors)
    return int(np.argmin(np.minimum(
        np.abs(shifts), np.abs(shifts - math.log(1 + galaxy.redshift())))))


def _line_factors(observation: Any, galaxy: Galaxy) -> dict[str, float]:
    """
    Return the lines of a galaxy that an observation sees, by name: the
    1 + z of each on its spectral axis, with the galaxy at rest (see
    gbkfit.model.Lines.factors).
    """
    axis = observation.grid().spectral()
    seen = observation.tracer().line_names()
    factors: dict[str, float] = {}
    for component in galaxy.components():
        light = component.light()
        lines = None if light is None else light.lines()
        if lines is None or lines.items() is None:
            continue
        for name, factor in zip(
                lines.names(), lines.factors(axis, galaxy.redshift())):
            if seen is None or name in seen:
                factors.setdefault(name, float(factor))
    return factors


def _cube_lines(
        observation: Any, galaxy: Galaxy, values: Mapping[str, Any]
) -> tuple[CubeLine, ...]:
    """
    Return the lines of a galaxy, at the values of its parameters, in
    the cube an observation makes of it (see CubeLine): that at the rest
    of the channels first, then the others in their order. Each has the
    channels to half-way to the lines beside it, at the systemic
    velocity of the galaxy; those nearer than _APART are one, named by
    all of them ('a + b'), at the first of them.
    """
    channels = channels_of(observation)
    vsys = _vsys(galaxy, values)
    if observation.type() != 'pixel_spectra' or channels is None \
            or vsys is None:
        return ()
    factors = _line_factors(observation, galaxy)
    if not factors:
        return ()
    names, factors = list(factors), np.array(list(factors.values()))
    placement = LinePlacement(factors, observation.grid().spectral())
    offsets, scales = placement(vsys).T
    centres = placement.centres(vsys)
    at_rest = _at_rest(factors, galaxy)
    # The lines from the lowest velocity, those near each other as one,
    # and the velocities half-way between them
    groups: list[list[int]] = []
    for i in np.argsort(centres):
        if groups and centres[i] - centres[groups[-1][-1]] < _APART:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    edges = [-np.inf] + [
        (centres[a[-1]] + centres[b[0]]) / 2
        for a, b in itertools.pairwise(groups)] + [np.inf]
    velocities = channels.first + channels.step * np.arange(channels.size)
    low, high = velocities.min(), velocities.max()
    found = {}
    for group, start, end in zip(groups, edges, edges[1:]):
        within = np.flatnonzero((velocities >= start) & (velocities < end))
        if len(within) < 2 or not np.any(
                (centres[group] >= low) & (centres[group] <= high)):
            continue
        first = min(group)
        own = slice(int(within[0]), int(within[-1]) + 1)
        # The motions about it as those about the line at rest
        found[at_rest not in group, first] = CubeLine(
            ' + '.join(names[i] for i in sorted(group)), own,
            offsets[at_rest] + scales[at_rest] * (
                velocities[own] - offsets[first]) / scales[first])
    return tuple(found[key] for key in sorted(found))


def _major_rotation(
        galaxy: Galaxy, values: Mapping[str, Any], observation: Any
) -> Rotation | None:
    """
    Return the rotation of a galaxy along its major axis for an
    observation (see Rotation), of the component that places it
    (see _placement: its first with an orientation), at the values of
    its parameters (by its own names), to the largest radius of its
    rotation (within that of the galaxy, see _radius), at the
    inclination of each radius (of a disk that tilts, as it tilts
    there); None if that component does not rotate, or the observation
    sees none of its lines on a spectral axis.
    """
    index = _placing_component(galaxy)
    if index is None:
        return None
    frame = galaxy.component_frame_params(index)
    if frame.posa is None or frame.vsys is None or not _moving_lines(galaxy):
        return None
    rotation = galaxy.component_function(index, 'rotation')
    orientation = galaxy.component_function(index, 'orientation')
    if rotation is None or orientation is None:
        return None
    try:
        # To the largest radius of its rotation, within that of the
        # galaxy: that of a disk is of any radius
        reach = min(
            galaxy.function_radius_range(rotation)[1], _radius(galaxy))
        bound = galaxy.plan_functions().bind(values)
        radii = np.linspace(reach / _NROTATION, reach, _NROTATION)
        speed = np.asarray(bound[rotation](radii), dtype=float)
        incl = np.radians(np.asarray(
            bound[orientation](radii, 'incl'), dtype=float))
    except (ValueError, TypeError, RuntimeError):
        return None
    vsys = _first(values, frame.vsys)
    line = _axis_line(observation, galaxy, vsys)
    if line is None:
        return None
    projected = speed * np.sin(incl)
    positions = np.concatenate([-radii[::-1], radii])
    velocities = np.concatenate(
        [vsys - projected[::-1], vsys + projected])
    kept = np.isfinite(velocities)
    return Rotation(
        positions[kept].tolist(), line.on_axis(velocities[kept]).tolist())


def _merits(
        setup: gbkfit.setup.Setup, evaluation: gbkfit.setup.SetupEvaluation
) -> Merits | None:
    """
    Return the merits of the last evaluation of a setup (see Merits), or
    None if it has no objective (no observation has data).
    """
    objective = setup.objective()
    if objective is None or evaluation.objective is None:
        return None
    group = setup.group()
    statistics = objective.statistics(
        evaluation.objective, len(setup.params().free_elements()))
    each = objective.observation_reduced_chi2()
    return Merits(
        statistics.reduced_chi2,
        [(group.observation_label(i), each.get(i, np.nan))
         for i in range(group.nobservations())])


def _shifted(
        galaxy: Galaxy, values: Mapping[str, Any],
        shift: tuple[float, float] | None
) -> dict[str, Any]:
    """
    Return the values of the parameters of a galaxy moved on the sky by
    a shift (x, y; arcsec), if given: the centre of each of its
    components (of every ring, of a vector) moved by it, once for a
    centre that several share.
    """
    moved = dict(values)
    if shift is None:
        return moved
    names = set()
    for index in range(len(galaxy.components())):
        frame = galaxy.component_frame_params(index)
        for name, delta in ((frame.x, shift[0]), (frame.y, shift[1])):
            if name is None or name in names:
                continue
            names.add(name)
            value = np.asarray(moved[name], dtype=float) + delta
            moved[name] = float(value) if value.ndim == 0 else value
    return moved


def _oriented(galaxy: Galaxy, values: dict[str, Any], view: View) -> dict:
    """
    Return the values of a galaxy seen in a view: turned as a whole
    (see _turn), every ring of every component with an orientation (a
    posa and an incl) turned with it, so that warps and the angles
    between components keep. The centres stay: its components share one
    (see GalaxyStage).
    """
    turn = _turn(galaxy, values, view)
    if turn is None:
        return values
    values = dict(values)
    for names in dict.fromkeys(_orientations(galaxy)):
        posa, incl = np.broadcast_arrays(*(
            np.asarray(values[name], dtype=float) for name in names))
        turned = _plane_angles(plane_frame(posa, incl) @ turn.T)
        values.update(zip(names, turned))
    return values


def _orientations(galaxy: Galaxy) -> list[tuple[str, str]]:
    """
    Return the names of the posa and the incl of each component of a
    galaxy that has an orientation, in their order.
    """
    return [
        (frame.posa, frame.incl) for frame in (
            galaxy.component_frame_params(index)
            for index in range(len(galaxy.components())))
        if frame.posa is not None and frame.incl is not None]


def _turn(
        galaxy: Galaxy, values: Mapping[str, Any], view: View
) -> np.ndarray | None:
    """
    Return the turn of the sky (a rotation, 3 by 3, of x, y and the line
    of sight) that shows a galaxy in a view, at the values of its
    parameters: that which takes its reference plane (the first ring of
    its first component with an orientation) face-on or edge-on; None in
    the view of the sky, or without an orientation.
    """
    oriented = _orientations(galaxy)
    if view == 'sky' or not oriented:
        return None
    reference = plane_frame(*(
        np.ravel(np.asarray(values[name], dtype=float))[0]
        for name in oriented[0]))
    # Sky to plane: frame @ sky, so the frame of a plane turned is
    # frame @ turn.T
    return plane_frame(*_ORIENTATIONS[view]).T @ reference


def _plane_angles(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the position angles and inclinations (degrees) of planes of
    the given turns of the sky (see plane_frame): those of their
    normals, and the position angle of the major axis of a face-on one.
    A rotation that also turns a plane within itself (a ring turned with
    a galaxy, not its reference plane) keeps its plane, not that turn.
    """
    normal = frames[..., 2, :]
    incl = np.degrees(np.arccos(np.clip(normal[..., 2], -1.0, 1.0)))
    tilted = np.hypot(normal[..., 0], normal[..., 1]) > 1e-12
    posa = np.degrees(np.where(
        tilted, np.arctan2(normal[..., 1], normal[..., 0]),
        np.arctan2(-frames[..., 0, 0], frames[..., 0, 1])))
    return posa, incl


def _placing_component(galaxy: Galaxy) -> int | None:
    """
    Return the index of the component that places a galaxy on the sky:
    its first with an orientation (its components share one), or its
    first; None without components.
    """
    indices = range(len(galaxy.components()))
    oriented = [
        index for index in indices
        if galaxy.component_frame_params(index).posa is not None]
    return next(iter(oriented or indices), None)


def _placing_frame(galaxy: Galaxy) -> Any:
    """
    Return the parameters of the frame that places a galaxy on the sky
    (see gbkfit.model.Galaxy.component_frame_params), those of the
    component that places it (see _placing_component); None without
    components.
    """
    index = _placing_component(galaxy)
    return None if index is None else galaxy.component_frame_params(index)


def _centre(
        galaxy: Galaxy, values: Mapping[str, Any]
) -> tuple[float, float]:
    """
    Return the centre of a galaxy on the sky (x, y; arcsec), about which
    it turns (see _turn and _placing_frame): the origin, of one without
    a centre.
    """
    frame = _placing_frame(galaxy)
    if frame is None:
        return 0.0, 0.0
    x, y = _first(values, frame.x), _first(values, frame.y)
    return (0.0, 0.0) if x is None or y is None else (x, y)


def _vsys(galaxy: Galaxy, values: Mapping[str, Any]) -> float | None:
    """
    Return the systemic velocity of a galaxy (km/s; see _placing_frame),
    if it has one.
    """
    frame = _placing_frame(galaxy)
    return None if frame is None else _first(values, frame.vsys)


def _first(values: Mapping[str, Any], name: str | None) -> float | None:
    """
    Return the value of a parameter, the first of a vector (None: none).
    """
    if name is None:
        return None
    return float(np.ravel(np.asarray(values[name], dtype=float))[0])


def _turned(
        cube: np.ndarray,
        coords: Any,
        turn: np.ndarray | None,
        centre: np.ndarray
) -> np.ndarray:
    """
    Return a cube of the sky (z, y, x, of the coordinates of its grid;
    the model measures each axis from its reference pixel) turned about
    a centre by a turn of the sky (see _turn), on the same grid: each
    voxel the trilinear interpolation of the cube where the turn takes
    it from; 0 beyond it. The cube itself without a turn.
    """
    if turn is None:
        return cube
    step = np.asarray(coords.step[:3], dtype=float)
    rpix = np.asarray(coords.rpix[:3], dtype=float)
    shape = cube.shape[::-1]
    # The positions of the voxels, x, y and z, from the centre
    axes = [(np.arange(n) - rpix[a]) * step[a] - centre[a]
            for a, n in enumerate(shape)]
    x, y, z = np.meshgrid(*axes, indexing='ij')
    turned = np.stack((x, y, z), axis=-1) @ turn
    source = [
        (turned[..., a] + centre[a]) / step[a] + rpix[a] for a in range(3)]
    values = scipy.ndimage.map_coordinates(
        cube, [source[2].T, source[1].T, source[0].T], order=1,
        mode='constant', cval=0.0, prefilter=False)
    return values


def _maps(galaxy: Galaxy, extras: Extras) -> dict[str, np.ndarray]:
    """
    Return the maps of the components of a galaxy from the extra outputs
    of its ideal observations, and those of all of them: their total
    light, as its dust dims it, and their velocities and dispersion
    weighted by the light of those that have them; NaN where there is no
    light.
    """
    maps: dict[str, np.ndarray] = {}
    sums: dict[str, np.ndarray] = {}
    weights = None
    total = None
    for i, component in enumerate(galaxy.components()):
        # The label of the component in the extras
        name = component.label(i)
        own = {}
        for key, names in _MAPS.items():
            found = [x for extra in names for x in extras
                     if x.name == extra and x.ids.get('component') == name]
            if found:
                own[key] = np.asarray(found[0].value.data, dtype=float)
        if 'light' not in own:
            continue
        light = own['light']
        if light.ndim == 3:
            own = {key: _projected(value, light) if key != 'light'
                   else value.sum(axis=0) for key, value in own.items()}
            light = own['light']
        total = light if total is None else total + light
        dark = ~(np.abs(light) > 0)
        for key, value in own.items():
            maps[f'{name}/{key}'] = value if key == 'light' \
                else np.where(dark, np.nan, value)
        if 'velocity' in own:
            weight = np.abs(light)
            weights = weight if weights is None else weights + weight
            for key in ('velocity', 'vx', 'vy', 'dispersion'):
                if key in own:
                    value = np.nan_to_num(own[key]) * weight
                    sums[key] = value if key not in sums else sums[key] + value
    if total is not None:
        maps['light'] = total
    if weights is not None:
        dark = ~(weights > 0)
        for key, value in sums.items():
            maps[key] = np.where(
                dark, np.nan, value / np.where(dark, 1, weights))
    return maps


def _projected(value: np.ndarray, light: np.ndarray) -> np.ndarray:
    """
    Return a map of a 3d grid (z, y, x) projected along the line of
    sight, weighted by the light of each voxel.
    """
    weight = np.abs(light)
    total = weight.sum(axis=0)
    return np.where(
        total > 0, (np.nan_to_num(value) * weight).sum(axis=0)
        / np.where(total > 0, total, 1), np.nan)


def _bands(
        galaxy: Galaxy,
        space: ParamSpace,
        own: Callable[[Mapping[str, Any]], dict[str, Any]],
        radius: float,
        functions: GalaxyFunctions,
        table: Any,
        samples: int,
        names: list[str]
) -> tuple[dict[str, list[float | None]], dict[str, list[float | None]],
           int]:
    """
    Return the bands of curves of a galaxy (see RunCurves: by name,
    their 16th and 84th percentiles at each radius, and the number of
    samples) of samples of a posterior (an astropy Table of a column for
    each element, and of the weights of the samples, if any; none: no
    bands), at most the given number, at even steps of the weight of
    those before them (evenly spread, if of equal weights): each the
    values of the free elements of the space, and of its solved ones, at
    a row (those of the galaxy by its own names, see own).
    """
    if table is None or not _samples_space(table, space):
        return {}, {}, 0
    rows, times = _spread_rows(table, samples)
    stacks: dict[str, list[list[float]]] = {name: [] for name in names}
    for row, ntimes in zip(rows, times):
        values = _sampled_values(table, space, row)
        sample, _ = _curves(galaxy, own(values), radius, functions)
        for name in names:
            if name in sample:
                curve = [np.nan if v is None else v for v in sample[name]]
                stacks[name].extend([curve] * ntimes)
    low, high = {}, {}
    for name, stack in stacks.items():
        if stack:
            quantiles = weighted_quantiles(np.asarray(stack), _BAND)
            low[name] = _listed(quantiles[0])
            high[name] = _listed(quantiles[1])
    return low, high, len(rows)


def _samples_space(table: Any, space: ParamSpace) -> bool:
    """
    Return whether a table has samples of the free elements of a space.
    """
    return len(table) > 0 and all(
        name in table.colnames for name in space.free_elements())


def _spread_rows(table: Any, count: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the rows of at most the given number of the samples of a
    table, at even steps of the weight of those before them (evenly
    spread, if of equal weights), and how many times each is drawn (more
    than once, of much weight).
    """
    weights = (
        np.asarray(table['weight'], float) if 'weight' in table.colnames
        else np.ones(len(table)))
    before = np.cumsum(weights)
    count = min(count, len(table))
    return np.unique(
        np.searchsorted(
            before, (np.arange(count) + 0.5) / count * before[-1]),
        return_counts=True)


def _sampled_values(
        table: Any, space: ParamSpace, row: int) -> Mapping[str, Any]:
    """
    Return the values of the parameters of a space at a sample, a row of
    a table of its free elements, and of its solved ones, if it has
    them.
    """
    solved = [name for name in space.solves() if name in table.colnames]
    return space.evaluate(
        {name: float(table[name][row]) for name in space.free_elements()},
        {name: float(table[name][row]) for name in solved})


def _halo_scales(
        galaxy: Galaxy, values: Mapping[str, Any],
        functions: GalaxyFunctions | None = None
) -> list[HaloScale]:
    """
    Return the scales of the halos of a galaxy (none, if its functions
    cannot be evaluated: its curves say why); of its functions planned,
    if given (else planned here).
    """
    try:
        functions = functions or galaxy.plan_functions()
        halos = functions.halo_scales()
        bound = functions.bind(values) if halos else {}
    except (ValueError, TypeError, RuntimeError):
        return []
    return [
        HaloScale(
            halo, name, gbkfit.units.format_unit(unit),
            *_listed([float(bound[name])]))
        for halo, scales in halos.items() for name, unit in scales.items()]


def _fitted_halos(
        galaxy: Galaxy,
        space: ParamSpace,
        own: Callable[[Mapping[str, Any]], dict[str, Any]],
        functions: GalaxyFunctions,
        record: gbkfit.outputs.Run
) -> list[HaloScale]:
    """
    Return the scales of the halos of a galaxy of a fit, as the page
    gives its parameters: of a bootstrap or of a fit of one solution,
    those of the best fit, with half their 16th to 84th percentiles over
    its samples (the refits, or the Laplace samples) as their errors; of
    a posterior, its median, with these percentiles as its errors; own:
    the values of the galaxy, by its own names, of those of the space.
    """
    scales = _halo_scales(galaxy, own(space.reference()), functions)
    kind = next((k for k in _SAMPLES if record.products(k)), None)
    if not scales or kind is None:
        return scales
    table = record.read(record.products(kind)[0])
    if not _samples_space(table, space):
        return scales
    drawn: dict[str, list[float]] = {scale.name: [] for scale in scales}
    for row, ntimes in zip(*_spread_rows(table, _NHALO)):
        try:
            values = own(_sampled_values(table, space, row))
        except ParamEvaluationError:
            continue
        for scale in _halo_scales(galaxy, values, functions):
            if scale.value is not None:
                drawn[scale.name].extend([scale.value] * ntimes)
    for scale in scales:
        if scale.value is None or not drawn[scale.name]:
            continue
        low, median, high = np.quantile(
            drawn[scale.name], (_BAND[0], 0.5, _BAND[1]))
        # (one that no free parameter changes has no errors)
        if high - low <= 1e-9 * abs(median):
            continue
        if kind == 'posterior':
            scale.value = float(median)
            scale.below, scale.above = float(median - low), float(high - median)
        else:
            scale.below = scale.above = float(high - low) / 2
    return scales


def _curves(
        galaxy: Galaxy, values: Mapping[str, Any], radius: float | None,
        functions: GalaxyFunctions | None = None
) -> tuple[dict[str, list[float]], list[str]]:
    """
    Return the curves of a galaxy from just off its centre to its
    largest radius (arcsec; None: _MASS_REACH kpc, of a galaxy of mass
    alone, or _FIELD arcsec without a distance): 'radius', and each of
    its functions of radii at them (e.g. the rotation of a disk; those
    of its mass, of radii in kpc, at the same radii on the sky), with
    the problems of those that failed: of a component, its speeds along
    each direction it has traits along (e.g. 'speed_gas:rad'), and its
    dispersion along each direction if it is not isotropic
    (e.g. 'dispersion_gas:tan'), and its position angle and inclination
    ('orientation_gas:posa', 'orientation_gas:incl'); of its functions
    planned, if given (else planned here).
    """
    problems = []
    try:
        bound = (functions or galaxy.plan_functions()).bind(values)
    except (ValueError, TypeError, RuntimeError) as e:
        bound, problems = {}, [error_message(e)]
    kpc = bound.get('kpc_per_arcsec')
    if radius is None:
        radius = _MASS_REACH / kpc if kpc else _FIELD
    radii = np.linspace(radius / _NCURVE, radius, _NCURVE)
    curves = dict(radius=radii.tolist())
    for name, function in bound.items():
        units = GalaxyFunctions.radial_units(name)
        if units is None:
            continue
        in_kpc = units[1].is_equivalent('kpc')
        if in_kpc and kpc is None:
            continue
        at = radii * kpc if in_kpc else radii
        family = GalaxyFunctions.family(name)
        if family == 'orientation':
            for which in ('posa', 'incl'):
                curves[f'{name}:{which}'] = _listed(
                    np.asarray(function(at, which), dtype=float))
            continue
        if family == 'speed':
            for direction in GalaxyFunctions.directions(name):
                try:
                    result = np.asarray(function(at, direction), dtype=float)
                except (ValueError, TypeError, RuntimeError) as e:
                    problems.append(f"{name}: {error_message(e)}")
                    break
                # Of the directions it moves along, where it is
                # defined
                if np.any((result != 0) & np.isfinite(result)):
                    curves[f'{name}:{direction}'] = _listed(result)
            continue
        try:
            result = np.asarray(function(at), dtype=float)
        except ValueError as e:
            # The dispersion of a disk that is not isotropic, along
            # each direction
            if family != 'dispersion':
                problems.append(f"{name}: {error_message(e)}")
                continue
            for direction in GalaxyFunctions.directions(name):
                curves[f'{name}:{direction}'] = _listed(
                    np.asarray(function(at, direction), dtype=float))
            continue
        except (TypeError, RuntimeError) as e:
            problems.append(f"{name}: {error_message(e)}")
            continue
        curves[name] = _listed(result)
    return curves, problems


def _listed(values: np.ndarray) -> list[float | None]:
    """Return values as a list, None where they are not finite."""
    return [float(v) if math.isfinite(v) else None for v in values]


def _extra_values(value: Any) -> np.ndarray | None:
    """
    Return the array of an extra output (of data on a grid, or an
    array), or None if it is not one (e.g. a table).
    """
    data = getattr(value, 'data', value)
    return data if isinstance(data, np.ndarray) and data.ndim >= 1 else None


def _extra_unit(value: Any) -> str:
    """
    Return the unit of an extra output as text, '' if none is known.
    """
    unit = getattr(value, 'unit', None)
    return '' if unit is None else gbkfit.units.format_unit(unit)


def _current_texts(filename: str) -> dict[str, str] | None:
    """
    Return the text of a configuration file in the current version of
    the format, by its name, if its section version is of an older one
    (e.g. the best fit of an older run: a whole configuration, without
    pieces of its project, as its project is migrated without it;
    see gbkfit.migration); None if it is of the current one, has none
    (e.g. a setup of a project, of the version of its project), or
    cannot be read (its reading then says why).
    """
    try:
        with open(filename, encoding='utf-8') as f:
            config = ruamel.yaml.YAML(typ='safe').load(f)
    except (OSError, ruamel.yaml.YAMLError):
        return None
    if not isinstance(config, dict) \
            or config.get('version') in (None, FORMAT_VERSION):
        return None
    gbkfit.migration.migrate(config)
    # As plain values: the rules may give sequences of their own
    return {filename: config_text(config)}
