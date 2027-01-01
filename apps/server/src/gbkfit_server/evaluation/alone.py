"""
The evaluation of a galaxy alone, without an observation (see
evaluate_alone). The components that emit lines are seen through an
ideal cube, whose channels cover all their light. A worker keeps the
loaded galaxy for other values of its parameters (see LoadedAlone).
"""

import dataclasses
import math
from collections.abc import Iterable, Mapping
from typing import Any

import astropy.units
import numpy as np
import numpy.typing as npt

from gbkfit.config import paths_relative_to
from gbkfit.grid import VelocityConvention, doppler
from gbkfit.model import galaxy_parser
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit.outputs import Output
from gbkfit.project import Project
from gbkfit_server.drawing.field import (
    field_width,
    galaxy_centre,
    values_of,
)
from gbkfit_server.drawing.ideal import (
    component_names,
    draw_strips,
    lines_cube_options,
)
from gbkfit_server.drawing.maps import MapOf, component_maps
from gbkfit_server.drawing.orientation import seen_from
from gbkfit_server.drawing.pixels import IdealPixels
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import key_of
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.lines import moving_lines
from gbkfit_server.scene.param_values import group_values
from gbkfit_server.scene.placement import placement_of
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.scene.rotation import major_rotation
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyAlone

from .evaluated import (
    Evaluated,
    EvaluatedModel,
    items_of,
)


__all__ = [
    'LoadedAlone',
    'alone_key',
    'evaluate_alone',
    'load_alone'
]


# The most channels of a cube. How far the channels reach beyond the
# velocities of the lines, in units of the velocity dispersion. The
# range of the channels if there is no light (km/s).
_NCHANNELS = 128
_SIGMAS = 4
_NO_VELOCITIES = (-300.0, 300.0)


class LoadedAlone(EvaluatedModel):
    """
    A loaded galaxy. It can be evaluated at any values of its parameters
    and from any side.

    Parameters
    ----------
    project : Project
        The project of the galaxy.
    subject : GalaxyAlone
        The galaxy, by its name or by its options.

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    radius : float
        The largest radius of the galaxy, in arcsec.
    moving : list of Component
        The components that emit lines and move.

    Raises
    ------
    ConfigError
        If the galaxy is not valid.
    Invalid
        If the galaxy has no component that emits lines and moves.
    """

    def __init__(self, project: Project, subject: GalaxyAlone):
        resolved = resolve_pieces(project, dict(galaxies=[subject.content]))
        super().__init__(resolved.files)
        with paths_relative_to(project.path):
            self.galaxy = galaxy_parser.load(resolved.config['galaxies'][0])
        self.radius = largest_radius(self.galaxy)
        self.moving = moving_lines(self.galaxy)
        if not self.moving:
            raise Invalid(
                "the galaxy has no component that emits lines and "
                "moves: a cube sees lines at their velocities")


def alone_key(subject: GalaxyAlone) -> str:
    """
    Return the key of a galaxy that is evaluated alone (see RenderTask).
    It does not depend on the values of the parameters, nor on the side
    that the galaxy is seen from.
    """
    return key_of(
        'alone', **subject.model_dump(
            mode='json', include={'project', 'content'}))


def load_alone(context: RenderContext, subject: GalaxyAlone) -> LoadedAlone:
    """
    Return a galaxy to evaluate alone. It is loaded if the worker does
    not keep it.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy is not valid, or has no component that emits lines
        and moves.
    """
    project = context.workspace.open_project(subject.project)
    with input_errors():
        return context.loaded(
            alone_key(subject), lambda: LoadedAlone(project, subject))


def evaluate_alone(
        context: RenderContext, loaded: LoadedAlone, subject: GalaxyAlone
) -> Evaluated:
    """
    Evaluate the components of a galaxy that emit lines, through an
    ideal cube around the galaxy.

    The cube has the same pixels as the maps of the galaxy. Its channels
    are velocities (km/s) relative to the rest of the first line that
    the galaxy names, if any (see _cube_axis). The range of the channels
    comes from the maps of the galaxy: it covers all lines at all
    velocities, and _SIGMAS times the velocity dispersion on each side.
    There are at most _NCHANNELS channels, and their width is a round
    number.

    Raises
    ------
    Invalid
        If a value of a parameter is not valid.
    """
    moving = loaded.moving
    values, value_files = values_of(context, subject, loaded.galaxy)
    with input_errors():
        galaxy = seen_from(loaded.galaxy, values, subject.view)
        field = IdealPixels.square(
            galaxy, loaded.radius, subject.size, field_width(loaded.radius),
            galaxy_centre(galaxy, values))

        def through(
                pixels: IdealPixels, channels: dict[str, Any] | None = None
        ) -> ObservationGroup:
            # The galaxy with an ideal cube as its observation. The maps
            # do not depend on the channels, which can then be None.
            return ObservationGroup(
                [galaxy], observation_parser.load([
                    lines_cube_options(moving, channels) | pixels.options()]),
                seen=[component_names(galaxy, moving)])
        context.tell('evaluating the maps')
        strips = draw_strips(
            context, field, through, values,
            lambda extras: component_maps(galaxy, extras))
        axis = _cube_axis(galaxy.redshift(), moving)
        low, high = map(float, axis.on_channels(_velocity_range(strips)))
        offsets = _line_offsets(moving)
        low, high = low + min(offsets), high + max(offsets)
        width = _round_width((high - low) / (_NCHANNELS - 1))
        low = math.floor(low / width) * width
        nchannels = min(_NCHANNELS, math.ceil((high - low) / width) + 1)
        group = through(
            field, dict(size=nchannels, step=width, rpix=0, rval=low))
        context.tell('evaluating the cube')
        data = group.plan(context.driver).model_h(
            group_values(group, values))[0]
    [seen] = group.observations()
    outputs = {
        item: Output(
            item, 'model', seen.output(np.array(found.data)),
            dict(item=item))
        for item, found in data.items()}
    return Evaluated.of(
        seen, items_of(seen, outputs), loaded.files + value_files, [],
        lines=lines_in_cube(seen, galaxy, values),
        placement=placement_of(galaxy, values, seen),
        rotation=major_rotation(galaxy, values, seen))


def _velocity_range(
        strips: Iterable[Mapping[MapOf, np.ndarray]]) -> tuple[float, float]:
    """
    Return the lowest and the highest velocity (km/s) of the light of a
    galaxy, from the maps of its components (see component_maps) in each
    strip of the field. Each velocity counts with _SIGMAS times its
    dispersion on each side. Return _NO_VELOCITIES if the maps have no
    velocities.
    """
    lows, highs = [], []
    for maps in strips:
        for (component, quantity), velocity in maps.items():
            if quantity != 'velocity':
                continue
            dispersion = maps.get(MapOf(component, 'dispersion'))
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
class _CubeAxis:
    """
    The relation between the velocities of a galaxy and the spectral
    axis of its cube (see _cube_axis). The velocities of the galaxy are
    its systemic velocity and its motions. Light of the velocity v
    appears at the Doppler factor shift D(v).

    Attributes
    ----------
    convention : VelocityConvention
        The convention of the velocities of the axis.
    shift : float
        The 1 + z of the lines at a systemic velocity of 0 (see
        LinePlacement).
    """
    convention: VelocityConvention
    shift: float

    def on_channels(self, velocities: npt.ArrayLike) -> np.ndarray:
        """
        Return the velocities on the axis (km/s) at which light of the
        given velocities of the galaxy (km/s) appears.
        """
        return self.convention.velocity(
            self.shift * doppler(np.asarray(velocities, dtype=float)))


def _cube_axis(redshift: float, components: list[Any]) -> _CubeAxis:
    """
    Return the relation between the velocities of a galaxy and the
    spectral axis of its cube (see lines_cube_options). It is the same
    as the placement of the lines by the library (see LinePlacement and
    Lines.factors).

    If the components name lines, the shift is the 1 + z of the
    redshift, and the convention is that of the rest of the first line
    (see VelocityConvention). If they name none, there is one line at
    the rest of the axis. The redshift does not matter then, and the
    velocities of the axis are relativistic.
    """
    rests = _line_rests(components)
    if not rests:
        return _CubeAxis(VelocityConvention(), 1.0)
    return _CubeAxis(VelocityConvention(rests[0]), 1 + redshift)


def _line_offsets(components: list[Any]) -> list[float]:
    """
    Return the velocities (km/s) of the lines of components relative to
    the first line, in the convention of the rest of the first line (see
    VelocityConvention). Return [0] if the components name no lines.
    """
    rests = _line_rests(components)
    if not rests:
        return [0.0]
    # A rest is a frequency, or a wavelength in vacuum, which has a
    # frequency without the refraction of air
    frequencies = [
        rest.to(astropy.units.Hz, astropy.units.spectral()).value
        for rest in rests]
    return VelocityConvention(rests[0]).velocity_at(frequencies).tolist()


def _line_rests(components: list[Any]) -> list[astropy.units.Quantity]:
    """Return the rests of the lines that components name, in order."""
    return [
        line.rest() for component in components
        for line in component.light().lines().items() or ()]


def _round_width(width: float) -> float:
    """
    Return the smallest round width that is not below the given one. A
    round width is 1, 2 or 5 times a power of 10.
    """
    power = 10 ** math.floor(math.log10(width))
    for lead in (1, 2, 5, 10):
        if lead * power >= width * (1 - 1e-9):
            return lead * power
    return 10 * power
