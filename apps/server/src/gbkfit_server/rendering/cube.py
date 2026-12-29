"""
The cube of a galaxy, of its components that emit lines, through an
ideal cube of channels that hold their light (see GalaxyCube).
"""

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import astropy.units
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from gbkfit.grid import VelocityConvention, doppler
from gbkfit.model import Extras
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit.outputs import Output
from gbkfit_server.describe.parameters import param_values
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.scene.cube_lines import lines_in_cube
from gbkfit_server.scene.lines import moving_lines
from gbkfit_server.scene.placement import (
    Placement,
    PlacementInfo,
    galaxy_values,
    placement_of,
)
from gbkfit_server.scene.rotation import Rotation, RotationInfo, major_rotation
from gbkfit_server.views.cube import Cube
from gbkfit_server.workspace.reader import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyAlone

from .context import RenderContext
from .evaluated import Evaluated, evaluated_through, items_of
from .field import galaxy_centre, load_galaxy, reference_pixel
from .ideal import component_names, lines_cube_options
from .maps import GalaxyRenderRequest, component_maps
from .orientation import oriented_values
from .request import galaxy_title


__all__ = [
    'CubeAxis',
    'CubeRenderInfo',
    'GalaxyCube',
    'GalaxyCubeRequest',
    'evaluate_alone'
]


# The most channels of a cube, the light of its lines beyond their mean
# velocities that its channels hold (this many times their dispersion),
# and its channels without any (km/s)
_NCHANNELS = 128
_SIGMAS = 4
_NO_VELOCITIES = (-300.0, 300.0)


class CubeRenderInfo(BaseModel):
    """
    The cube of a galaxy rendered (see Renders.cube): the path the views
    of cubes take it at (its array 0; kept for a while, see Views.put),
    its shape in the order of the model (nx, ny, nchannels), the unit of
    the coordinates of its channels (km/s), the size of its pixels
    (arcsec), where the galaxy is for it, and its rotation along its
    major axis (null if it has none), as of a setup's observation (see
    ObservedInfo).
    """
    path: str
    shape: list[int]
    unit: str
    step: float
    placement: PlacementInfo
    rotation: RotationInfo | None = None


@dataclasses.dataclass
class GalaxyCube:
    """
    The cube of a galaxy rendered (see GalaxyCubeRequest): the cube,
    where the galaxy is for it (see Placement), and its rotation along
    its major axis (see Rotation; None if it has none), as a setup's
    observation of a cube gives them (see SetupObservedRequest).
    """
    cube: Cube
    placement: Placement
    rotation: Rotation | None


@dataclasses.dataclass(frozen=True)
class GalaxyCubeRequest:
    """
    The cube of a galaxy to render, asked for as its maps are: over a
    field about it, as wide as it.
    """
    galaxy: GalaxyRenderRequest

    @property
    def title(self) -> str:
        return f"{galaxy_title(self.galaxy.label)}, cube {self.galaxy.view}"

    def render(self, context: RenderContext) -> GalaxyCube:
        """Render the cube (see evaluate_alone)."""
        asked = self.galaxy
        evaluated = evaluate_alone(context, GalaxyAlone(
            project=asked.project, content=asked.galaxy,
            values=asked.properties, view=asked.view, size=asked.size))
        facts = evaluated.facts
        assert facts.sky is not None and facts.spectral_axis is not None
        assert facts.placement is not None
        return GalaxyCube(
            Cube.of(
                evaluated.items['spectra']['model'].array,
                np.array(facts.spectral_axis.values), 'km/s',
                facts.sky.pixel_scale[0]),
            facts.placement, facts.rotation)


def evaluate_alone(context: RenderContext, subject: GalaxyAlone) -> Evaluated:
    """
    Evaluate the components of a galaxy that emit lines through an ideal
    cube of the pixels of its maps, about it, whose channels of
    velocities (km/s; of the rest of the first line named, if any) hold
    their light: the velocities of its maps, each within _SIGMAS times
    its dispersion, of each line, at its redshift (see _cube_axis; at
    most _NCHANNELS channels, of a round width).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy is not valid, or has no component that emits lines
        and moves.
    """
    size = subject.size
    context.tell('setting up')
    project = context.workspace.open_project(subject.project)
    with input_errors():
        resolved = resolve_pieces(
            project, dict(galaxies=[subject.content]))
    galaxy, _, step = load_galaxy(
        context, subject.project, resolved.config['galaxies'][0], size)
    with input_errors():
        moving = moving_lines(galaxy)
        if not moving:
            raise Invalid(
                "the galaxy has no component that emits lines and "
                "moves: a cube sees lines at their velocities")
        values = oriented_values(
            galaxy, param_values(galaxy, subject.values), subject.view)
        rpix = reference_pixel(size, step, galaxy_centre(galaxy, values))

        def through(channels: dict[str, Any] | None) -> ObservationGroup:
            # The galaxy through an ideal cube of some channels
            return ObservationGroup(
                [galaxy], observation_parser.load([
                    lines_cube_options(moving, size, step, rpix, channels)]),
                seen=[component_names(galaxy, moving)])
        extras = Extras()
        context.tell('evaluating the maps')
        through(None).plan(context.driver).model_h(values, extras)
        axis = _cube_axis(galaxy.redshift(), moving)
        low, high = map(float, axis.on_channels(
            _velocity_range(component_maps(galaxy, extras))))
        offsets = _line_offsets(moving)
        low, high = low + min(offsets), high + max(offsets)
        width = _round_width((high - low) / (_NCHANNELS - 1))
        low = math.floor(low / width) * width
        nchannels = min(_NCHANNELS, math.ceil((high - low) / width) + 1)
        group = through(dict(size=nchannels, step=width, rpix=0, rval=low))
        context.tell('evaluating the cube')
        data = group.plan(context.driver).model_h(values)[0]
    seen, own = group.observations()[0], galaxy_values(group, 0, values)
    outputs = {
        item: Output(
            item, 'model', seen.output(np.array(found.data)),
            dict(item=item))
        for item, found in data.items()}
    return evaluated_through(
        seen, items_of(seen, outputs), resolved.files, [],
        lines=lines_in_cube(seen, galaxy, own),
        placement=placement_of(galaxy, own, seen),
        rotation=major_rotation(galaxy, own, seen))


def _velocity_range(maps: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """
    Return the velocities (km/s) that hold the light of the maps of a
    galaxy (see component_maps): those of each component, each within
    _SIGMAS times its dispersion; _NO_VELOCITIES if it has none.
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
    its cube (see lines_cube_options), as its lines are placed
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
        rest.to(astropy.units.Hz, astropy.units.spectral()).value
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
