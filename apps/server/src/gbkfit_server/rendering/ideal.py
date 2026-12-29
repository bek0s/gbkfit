"""
Galaxies evaluated through ideal observations (see evaluate_galaxy):
fine pixels, no PSF, LSF or noise.
"""

import dataclasses
from typing import Any

import gbkfit.model
import gbkfit.units
from gbkfit.model import Component, Extras, Galaxy, orbit_weights
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit_server.describe.parameters import param_values
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Point
from gbkfit_server.scene.lines import emits_lines, moving_lines
from gbkfit_server.workspace.drafts import GalaxyDraft
from gbkfit_server.workspace.subjects import GalaxyView

from .context import RenderContext
from .field import field_width, galaxy_centre, load_galaxy, reference_pixel
from .orientation import oriented_values


__all__ = [
    'EvaluatedGalaxy',
    'NoLight',
    'component_names',
    'evaluate_galaxy',
    'lines_cube_options'
]


# The band that a continuum in every band is drawn in: that of the
# optical depths of dust (see ExtinctionLaw)
_V = gbkfit.model.Band('V', '0.55 um')


class NoLight(Invalid):
    """
    A galaxy that emits no light (e.g. of mass alone): nothing to map.
    """


@dataclasses.dataclass
class EvaluatedGalaxy:
    """
    A galaxy evaluated through its ideal observations
    (see evaluate_galaxy): the galaxy, the values of its parameters,
    the extra outputs of the evaluation, the size of its pixels and the
    centre of its field on the sky (x, y; arcsec).
    """
    galaxy: Galaxy
    values: dict[str, Any]
    extras: Extras
    step: float
    centre: Point


def evaluate_galaxy(
        context: RenderContext, draft: GalaxyDraft, view: GalaxyView,
        size: int, field: float | None = None, centre: Point | None = None
) -> EvaluatedGalaxy:
    """
    Evaluate a galaxy through its ideal observations (see _stand_ins).

    Parameters
    ----------
    context : RenderContext
        What it is evaluated with.
    draft : GalaxyDraft
        The galaxy, and the values of its parameters.
    view : GalaxyView
        The side that it is seen from.
    size : int
        The pixels across.
    field : float, optional
        The width of the field, arcsec; by default as wide as the
        galaxy.
    centre : tuple of float, optional
        That of the field, x and y as the model measures them, arcsec;
        by default that of the galaxy.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy or the values are not valid, or it cannot be
        evaluated (e.g. it has no component that emits light).
    """
    context.tell('setting up')
    galaxy, radius = load_galaxy(context, draft.project, draft.content)
    step = (field_width(radius) if field is None else field) / size
    # The mistakes of the options and of the values, and what the
    # model cannot evaluate of them
    with input_errors():
        values = param_values(galaxy, draft.values)
        centre = centre or galaxy_centre(galaxy, values)
        group = _stand_ins(
            galaxy, size, step, reference_pixel(size, step, centre))
        if group is None:
            raise NoLight("the galaxy has no component that emits light")
        plan = group.plan(context.driver)
        extras = Extras()
        context.tell('evaluating')
        plan.model_h(oriented_values(galaxy, values, view), extras)
    return EvaluatedGalaxy(galaxy, values, extras, step, centre)


def _stand_ins(
        galaxy: Galaxy, size: int, step: float, rpix: list[float]
) -> ObservationGroup | None:
    """
    Return the group of the ideal observations of a galaxy, which its
    maps come from (see component_maps), of size pixels of the given
    step and reference pixel; None if it has no component that emits
    light. Each component is seen by the one that shows all of it: those
    that emit lines and move by a cube (see lines_cube_options), those
    of still lines by an image of lines, the stars that move by a cube
    of their velocities (LOSVD), and the rest that emit in bands by an
    image (still, or stars on orbits whose weights are solved, whose
    velocities a cube does not see; see ObservationSky.orbit_stars),
    each in its own band (see _own_band), where dust of an extinction
    law dims it. Each is evaluated along the line of sight as what it
    sees needs (see Scene.evaluation of gbkfit.model).
    """
    moving = moving_lines(galaxy)
    lines = [c for c in galaxy.components() if emits_lines(c)]
    still_lines = [c for c in lines if not c.moves()]
    # The components of a continuum, by their band and whether they move
    stars, still = {}, {}
    for component in galaxy.components():
        if (band := _own_band(component)) is not None:
            of = stars if _moving_stars(component) else still
            of.setdefault(band.name(), (band, []))[1].append(component)
    infos, seen = [], []
    if moving:
        infos.append(lines_cube_options(moving, size, step, rpix))
        seen.append(component_names(galaxy, moving))
    if still_lines:
        infos.append(_grid_of(
            dict(type='pixel_brightness', tracer=dict(type='lines')),
            size, step, rpix))
        seen.append(component_names(galaxy, still_lines))
    for band, components in stars.values():
        infos.append(_grid_of(dict(
            type='pixel_spectra', tracer=dict(type='losvd', band=band.dump()),
            spectral=dict(size=2, step=100, convention='relativistic')),
            size, step, rpix))
        seen.append(component_names(galaxy, components))
    for band, components in still.values():
        infos.append(_grid_of(dict(
            type='pixel_brightness',
            tracer=dict(type='continuum', band=band.dump())),
            size, step, rpix))
        seen.append(component_names(galaxy, components))
    if not infos:
        return None
    return ObservationGroup(
        [galaxy], observation_parser.load(infos), seen=seen)


def lines_cube_options(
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
    named = bands.items()
    return _V if named is None else named[0]


def _moving_stars(component: Component) -> bool:
    """
    Check whether the stars of a component that emits in bands move, as
    a cube of their velocities (LOSVD) sees them: not on orbits whose
    weights are solved (see ObservationSky.orbit_stars).
    """
    return component.moves() and orbit_weights(component) is None


def component_names(
        galaxy: Galaxy, components: list[Component]
) -> list[str] | None:
    """
    Return the names of components of a galaxy, as the option seen of
    its group names them (see ObservationGroup); None for a galaxy of
    one component, which needs no name.
    """
    if len(galaxy.components()) == 1:
        return None
    return [
        name for component in components
        if (name := component.name()) is not None]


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
