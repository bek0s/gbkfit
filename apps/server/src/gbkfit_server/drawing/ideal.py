"""
The evaluation of galaxies through ideal observations (see
evaluate_galaxy). An ideal observation has fine pixels, and no PSF, LSF
or noise.
"""

import dataclasses
from typing import Any

import gbkfit.model
import gbkfit.units
from gbkfit.model import Component, Extras, Galaxy, orbit_weights
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Point
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.scene.lines import emits_lines, moving_lines
from gbkfit_server.scene.param_values import group_values
from gbkfit_server.workspace.drafts import GalaxyDraft
from gbkfit_server.workspace.subjects import GalaxyView

from .field import (
    field_width,
    galaxy_centre,
    load_galaxy,
    reference_pixel,
    values_of,
)
from .orientation import oriented_values


__all__ = [
    'EvaluatedGalaxy',
    'NoLight',
    'component_names',
    'evaluate_galaxy',
    'lines_cube_options'
]


# The band for a component that emits a continuum in all bands. The
# optical depths of dust are given in the same band (see ExtinctionLaw).
_V = gbkfit.model.Band('V', '0.55 um')


class NoLight(Invalid):
    """The galaxy emits no light, e.g. because it has only mass."""


@dataclasses.dataclass
class EvaluatedGalaxy:
    """
    A galaxy evaluated through ideal observations (see
    evaluate_galaxy).

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of its parameters, before the galaxy is turned.
    extras : Extras
        The extra outputs of the evaluation.
    step : float
        The size of the pixels, in arcsec.
    centre : Point
        The centre of the field on the sky, in arcsec.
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
    Evaluate a galaxy through ideal observations (see _stand_ins).

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    draft : GalaxyDraft
        The galaxy, and the values of its parameters.
    view : GalaxyView
        The side that the galaxy is seen from.
    size : int
        The number of pixels along each side of the field.
    field : float, optional
        The width of the field, in arcsec. The default is a little more
        than the width of the galaxy.
    centre : tuple of float, optional
        The centre of the field (x, y), in arcsec. The default is the
        centre of the galaxy.

    Raises
    ------
    NotFound
        If the project does not exist.
    NoLight
        If the galaxy has no component that emits light.
    Invalid
        If the galaxy or a value is not valid, or if the galaxy cannot
        be evaluated.
    """
    context.tell('setting up')
    galaxy, radius = load_galaxy(context, draft.project, draft.content)
    step = (field_width(radius) if field is None else field) / size
    values, _ = values_of(context, draft, galaxy)
    # The model can still refuse options and values that are valid alone
    with input_errors():
        centre = centre or galaxy_centre(galaxy, values)
        group = _stand_ins(
            galaxy, size, step, reference_pixel(size, step, centre))
        if group is None:
            raise NoLight("the galaxy has no component that emits light")
        plan = group.plan(context.driver)
        extras = Extras()
        context.tell('evaluating')
        plan.model_h(
            group_values(group, oriented_values(galaxy, values, view)),
            extras)
    return EvaluatedGalaxy(galaxy, values, extras, step, centre)


def _stand_ins(
        galaxy: Galaxy, size: int, step: float, rpix: list[float]
) -> ObservationGroup | None:
    """
    Return a group with ideal observations of a galaxy. The maps of the
    galaxy come from this group (see component_maps). Return None if the
    galaxy has no component that emits light.

    Each component is seen by the observation that shows all of it:

    - Components that emit lines and move are seen by a cube (see
      lines_cube_options).
    - Components that emit lines and do not move are seen by an image of
      the lines.
    - Stars that move are seen by a cube of their velocities (LOSVD), in
      their own band (see _own_band).
    - All other components that emit in bands are seen by an image, in
      their own band. Stars on orbits with solved weights are among
      them, because a cube cannot show their velocities (see
      ObservationSky.orbit_stars).

    The band matters for dust with an extinction law, which dims each
    band differently. The library chooses how each observation is
    evaluated along the line of sight (see Scene.evaluation of
    gbkfit.model).

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    size : int
        The number of pixels along each side.
    step : float
        The size of the pixels, in arcsec.
    rpix : list of float
        The reference pixel (x, y).
    """
    moving = moving_lines(galaxy)
    lines = [c for c in galaxy.components() if emits_lines(c)]
    still_lines = [c for c in lines if not c.moves()]
    # The components that emit a continuum, by band: the stars that
    # move, and all others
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
    Return the options of an ideal cube of components that emit lines
    (see _stand_ins).

    The spectral axis is at the rest of the first line that the
    components name, in the convention of this rest. If they name no
    line, the velocities are relativistic.

    Parameters
    ----------
    lines : list of Component
        The components.
    size, step, rpix
        The pixels (see _stand_ins).
    spectral : dict, optional
        The options of the channels. The default is two channels, which
        is enough for the maps: the maps do not depend on the channels.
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
    Return the options of an ideal observation with the options of its
    pixels added (see _stand_ins).
    """
    return info | dict(size=[size, size], step=[step, step], rpix=rpix)


def _own_band(component: Component) -> gbkfit.model.Band | None:
    """
    Return the band that a component is drawn in. This is the first of
    its bands, in which the light is the density of the component. It is
    V if the component emits in all bands. Return None if the component
    emits no continuum.
    """
    light = component.light()
    bands = None if light is None else light.bands()
    if bands is None:
        return None
    named = bands.items()
    return _V if named is None else named[0]


def _moving_stars(component: Component) -> bool:
    """
    Return whether a cube of velocities (LOSVD) can show the motions of
    the stars of a component. It cannot show stars on orbits with solved
    weights (see ObservationSky.orbit_stars).
    """
    return component.moves() and orbit_weights(component) is None


def component_names(
        galaxy: Galaxy, components: list[Component]
) -> list[str] | None:
    """
    Return the names of components of a galaxy, for the option `seen` of
    a group (see ObservationGroup). Return None if the galaxy has only
    one component, which needs no name.
    """
    if len(galaxy.components()) == 1:
        return None
    return [
        name for component in components
        if (name := component.name()) is not None]


def _rest(components: list[Any]) -> str | None:
    """
    Return the rest of the first line that components name, as the text
    of an option of a spectral axis. The text has all digits of the
    number. Return None if the components name no line.
    """
    for component in components:
        if lines := component.light().lines().items():
            rest = lines[0].rest()
            unit = gbkfit.units.format_unit(rest.unit)
            return f"{float(rest.value)!r} {unit}"
    return None
