"""
The evaluation of galaxies through ideal observations (see draw_galaxy).
An ideal observation has fine pixels, and no PSF, LSF or noise.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import gbkfit.model
import gbkfit.units
from gbkfit.model import Component, Extras, Galaxy, orbit_weights
from gbkfit.observation import ObservationGroup, observation_parser
from gbkfit.params import ParamValues
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Point
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.scene.lines import emits_lines, moving_lines
from gbkfit_server.scene.param_values import group_values
from gbkfit_server.workspace.drafts import GalaxyDraft
from gbkfit_server.workspace.subjects import GalaxyView

from .field import field_width, galaxy_centre, load_galaxy, values_of
from .orientation import seen_from
from .pixels import IdealPixels


__all__ = [
    'DrawnGalaxy',
    'NoLight',
    'component_names',
    'draw_galaxy',
    'draw_strips',
    'lines_cube_options'
]


# The band for a component that emits a continuum in all bands. The
# optical depths of dust are given in the same band (see ExtinctionLaw).
_V = gbkfit.model.Band('V', '0.55 um')


class NoLight(Invalid):
    """The galaxy emits no light, e.g. because it has only mass."""


@dataclasses.dataclass(frozen=True)
class DrawnGalaxy[Drawn]:
    """
    What was drawn of a galaxy (see draw_galaxy).

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of its parameters.
    strips : list
        What was drawn of each strip of the field, from the first row.
    step : float
        The size of the pixels, in arcsec.
    centre : Point
        The centre of the field on the sky, in arcsec.
    """
    galaxy: Galaxy
    values: ParamValues
    strips: list[Drawn]
    step: float
    centre: Point


def draw_galaxy[Drawn](
        context: RenderContext, draft: GalaxyDraft, view: GalaxyView,
        size: int, draw: Callable[[Galaxy, Extras], Drawn],
        field: float | None = None, centre: Point | None = None
) -> DrawnGalaxy[Drawn]:
    """
    Evaluate a galaxy through ideal observations (see _stand_ins), and
    draw the extra outputs of the evaluation.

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
    draw : Callable
        A function that draws a strip of the field, from the galaxy and
        the extra outputs of the strip (see draw_strips).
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
    values, _ = values_of(context, draft, galaxy)
    # The model can still refuse options and values that are valid alone
    with input_errors():
        centre = centre or galaxy_centre(galaxy, values)
        pixels = IdealPixels.square(
            galaxy, radius, size, field or field_width(radius), centre)
        seen = seen_from(galaxy, values, view)
        context.tell('evaluating')
        strips = draw_strips(
            context, pixels, lambda strip: _stand_ins(seen, strip), values,
            lambda extras: draw(galaxy, extras))
    return DrawnGalaxy(galaxy, values, strips, pixels.step, centre)


def draw_strips[Drawn](
        context: RenderContext,
        pixels: IdealPixels,
        observe: Callable[[IdealPixels], ObservationGroup],
        values: ParamValues,
        draw: Callable[[Extras], Drawn]
) -> list[Drawn]:
    """
    Evaluate ideal observations of a galaxy strip by strip (see
    IdealPixels.strips), and draw the extra outputs of each strip. The
    extra outputs of a strip, which can be cubes of several quantities
    for each component, are dropped before the next strip.

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    pixels : IdealPixels
        The pixels of the field.
    observe : Callable
        A function that returns the observations with the given pixels.
    values : dict
        The values of the parameters of the galaxy.
    draw : Callable
        A function that draws a strip from its extra outputs.

    Returns
    -------
    list
        What was drawn of each strip, from the first row.
    """
    def drawn(strip: IdealPixels) -> Drawn:
        group, extras = observe(strip), Extras()
        group.plan(context.driver).model_h(group_values(group, values), extras)
        return draw(extras)
    return [drawn(strip) for strip in pixels.strips()]


def _stand_ins(galaxy: Galaxy, pixels: IdealPixels) -> ObservationGroup:
    """
    Return a group with ideal observations of a galaxy. The maps of the
    galaxy come from this group (see component_maps).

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
    pixels : IdealPixels
        The pixels of the observations.

    Raises
    ------
    NoLight
        If the galaxy has no component that emits light.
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
        infos.append(lines_cube_options(moving))
        seen.append(component_names(galaxy, moving))
    if still_lines:
        infos.append(dict(type='pixel_brightness', tracer=dict(type='lines')))
        seen.append(component_names(galaxy, still_lines))
    for band, components in stars.values():
        infos.append(dict(
            type='pixel_spectra', tracer=dict(type='losvd', band=band.dump()),
            spectral=dict(size=2, step=100, convention='relativistic')))
        seen.append(component_names(galaxy, components))
    for band, components in still.values():
        infos.append(dict(
            type='pixel_brightness',
            tracer=dict(type='continuum', band=band.dump())))
        seen.append(component_names(galaxy, components))
    if not infos:
        raise NoLight("the galaxy has no component that emits light")
    return ObservationGroup(
        [galaxy],
        observation_parser.load([info | pixels.options() for info in infos]),
        seen=seen)


def lines_cube_options(
        lines: list[Component], spectral: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Return the options of an ideal cube of components that emit lines
    (see _stand_ins), without those of its pixels (see IdealPixels).

    The spectral axis is at the rest of the first line that the
    components name, in the convention of this rest. If they name no
    line, the velocities are relativistic.

    Parameters
    ----------
    lines : list of Component
        The components.
    spectral : dict, optional
        The options of the channels. The default is two channels, which
        is enough for the maps: the maps do not depend on the channels.
    """
    spectral = dict(spectral or dict(size=2, step=100))
    if (rest := _rest(lines)) is not None:
        spectral['rest'] = rest
    else:
        spectral['convention'] = 'relativistic'
    return dict(type='pixel_spectra', spectral=spectral)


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
