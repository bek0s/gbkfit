"""The galaxy of a render, and the field around it."""

from gbkfit.config import paths_relative_to
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamValues
from gbkfit_server.errors import input_errors
from gbkfit_server.files.states import FileStates
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.scene.param_values import param_values
from gbkfit_server.scene.placement import middle_value, placing_frame
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.workspace.drafts import GalaxyDraft, PieceOrOptions
from gbkfit_server.workspace.named_pieces import given_values, piece_options


__all__ = [
    'field_width',
    'galaxy_centre',
    'load_galaxy',
    'reference_pixel',
    'values_of'
]


# How much wider the field of a render is than the galaxy
_MARGIN = 1.15


def load_galaxy(
        context: RenderContext, project: str, content: PieceOrOptions
) -> tuple[Galaxy, float]:
    """
    Return a galaxy and its largest radius (arcsec).

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    project : str
        The path of the project in the workspace.
    content : str or dict
        The name of a galaxy of the project, or the options of a galaxy.

    Raises
    ------
    NotFound
        If the project does not exist, or has no galaxy with this name.
    Invalid
        If the galaxy is not valid.
    """
    opened = context.workspace.open_project(project)
    with input_errors(), paths_relative_to(opened.path):
        galaxy = galaxy_parser.load(dict(
            piece_options(opened, 'galaxies', content)))
        return galaxy, largest_radius(galaxy)


def values_of(
        context: RenderContext, draft: GalaxyDraft,
        made: Galaxy | ObservationGroup
) -> tuple[ParamValues, FileStates]:
    """
    Return the values of the parameters of a galaxy, and the files that
    the values were read from.

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    draft : GalaxyDraft
        The galaxy as it is edited, with the values that were changed.
    made : Galaxy or ObservationGroup
        The galaxy, or a group with only this galaxy, whose parameters
        need the values.

    Raises
    ------
    Invalid
        If a value is not valid.
    """
    project = context.workspace.open_project(draft.project)
    given = given_values(project, draft.content, draft.values)
    with input_errors():
        return param_values(made, given.properties), given.files


def field_width(radius: float) -> float:
    """
    Return the width of the field of a render (arcsec), from the largest
    radius of the galaxy (arcsec).
    """
    return 2 * _MARGIN * radius


def reference_pixel(
        size: int, step: float, centre: tuple[float, float]
) -> list[float]:
    """
    Return the reference pixel (x, y) of a field. The model measures
    positions from this pixel.

    Parameters
    ----------
    size : int
        The number of pixels along each side of the field.
    step : float
        The size of the pixels, in arcsec.
    centre : tuple of float
        The centre of the field (x, y), in arcsec.
    """
    return [(size - 1) / 2 - c / step for c in centre]


def galaxy_centre(
        galaxy: Galaxy, values: ParamValues
) -> tuple[float, float]:
    """
    Return the centre of a galaxy on the sky (x, y; arcsec). The galaxy
    is turned about this point (see orientation.view_turn). It is the
    origin if the galaxy has no centre (see placing_frame).
    """
    frame = placing_frame(galaxy)
    if frame is None:
        return 0.0, 0.0
    x, y = middle_value(values, frame.x), middle_value(values, frame.y)
    return (0.0, 0.0) if x is None or y is None else (x, y)
