"""A galaxy to render, and the field that its renders are of."""

from gbkfit.config import paths_relative_to
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.params import ParamValues
from gbkfit_server.errors import input_errors
from gbkfit_server.scene.placement import middle_value, placing_frame
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.named_pieces import piece_options

from .context import RenderContext


__all__ = [
    'field_width',
    'galaxy_centre',
    'load_galaxy',
    'reference_pixel'
]


# The field of a render: this times the largest radius of the galaxy
# (the last node of its disks and cones, or the bounding radius of the
# others; see largest_radius)
_MARGIN = 1.15


def load_galaxy(
        context: RenderContext, project: str, content: PieceOrOptions
) -> tuple[Galaxy, float]:
    """
    Return a galaxy of a project, a piece of it by name or the options
    of one, and its largest radius (arcsec).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy is not valid, or the project has none of the name.
    """
    opened = context.workspace.open_project(project)
    with input_errors(), paths_relative_to(opened.path):
        galaxy = galaxy_parser.load(dict(
            piece_options(opened, 'galaxies', content)))
        return galaxy, largest_radius(galaxy)


def field_width(radius: float) -> float:
    """
    Return the width of the field of a render of a galaxy of the given
    largest radius (arcsec).
    """
    return 2 * _MARGIN * radius


def reference_pixel(
        size: int, step: float, centre: tuple[float, float]
) -> list[float]:
    """
    Return the reference pixel (x, y; where the model measures positions
    from) of size pixels of a step across a field about a centre.
    """
    return [(size - 1) / 2 - c / step for c in centre]


def galaxy_centre(
        galaxy: Galaxy, values: ParamValues
) -> tuple[float, float]:
    """
    Return the centre of a galaxy on the sky (x, y; arcsec), about which
    it turns (see view_turn and placing_frame): the origin, of one
    without a centre.
    """
    frame = placing_frame(galaxy)
    if frame is None:
        return 0.0, 0.0
    x, y = middle_value(values, frame.x), middle_value(values, frame.y)
    return (0.0, 0.0) if x is None or y is None else (x, y)
