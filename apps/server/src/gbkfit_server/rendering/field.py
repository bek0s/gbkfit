"""
The field of a render: the pixels across it, the size of each, and
its centre.
"""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import paths_relative_to
from gbkfit.model import Galaxy, galaxy_parser
from gbkfit.params import ParamValues
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.scene.placement import middle_value, placing_frame
from gbkfit_server.scene.radius import largest_radius

from .context import RenderContext
from .orientation import ORIENTATIONS, View


__all__ = [
    'SIZE',
    'galaxy_centre',
    'load_galaxy',
    'reference_pixel'
]


# The pixels across a render, and the most of them
SIZE = 160
_MOST = 512

# The field of a render: this times the largest radius of the galaxy
# (the last node of its disks and cones, or the bounding radius of the
# others; see largest_radius)
_MARGIN = 1.15


def load_galaxy(
        context: RenderContext,
        project: str,
        options: Mapping[str, Any],
        view: View,
        size: int
) -> tuple[Galaxy, float, float]:
    """
    Return a galaxy of the options of a piece of a project, its
    largest radius (arcsec) and the size of the pixels of its
    renders of size pixels across (arcsec).

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the view or the size is not one, or the galaxy is not
        valid.
    """
    if view not in ('sky', *ORIENTATIONS):
        raise Invalid(f"unknown view {view!r}")
    if not 16 <= size <= _MOST:
        raise Invalid(f"the size must be from 16 to {_MOST}; it is {size}")
    root = context.workspace.open_project(project).path
    with input_errors(), paths_relative_to(root):
        galaxy = galaxy_parser.load(dict(options))
        radius = largest_radius(galaxy)
    return galaxy, radius, 2 * _MARGIN * radius / size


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
