"""The extra outputs of the evaluation of a galaxy (see GalaxyExtra)."""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

import gbkfit.units
from gbkfit_server.errors import Invalid

from .context import RenderContext, quiet
from .field import SIZE
from .ideal import evaluate_galaxy
from .orientation import View


__all__ = [
    'GalaxyExtra',
    'extra_unit',
    'extra_values',
    'render_extra'
]


@dataclasses.dataclass
class GalaxyExtra:
    """
    An extra output of the evaluation of a galaxy (see render_extra):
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


def render_extra(
        context: RenderContext,
        project: str,
        options: Mapping[str, Any],
        properties: Mapping[str, Any],
        name: str,
        ids: Mapping[str, str],
        view: View = 'sky',
        size: int = SIZE,
        progress: Callable[[str], None] | None = None
) -> GalaxyExtra:
    """
    Render an extra output of the evaluation of a galaxy (as galaxy
    renders its maps; see gbkfit.model.Extras): that of the name and
    the ids given (e.g. 'vdata' of the component 'gas'), telling
    progress the stage it reaches, if given.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy or the values are not valid, it cannot be
        rendered, or its evaluation has no such output.
    """
    tell = progress or quiet
    seen = evaluate_galaxy(
        context, project, options, properties, view, size, tell)
    found = [
        x for x in seen.extras if x.name == name and x.ids == dict(ids)
        and extra_values(x.value) is not None]
    if not found:
        raise Invalid(f"the galaxy has no extra output {name} of {ids}")
    extra = found[0]
    coords = getattr(extra.value, 'coords', None)
    depth = None if coords is None or len(coords.step) < 3 \
        else float(coords.step[2])
    return GalaxyExtra(
        extra.name, extra.ids, extra.title, extra.description,
        extra_unit(extra.value),
        np.asarray(extra_values(extra.value), dtype=np.float32),
        seen.step, depth, seen.centre)


def extra_values(value: Any) -> np.ndarray | None:
    """
    Return the array of an extra output (of data on a grid, or an
    array), or None if it is not one (e.g. a table).
    """
    data = getattr(value, 'data', value)
    return data if isinstance(data, np.ndarray) and data.ndim >= 1 else None


def extra_unit(value: Any) -> str:
    """
    Return the unit of an extra output as text, '' if none is known.
    """
    unit = getattr(value, 'unit', None)
    return '' if unit is None else gbkfit.units.format_unit(unit)
