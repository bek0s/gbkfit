"""The extra outputs of the evaluation of a galaxy (see GalaxyExtra)."""

import dataclasses
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel

import gbkfit.units
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Point
from gbkfit_server.processes.arrays import Arrays

from .context import RenderContext
from .ideal import evaluate_galaxy
from .request import galaxy_title


__all__ = [
    'GalaxyExtra',
    'GalaxyExtraInfo',
    'GalaxyExtraRequest',
    'extra_unit',
    'extra_values'
]


class GalaxyExtraInfo(Arrays):
    """
    An extra output of the evaluation of a galaxy: the array of its
    name, with its values.
    """
    name: str
    ids: dict[str, str]
    title: str
    description: str
    unit: str
    step: float
    """The size of its pixels across; arcsec."""
    depth_step: float | None
    """Their size along its depth; arcsec, null without one."""
    centre: Point
    """That of its maps on the sky; arcsec."""


@dataclasses.dataclass
class GalaxyExtra:
    """
    An extra output of the evaluation of a galaxy (see
    GalaxyExtraRequest): its name, ids, title, description and unit (as
    the library gives them; '' if none), its values (an array: e.g. a
    map, ny by nx, or a cube with a depth axis, nz by ny by nx), the
    size of its pixels across (step; arcsec) and along its depth
    (depth_step; None without a depth axis), and the centre of its maps
    on the sky (x, y; arcsec).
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


class GalaxyExtraRequest(BaseModel):
    """
    An extra output of a galaxy to render (see Renders.extra): as
    GalaxyRenderRequest, with the name and the ids of the output
    (see the list of a render of the galaxy).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    name: str
    ids: dict[str, str] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    label: str | None = None

    kind: ClassVar[str] = 'extra'

    @property
    def title(self) -> str:
        return f"{galaxy_title(self.label)}, {self.name} {self.view}"

    def render(self, context: RenderContext) -> GalaxyExtra:
        """
        Render the output of the name and the ids given (e.g. 'vdata' of
        the component 'gas') of the evaluation of the galaxy (see
        gbkfit.model.Extras).
        """
        seen = evaluate_galaxy(
            context, self.project, self.galaxy, self.properties, self.view,
            self.size)
        extra, values = next((
            (x, values) for x in seen.extras
            if x.name == self.name and x.ids == self.ids
            and (values := extra_values(x.value)) is not None), (None, None))
        if extra is None:
            raise Invalid(
                f"the galaxy has no extra output {self.name} of {self.ids}")
        coords = getattr(extra.value, 'coords', None)
        depth = None if coords is None or len(coords.step) < 3 \
            else float(coords.step[2])
        return GalaxyExtra(
            extra.name, extra.ids, extra.title, extra.description,
            extra_unit(extra.value), np.asarray(values, dtype=np.float32),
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
