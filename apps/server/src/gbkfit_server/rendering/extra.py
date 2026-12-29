"""
The extra outputs of the evaluation of a galaxy through an ideal
observation (see gbkfit.model.Extras).
"""

from typing import Any

import numpy as np
from pydantic import Field

import gbkfit.units
from gbkfit.model import Extras
from gbkfit.model.extras import Extra
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model, Point, Unit
from gbkfit_server.processes.arrays import Arrays
from gbkfit_server.workspace.subjects import GalaxyModel, GalaxyView

from .context import RenderContext
from .ideal import evaluate_galaxy


__all__ = [
    'ExtraOutput',
    'GalaxyExtra',
    'GalaxyExtraRequest',
    'draw_extra',
    'extra_unit',
    'outputs_of'
]


class ExtraOutput(Model):
    """An extra output of the evaluation of a galaxy."""
    name: str
    ids: dict[str, str]
    """What it is of, by the kind of each: e.g. its component."""
    title: str
    description: str
    unit: Unit
    ndim: int
    """The number of its dimensions."""


class GalaxyExtraRequest(GalaxyModel):
    """An extra output of a galaxy to draw, one of those of its maps."""
    name: str
    ids: dict[str, str] = {}
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The pixels across."""


class GalaxyExtra(Arrays):
    """
    An extra output of a galaxy: the array 'values', e.g. a map (ny, nx)
    or a cube of depth (nz, ny, nx).
    """
    output: ExtraOutput
    pixel_scale: float
    """arcsec"""
    depth_scale: float | None
    """The size of the pixels along the depth, arcsec; null: a map."""
    centre: Point
    """That of its maps, arcsec."""


def draw_extra(
        context: RenderContext, asked: GalaxyExtraRequest
) -> tuple[GalaxyExtra, dict[str, np.ndarray]]:
    """Draw an extra output of a galaxy."""
    seen = evaluate_galaxy(context, asked, asked.view, asked.size)
    extra = next((
        extra for extra in seen.extras
        if extra.name == asked.name and extra.ids == asked.ids), None)
    values = None if extra is None else _values_of(extra)
    if extra is None or values is None:
        raise Invalid(
            f"the galaxy has no extra output {asked.name} of {asked.ids}")
    coords = getattr(extra.value, 'coords', None)
    return GalaxyExtra(
        output=_output_of(extra, values), pixel_scale=seen.step,
        depth_scale=None if coords is None or len(coords.step) < 3
        else float(coords.step[2]),
        centre=seen.centre), dict(values=values)


def outputs_of(extras: Extras) -> tuple[ExtraOutput, ...]:
    """Return the extra outputs that can be drawn: those of arrays."""
    return tuple(
        _output_of(extra, values) for extra in extras
        if (values := _values_of(extra)) is not None)


def extra_unit(value: Any) -> Unit:
    """Return the unit of the value of an extra output, if known."""
    unit = getattr(value, 'unit', None)
    return None if unit is None else gbkfit.units.format_unit(unit)


def _output_of(extra: Extra, values: np.ndarray) -> ExtraOutput:
    """Return what is said of an extra output, of its values."""
    return ExtraOutput(
        name=extra.name, ids=extra.ids, title=extra.title,
        description=extra.description, unit=extra_unit(extra.value),
        ndim=values.ndim)


def _values_of(extra: Extra) -> np.ndarray | None:
    """
    Return the values of an extra output of data on a grid, or of an
    array; None of another (e.g. a table).
    """
    data = getattr(extra.value, 'data', extra.value)
    return data if isinstance(data, np.ndarray) and data.ndim >= 1 else None
