"""
The extra outputs of a galaxy (see gbkfit.model.Extras), which are
drawn like its maps, from the same ideal observations.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import Field

import gbkfit.units
from gbkfit.model import Extras, Galaxy
from gbkfit.model.extras import Extra
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model, Point, Unit
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.workspace.subjects import GalaxyModel, GalaxyView

from .ideal import draw_galaxy
from .projection import project


__all__ = [
    'LIGHT',
    'ExtraOutput',
    'GalaxyExtra',
    'GalaxyExtraRequest',
    'extra_task',
    'extra_unit',
    'outputs_of'
]


type ExtraQuantity = Literal[
    'light', 'optical_depth', 'velocity', 'dispersion']

# The extra outputs that have the light of a component as it is seen.
# The first one is the light dimmed by opacity, if there is opacity.
LIGHT = ('obdata', 'bdata')

# The quantities of the extra outputs, by the names of the outputs. The
# names for all components together also start with _TOTAL.
_QUANTITIES: Mapping[str, ExtraQuantity] = {
    'bdata': 'light', 'obdata': 'light', 'unabsorbed': 'light',
    'odata': 'optical_depth', 'line_tau': 'optical_depth',
    'vdata': 'velocity', 'vxdata': 'velocity', 'vydata': 'velocity',
    'vzdata': 'velocity', 'ddata': 'dispersion'}
_TOTAL = 'total_'


class ExtraOutput(Model):
    """An extra output of the evaluation of a galaxy."""
    name: str
    ids: dict[str, str]
    """The parts of the model that it is about, e.g. its component."""
    title: str
    description: str
    quantity: ExtraQuantity | None
    """null if it is another quantity, e.g. the kernel of a PSF."""
    unit: Unit
    ndim: int
    """2 for a map (ny, nx), 1 for a list of values."""


class GalaxyExtraRequest(GalaxyModel):
    """
    A request for an extra output of a galaxy. The maps of a galaxy list
    its extra outputs.
    """
    name: str
    ids: dict[str, str] = {}
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The number of pixels along each side."""


class GalaxyExtra(Arrays):
    """
    An extra output of a galaxy, in the array `values`. An output with
    depth is projected along the line of sight. A velocity or a
    dispersion is the mean weighted by the light, and NaN where there is
    no light. Any other quantity is the sum.
    """
    output: ExtraOutput
    pixel_scale: float
    """The size of the pixels, in arcsec."""
    centre: Point
    """The centre of the field on the sky, in arcsec."""


def extra_task(
        asked: GalaxyExtraRequest
) -> RenderTask[tuple[GalaxyExtra, dict[str, np.ndarray]]]:
    """Return the task that draws an extra output of a galaxy."""
    return RenderTask(
        f"{asked.full_title}, {asked.name} {asked.view}",
        partial(_draw_extra, asked=asked))


def _draw_extra(
        context: RenderContext, asked: GalaxyExtraRequest
) -> tuple[GalaxyExtra, dict[str, np.ndarray]]:
    """Draw an extra output of a galaxy."""
    drawn = draw_galaxy(
        context, asked, asked.view, asked.size, partial(_draw_strip, asked))
    output = drawn.strips[0].output
    parts = [strip.values for strip in drawn.strips]
    # A map has the rows of its strip. A list is the same in all strips.
    return GalaxyExtra(
        output=output, pixel_scale=drawn.step, centre=drawn.centre
    ), dict(values=np.concatenate(parts) if output.ndim == 2 else parts[0])


class _DrawnStrip(NamedTuple):
    """An extra output as it is drawn for a strip of the field."""
    output: ExtraOutput
    values: np.ndarray


def _draw_strip(
        asked: GalaxyExtraRequest, _: Galaxy, extras: Extras) -> _DrawnStrip:
    """
    Draw an extra output for a strip of the field.

    Raises
    ------
    Invalid
        If the galaxy has no such output.
    """
    extra = next((
        extra for extra in extras
        if extra.name == asked.name and extra.ids == asked.ids), None)
    values = None if extra is None else _values_of(extra)
    if extra is None or values is None:
        component = asked.ids.get('component')
        of = f" of {component}" if component else ""
        raise Invalid(f"the galaxy has no output {asked.name}{of}")
    return _DrawnStrip(
        _output_of(extra, values), _projected(extras, extra, values)
        if values.ndim == 3 else values)


def _projected(
        extras: Extras, extra: Extra, values: np.ndarray) -> np.ndarray:
    """
    Return the map of an extra output that is a cube (see GalaxyExtra).
    The first axis of the cube is the depth, or the channels. The extras
    also have the light that a mean is weighted by.
    """
    if _quantity_of(extra) not in ('velocity', 'dispersion'):
        return values.sum(axis=0, dtype=float)
    scope = _TOTAL if extra.name.startswith(_TOTAL) else ''
    light = next(
        found[0].value.data for name in LIGHT
        if (found := extras.find(scope + name, **extra.ids)))
    return project(light, {extra.name: values})[1][extra.name]


def outputs_of(extras: Extras) -> tuple[ExtraOutput, ...]:
    """Return the extra outputs that can be drawn (see _values_of)."""
    return tuple(
        _output_of(extra, values) for extra in extras
        if (values := _values_of(extra)) is not None)


def extra_unit(value: Any) -> Unit:
    """Return the unit of the value of an extra output, if known."""
    unit = getattr(value, 'unit', None)
    return None if unit is None else gbkfit.units.format_unit(unit)


def _output_of(extra: Extra, values: np.ndarray) -> ExtraOutput:
    """Return the description of an extra output with its values."""
    return ExtraOutput(
        name=extra.name, ids=extra.ids, title=extra.title,
        description=extra.description, quantity=_quantity_of(extra),
        unit=extra_unit(extra.value), ndim=min(values.ndim, 2))


def _quantity_of(extra: Extra) -> ExtraQuantity | None:
    """Return the quantity of an extra output; None if not known."""
    return _QUANTITIES.get(extra.name.removeprefix(_TOTAL))


def _values_of(extra: Extra) -> np.ndarray | None:
    """
    Return the values of an extra output, if they are an array with one
    to three axes. Return None for any other output, e.g. a table.
    """
    data = getattr(extra.value, 'data', extra.value)
    return data if isinstance(data, np.ndarray) and 1 <= data.ndim <= 3 \
        else None
