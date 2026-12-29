"""
The parameters of galaxies and lenses: what each is, and the values that
they are given.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from gbkfit.config import ConfigError
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamDesc, ParamSpace
from gbkfit.units import format_unit
from gbkfit_server.model import Model, OptionPath, Unit


__all__ = [
    'Parameter',
    'ValidRange',
    'param_values',
    'parameter_of'
]


class ValidRange(Model):
    """The values that a parameter can have."""
    min: float | None
    """null: no limit."""
    max: float | None
    """null: no limit."""
    min_exclusive: bool
    """Whether it cannot have the least itself."""
    max_exclusive: bool


class Parameter(Model):
    """A parameter of a galaxy, a lens or a setup."""
    name: str
    title: str | None
    description: str | None
    size: int
    """Its number of elements."""
    default: float | None
    """Of each element; null: none."""
    unit: Unit
    valid_range: ValidRange
    period: float | None
    """null: its values do not repeat."""
    owner: OptionPath
    """The option that makes it."""


def parameter_of(
        name: str, description: ParamDesc, owner: Sequence[str | int]
) -> Parameter:
    """
    Return a parameter by its name, of its description by the library
    and the option that makes it.
    """
    valid, unit = description.valid_range(), description.unit()
    return Parameter(
        name=name, title=description.title(), description=description.desc(),
        size=description.size(), default=description.default(),
        unit=None if unit is None else format_unit(unit),
        valid_range=ValidRange(
            min=valid.min if math.isfinite(valid.min) else None,
            max=valid.max if math.isfinite(valid.max) else None,
            min_exclusive=valid.min_exclusive,
            max_exclusive=valid.max_exclusive),
        period=description.period(), owner=tuple(owner))


def param_values(
        group: ObservationGroup | Galaxy, properties: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the parameters of a group (or of a galaxy
    alone): those of the given properties (numbers or lists of them, of
    keys that can select elements, e.g. disk_posa[0:4], and ties), and
    the defaults of the parameters that no key names.

    Raises
    ------
    ConfigError
        If a property is not of a parameter of the group, or the
        properties are not valid (see ParamSpace).
    """
    pdescs = group.pdescs()
    # The parameter of each key: its name, without the elements it
    # selects
    named = {key.split('[', 1)[0].strip() for key in properties}
    if unknown := sorted(named - set(pdescs)):
        raise ConfigError(f"unknown parameters: {unknown}")
    filled = dict(properties) | {
        name: _default(desc) for name, desc in pdescs.items()
        if name not in named}
    space = ParamSpace.from_properties(pdescs, filled)
    return dict(space.evaluate())


def _default(desc: Any) -> Any:
    """Return the default value of a parameter, a list for a vector."""
    default = desc.default()
    return [default] * desc.size() if desc.size() > 1 else default
