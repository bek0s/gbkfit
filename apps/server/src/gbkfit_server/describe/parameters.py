"""
The parameters of galaxies and lenses: what each is, and the values that
they are given.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from gbkfit.config import ConfigError
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamDesc, ParamSpace


__all__ = [
    'ParamInfo',
    'RangeInfo',
    'param_info',
    'param_values'
]


class RangeInfo(BaseModel):
    """
    The valid range of a parameter (see gbkfit's ValidRange): its ends
    (none where it has none) and whether each is out of it (exclusive).
    """
    min: float | None
    max: float | None
    min_exclusive: bool
    max_exclusive: bool


class ParamInfo(BaseModel):
    """
    A parameter of a piece (see gbkfit's ParamDesc): its name, its title
    and description, its number of elements, default, unit, valid range
    and period, and the option of the piece that makes it, as a path
    (e.g. ['components', 0, 'vptraits', 1]; see Galaxy.param_owners).
    """
    name: str
    title: str | None
    desc: str | None
    size: int
    default: float | None
    unit: str | None
    range: RangeInfo
    period: float | None
    owner: list[str | int]


def param_info(
        name: str, desc: ParamDesc, owner: Sequence[str | int]
) -> dict[str, Any]:
    """
    Return a parameter of a piece as the API gives it (see ParamInfo):
    by its name, its description and the option of the piece that makes
    it.
    """
    valid = desc.valid_range()
    return dict(
        name=name, title=desc.title(), desc=desc.desc(), size=desc.size(),
        default=desc.default(),
        unit=None if desc.unit() is None else str(desc.unit()),
        range=dict(
            min=valid.min if math.isfinite(valid.min) else None,
            max=valid.max if math.isfinite(valid.max) else None,
            min_exclusive=valid.min_exclusive,
            max_exclusive=valid.max_exclusive),
        period=desc.period(), owner=list(owner))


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
