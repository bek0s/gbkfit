"""The description of a parameter of a galaxy, a lens or a setup."""

import math
from collections.abc import Sequence

from gbkfit.params import ParamDesc
from gbkfit.units import format_unit
from gbkfit_server.model import Model, OptionPath, Unit


__all__ = [
    'Parameter',
    'ValidRange',
    'parameter_of'
]


class ValidRange(Model):
    """The values that a parameter can have."""
    min: float | None
    """null if there is no lower limit."""
    max: float | None
    """null if there is no upper limit."""
    is_min_exclusive: bool
    """Whether the parameter cannot have the value `min` itself."""
    is_max_exclusive: bool


class Parameter(Model):
    """A parameter of a galaxy, a lens or a setup."""
    name: str
    key: str
    """
    The name of the parameter within the part that makes it: 'vsys' for
    `disk_vsys` of the component `disk`, 'log_m' for `mass_halo_log_m`
    of the part `halo` of the mass, 'theta_e' for `main_theta_e` of the
    piece `main` of a lens.
    """
    title: str | None
    description: str | None
    size: int
    """The number of elements."""
    default: float | None
    """The default of each element; null if there is none."""
    unit: Unit
    valid_range: ValidRange
    period: float | None
    """
    The period of the values, e.g. 360 for an angle; null if the values
    are not periodic.
    """
    owner: OptionPath
    """The path of the option that makes the parameter."""
    radii: tuple[float, ...] | None
    """
    The radius of each element (arcsec), if the parameter has a value at
    each node of a component, e.g. at each ring of a disk; null for any
    other parameter.
    """


def parameter_of(
        name: str, key: str, description: ParamDesc,
        owner: Sequence[str | int], radii: tuple[float, ...] | None = None
) -> Parameter:
    """
    Return the description of a parameter.

    Parameters
    ----------
    name : str
        The name of the parameter.
    key : str
        The name of the parameter within the part that makes it.
    description : ParamDesc
        The description of the parameter by the library.
    owner : Sequence
        The path of the option that makes the parameter.
    radii : tuple of float, optional
        The radius of each element (see element_radii).
    """
    valid, unit = description.valid_range(), description.unit()
    return Parameter(
        name=name, key=key, title=description.title(),
        description=description.desc(), size=description.size(),
        default=description.default(),
        unit=None if unit is None else format_unit(unit),
        valid_range=ValidRange(
            min=valid.min if math.isfinite(valid.min) else None,
            max=valid.max if math.isfinite(valid.max) else None,
            is_min_exclusive=valid.min_exclusive,
            is_max_exclusive=valid.max_exclusive),
        period=description.period(), owner=tuple(owner), radii=radii)
