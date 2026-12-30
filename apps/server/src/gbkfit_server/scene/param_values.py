"""
The values of the parameters of a model (see param_values and
group_values).
"""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import ConfigError
from gbkfit.lensing import Lens
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamSpace


__all__ = [
    'group_values',
    'param_values'
]


def param_values(
        model: ObservationGroup | Galaxy | Lens,
        properties: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the parameters of a model. A parameter that has
    no property gets its default value.

    Parameters
    ----------
    model : ObservationGroup, Galaxy or Lens
        The model.
    properties : dict
        The properties of the parameters, as in the section `params` of
        a setup. A key can select elements, e.g. disk_posa[0:4]. A
        property can be a number, a list, a tie, or a free parameter. A
        free parameter gets its value, or the middle of its prior.

    Raises
    ------
    ConfigError
        If the model has no parameter with the name of a property, or if
        a property is not valid (see ParamSpace).
    ValueError
        If a free parameter has neither a value nor a prior.
    """
    pdescs = model.pdescs()
    # The names of the parameters, which are the keys without the
    # selected elements
    named = {key.split('[', 1)[0].strip() for key in properties}
    if unknown := sorted(named - set(pdescs)):
        raise ConfigError(f"unknown parameters: {unknown}")
    filled = dict(properties) | {
        name: _default(desc) for name, desc in pdescs.items()
        if name not in named}
    space = ParamSpace.from_properties(pdescs, filled)
    return dict(space.reference())


def group_values(
        group: ObservationGroup, values: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the parameters of a group that has one galaxy.
    The group puts the name of the galaxy before the names of the
    parameters, if the galaxy has a name. The parameters of the
    observations get their default values.

    Parameters
    ----------
    group : ObservationGroup
        The group.
    values : dict
        The values of the parameters of the galaxy, by their names in
        the galaxy.
    """
    [names] = group.mappings()
    return param_values(group, {}) | {
        names[own]: value for own, value in values.items()}


def _default(desc: Any) -> Any:
    """Return the default of a parameter; a list for a vector."""
    default = desc.default()
    return [default] * desc.size() if desc.size() > 1 else default
