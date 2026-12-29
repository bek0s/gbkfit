"""The values that the parameters of a model are given."""

from collections.abc import Mapping
from typing import Any

from gbkfit.config import ConfigError
from gbkfit.lensing import Lens
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamSpace


__all__ = [
    'param_values'
]


def param_values(
        model: ObservationGroup | Galaxy | Lens,
        properties: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Return the values of the parameters of a model: those of the given
    properties (numbers or lists of them, of keys that can select
    elements, e.g. disk_posa[0:4], ties, and free ones, at their value
    or in the middle of their prior), and the defaults of the parameters
    that no key names.

    Raises
    ------
    ConfigError
        If a property is not of a parameter of the model, or the
        properties are not valid (see ParamSpace).
    ValueError
        If a free one has neither a value nor a prior.
    """
    pdescs = model.pdescs()
    # The parameter of each key: its name, without the elements it
    # selects
    named = {key.split('[', 1)[0].strip() for key in properties}
    if unknown := sorted(named - set(pdescs)):
        raise ConfigError(f"unknown parameters: {unknown}")
    filled = dict(properties) | {
        name: _default(desc) for name, desc in pdescs.items()
        if name not in named}
    space = ParamSpace.from_properties(pdescs, filled)
    return dict(space.reference())


def _default(desc: Any) -> Any:
    """Return the default value of a parameter, a list for a vector."""
    default = desc.default()
    return [default] * desc.size() if desc.size() > 1 else default
