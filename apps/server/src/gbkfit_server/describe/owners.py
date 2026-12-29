"""What makes each parameter of a setup."""

from collections.abc import Iterable
from typing import NamedTuple

from gbkfit.observation import ObservationGroup
from gbkfit_server.model import OptionPath


__all__ = [
    'ParameterOwner',
    'parameter_owners'
]


class ParameterOwner(NamedTuple):
    """
    What makes a parameter.

    Attributes
    ----------
    item : str
        The galaxy, the lens or the observation it is of, by its name;
        '' for one galaxy without a name.
    option : OptionPath
        The option of the setup that makes it (e.g. ('galaxies', 0,
        'components', 1)); () if it is of none.
    """
    item: str
    option: OptionPath


def parameter_owners(
        group: ObservationGroup, names: Iterable[str]
) -> dict[str, ParameterOwner]:
    """
    Return what makes each of the parameters of these names of a setup,
    of its galaxies, lenses and observations.
    """
    items = [*group.galaxies(), *group.lenses(), *group.observations()]
    # They prefix the names of their parameters, the longest first
    prefixes = sorted(
        {item.name() for item in items if item.name()}, key=len, reverse=True)
    options: dict[str, OptionPath] = {}
    for section, makers, mappings in (
            ('galaxies', group.galaxies(), group.mappings()),
            ('lenses', group.lenses(), group.lens_mappings())):
        for index, (maker, mapping) in enumerate(
                zip(makers, mappings, strict=True)):
            own = maker.param_owners()
            for name, parameter in mapping.items():
                options[parameter] = (section, index, *own.get(name, ()))
    return {
        name: ParameterOwner(
            next((item for item in prefixes
                  if name.startswith(f'{item}_')), ''),
            options.get(name, ()))
        for name in names}
