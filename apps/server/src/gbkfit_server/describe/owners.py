"""
The owners of parameters: the part that makes a parameter, and the name
of the parameter within this part.
"""

from collections.abc import Iterable, Mapping
from typing import NamedTuple

from gbkfit.lensing import Lens
from gbkfit.model import Galaxy
from gbkfit.observation import ObservationGroup
from gbkfit_server.model import OptionPath


__all__ = [
    'ParameterOwner',
    'galaxy_parameter_keys',
    'lens_parameter_keys',
    'parameter_owners'
]


class ParameterOwner(NamedTuple):
    """
    The owner of a parameter of a setup.

    Attributes
    ----------
    item : str
        The name of the galaxy, the lens or the observation that has the
        parameter; '' for a single galaxy without a name.
    option : OptionPath
        The path of the option of the setup that makes the parameter,
        e.g. ('galaxies', 0, 'components', 1); () for a parameter of an
        observation.
    key : str
        The name of the parameter within this option (see Parameter).
    """
    item: str
    option: OptionPath
    key: str


def galaxy_parameter_keys(galaxy: Galaxy) -> dict[str, str]:
    """
    Return the key of each parameter of a galaxy, by the name of the
    parameter (see Parameter).

    The parameters that place the mass on the sky are included (see
    Galaxy.sky_pdescs). A parameter that is in no component and no part
    of the mass has its whole name as its key.
    """
    names = galaxy.pdescs() | galaxy.sky_pdescs()
    mass = galaxy.mass_model()
    parts = (
        *map(galaxy.component_param_names, range(len(galaxy.components()))),
        *(() if mass is None else mass.mappings()))
    return {name: name for name in names} | _keys_of(parts)


def lens_parameter_keys(lens: Lens) -> dict[str, str]:
    """
    Return the key of each parameter of a lens, by the name of the
    parameter (see Parameter).
    """
    return _keys_of(lens.mappings())


def _keys_of(parts: Iterable[Mapping[str, str]]) -> dict[str, str]:
    """
    Return the key of each parameter of several parts, by the name of
    the parameter. Each part maps the keys of its parameters to their
    names.
    """
    return {name: key for part in parts for key, name in part.items()}


def parameter_owners(
        group: ObservationGroup, names: Iterable[str]
) -> dict[str, ParameterOwner]:
    """
    Return the owner of each parameter of a setup, by the name of the
    parameter.

    Parameters
    ----------
    group : ObservationGroup
        The galaxies, lenses and observations of the setup.
    names : Iterable of str
        The names of the parameters.
    """
    owners = {}
    for index, (galaxy, mapping) in enumerate(
            zip(group.galaxies(), group.mappings(), strict=True)):
        owners |= _owners_in(
            ('galaxies', index), galaxy, galaxy_parameter_keys(galaxy),
            mapping)
    for index, (lens, mapping) in enumerate(
            zip(group.lenses(), group.lens_mappings(), strict=True)):
        owners |= _owners_in(
            ('lenses', index), lens, lens_parameter_keys(lens), mapping)
    # The other parameters belong to observations. Their names start
    # with the name of the observation. If several names fit, the
    # longest is the right one.
    observations = sorted(
        filter(None, (each.name() for each in group.observations())),
        key=len, reverse=True)
    for name in names:
        if name in owners:
            continue
        observation = next(
            (each for each in observations if name.startswith(f'{each}_')),
            '')
        owners[name] = ParameterOwner(
            observation, (), name.removeprefix(f'{observation}_'))
    return {name: owners[name] for name in names}


def _owners_in(
        item: OptionPath, maker: Galaxy | Lens, keys: Mapping[str, str],
        mapping: Mapping[str, str]
) -> dict[str, ParameterOwner]:
    """
    Return the owner of each parameter of a galaxy or a lens of a setup,
    by the name of the parameter in the setup.

    Parameters
    ----------
    item : OptionPath
        The path of the galaxy or the lens in the setup.
    maker : Galaxy or Lens
        The galaxy or the lens.
    keys : Mapping
        The keys of its parameters, by their names in the galaxy or the
        lens.
    mapping : Mapping
        The names of its parameters in the setup, by their names in the
        galaxy or the lens.
    """
    options = maker.param_owners()
    return {
        parameter: ParameterOwner(
            maker.name() or '', (*item, *options.get(name, ())), keys[name])
        for name, parameter in mapping.items()}
