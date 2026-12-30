"""The radii of the nodes of components, e.g. of the rings of a disk."""

from collections.abc import Mapping, Sequence
from typing import Any

from gbkfit.config import from_config
from gbkfit.model import Galaxy, Nodes
from gbkfit.observation import ObservationGroup
from gbkfit.params import ParamDesc
from gbkfit_server.errors import MISTAKES


__all__ = [
    'element_radii',
    'element_radii_in_setup',
    'node_radii'
]


def node_radii(component: Mapping[str, Any]) -> tuple[float, ...] | None:
    """
    Return the radii of the nodes of a component (arcsec), from its
    options; None if the options give no nodes, or nodes that are not
    valid.
    """
    nodes = component.get('rnodes')
    if nodes is None:
        return None
    try:
        made = Nodes(nodes) if isinstance(nodes, list) \
            else from_config(nodes, Nodes)
    except MISTAKES:
        return None
    return made.radii()


def element_radii(
        galaxy: Galaxy, owner: Sequence[str | int], description: ParamDesc
) -> tuple[float, ...] | None:
    """
    Return the radius of each element of a parameter of a galaxy
    (arcsec); None if the elements are not the values of the parameter
    at the nodes of a component.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    owner : Sequence
        The option of the galaxy that makes the parameter.
    description : ParamDesc
        The description of the parameter by the library.
    """
    match owner:
        case ('components', int(index), *_) if not description.is_scalar():
            radii = node_radii(galaxy.components()[index].dump())
            if radii is not None and len(radii) == description.size():
                return radii
    return None


def element_radii_in_setup(
        group: ObservationGroup, owner: Sequence[str | int],
        description: ParamDesc
) -> tuple[float, ...] | None:
    """
    Return the radius of each element of a parameter of a setup (see
    element_radii).

    Parameters
    ----------
    group : ObservationGroup
        The observations and the galaxies of the setup.
    owner : Sequence
        The option of the setup that makes the parameter.
    description : ParamDesc
        The description of the parameter by the library.
    """
    match owner:
        case ('galaxies', int(index), *option):
            return element_radii(
                group.galaxies()[index], option, description)
    return None
