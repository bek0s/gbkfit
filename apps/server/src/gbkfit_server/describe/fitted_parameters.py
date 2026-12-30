"""What the library says of the parameters of the recipe of a run."""

from collections.abc import Mapping
from typing import Any, NamedTuple

import gbkfit.setup
from gbkfit.config import config_text
from gbkfit.observation import ObservationGroup
from gbkfit.units import format_unit
from gbkfit_server.model import OptionPath, Unit

from .owners import parameter_owners


__all__ = [
    'FittedParameter',
    'fitted_parameters'
]


class FittedParameter(NamedTuple):
    """
    A parameter of a fit.

    Attributes
    ----------
    title : str or None
    item : str
        See ParameterOwner.
    owner : OptionPath
        Its option (see ParameterOwner).
    size : int or None
        Its number of elements; None if it has one value.
    unit : Unit
    period : float or None
        What its values repeat after; None if they do not.
    radii : tuple of float or None
        The radius of the ring of each element (arcsec); None if they
        are of no rings.
    is_sky_velocity : bool
        Whether it is a velocity along the line of sight.
    """
    title: str | None = None
    item: str = ''
    owner: OptionPath = ()
    size: int | None = None
    unit: Unit = None
    period: float | None = None
    radii: tuple[float, ...] | None = None
    is_sky_velocity: bool = False


def fitted_parameters(
        filename: str, recipe: Mapping[str, Any]
) -> dict[str, FittedParameter]:
    """
    Return the parameters of the recipe of a run, by name, in the order
    of the library; none if it cannot be set up (e.g. without its data).

    Parameters
    ----------
    filename : str
        The file of the recipe, which its paths are relative to.
    recipe : Mapping
        The recipe, in the current version of the format.
    """
    description = gbkfit.setup.describe(
        filename, {filename: config_text(recipe)})
    group = description.group
    if group is None:
        return {}
    pdescs = group.pdescs() if description.params is None \
        else description.params.pdescs()
    owners = parameter_owners(group, pdescs)
    velocities = _sky_velocities(group)
    parameters = {}
    for name, desc in pdescs.items():
        owner = owners[name]
        unit = desc.unit()
        size = None if desc.is_scalar() else desc.size()
        parameters[name] = FittedParameter(
            desc.title(), owner.item, owner.option, size,
            None if unit is None else format_unit(unit), desc.period(),
            _radii_of(group, owner.option, size), name in velocities)
    return parameters


def _sky_velocities(group: ObservationGroup) -> set[str]:
    """
    Return the names of the parameters of a group that are velocities
    along the line of sight: the systemic ones of its components.
    """
    return {
        names[own]
        for galaxy, names in zip(
            group.galaxies(), group.mappings(), strict=True)
        for index in range(len(galaxy.components()))
        if (own := galaxy.component_frame_params(index).vsys) is not None}


def _radii_of(
        group: ObservationGroup, owner: OptionPath, size: int | None
) -> tuple[float, ...] | None:
    """
    Return the radii of the rings that the elements of a parameter are
    of, of its option and its size: those of its component, if it has
    one element for each; None if it has not.
    """
    match owner:
        case ('galaxies', int(galaxy), 'components', int(component), *_):
            constants = group.galaxies()[galaxy].components()[component] \
                .constants()
            radii = tuple(constants.get('rnodes', ()))
            return radii if len(radii) == size else None
    return None
