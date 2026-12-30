"""
The parameters of the recipe of a run, as the library describes them.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple

import gbkfit.setup
from gbkfit.config import config_text
from gbkfit.observation import ObservationGroup
from gbkfit.units import format_unit
from gbkfit_server.model import OptionPath, Unit

from .nodes import element_radii_in_setup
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
        The title of the parameter in the library.
    item : str
        The galaxy, the lens or the observation that has the parameter
        (see ParameterOwner).
    owner : OptionPath
        The path of the option that makes the parameter (see
        ParameterOwner).
    size : int or None
        The number of elements; None if the parameter has a single
        value.
    unit : Unit
        The unit of the values.
    period : float or None
        The period of the values; None if they are not periodic.
    radii : tuple of float or None
        The radius of each element (arcsec); None if the elements are
        not at the nodes of a component.
    is_sky_velocity : bool
        Whether the parameter is a velocity along the line of sight.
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
    of the library. The result is empty if the setup cannot be made,
    e.g. because its data are missing.

    Parameters
    ----------
    filename : str
        The file of the recipe. The paths in the recipe are relative to
        its folder.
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
            element_radii_in_setup(group, owner.option, desc),
            name in velocities)
    return parameters


def _sky_velocities(group: ObservationGroup) -> set[str]:
    """
    Return the names of the parameters that are velocities along the
    line of sight. These are the systemic velocities of the components.
    """
    return {
        names[own]
        for galaxy, names in zip(
            group.galaxies(), group.mappings(), strict=True)
        for index in range(len(galaxy.components()))
        if (own := galaxy.component_frame_params(index).vsys) is not None}
