"""
What a galaxy gives its components, and the checks that it gives what
they need (see Need): when it is made (check_needs, check_densities), or
of what it gives, asked before (galaxy_gives, check_given).
"""

from collections.abc import Iterable, Mapping

from ._capabilities import Capability, Need
from .gravity import Gravity
from .mass import MassModel


def galaxy_gives(
        mass_model: MassModel | None,
        gravity: Gravity,
        has_distance: bool
) -> dict[Capability, str | None]:
    """
    Return what a galaxy of a mass model (None without mass), a gravity
    and a distance or not gives its components: of each capability, None
    if it gives it, or else why not. Its distance needs no mass.
    """
    distance = None if has_distance else "it has no distance: give it one"
    if mass_model is None:
        return {capability: "it has no mass" for capability in Capability} \
            | {Capability.DISTANCE: distance}
    return {Capability.MASS: None, Capability.DISTANCE: distance} \
        | gravity.gives(mass_model)


def check_needs(
        needs: Iterable[Need],
        mass_model: MassModel | None,
        gravity: Gravity,
        has_distance: bool
) -> None:
    """
    Check that a galaxy of a mass model (None without mass), a gravity
    and a distance or not gives what its components need
    (see galaxy_gives and check_given).

    Raises
    ------
    ValueError
        If the galaxy does not give a need, saying what needs it.
    """
    check_given(
        needs, galaxy_gives(mass_model, gravity, has_distance), mass_model)


def check_given(
        needs: Iterable[Need],
        gives: Mapping[Capability, str | None],
        mass_model: MassModel | None
) -> None:
    """
    Check that a galaxy of a mass model (None without mass) that gives
    the capabilities given (of each, None if it gives it, or else why
    not; see galaxy_gives) gives what needs need. Without mass, only the
    needs of the mass alone fail: those of the rest of what the mass
    gives come with them.

    Raises
    ------
    ValueError
        If the galaxy does not give a need, saying what needs it.
    """
    names = [] if mass_model is None \
        else [component.name() for component in mass_model.components()]
    for need in needs:
        if mass_model is None:
            if need.capability is Capability.MASS and not need.densities:
                raise ValueError(need.what)
            continue
        if need.fluid:
            mass_model.check_fluid(need.densities, f"{need.what} of its fluid")
        if unknown := [name for name in need.densities if name not in names]:
            raise ValueError(
                f"{need.what} of the mass components {unknown}, which its "
                f"galaxy does not have; its mass components: {names}")
        if (reason := gives[need.capability]) is not None:
            raise ValueError(
                f"{need.what}, which it does not give: {reason}")


def check_densities(needs: Iterable[Need], mass_model: MassModel) -> None:
    """
    Check that the mass components whose densities (or surface
    densities) needs take give them, in their galaxy
    (see MassModel.gives_density and
    MassComponent.gives_surface_density).

    Raises
    ------
    ValueError
        If one does not, saying what takes it.
    """
    # At load, not as an error of the first evaluation, which would end
    # a fit
    for need in needs:
        kind = 'surface density' if need.surface else 'density'
        for name in need.densities:
            gives = mass_model.component(name).gives_surface_density() \
                if need.surface else mass_model.gives_density(name)
            if not gives:
                raise ValueError(
                    f"{need.what} of the mass component {name!r}, which "
                    f"does not give its {kind} (e.g. a halo of a profile "
                    f"without a projection, a thin disk, a table or a user "
                    f"component)")
