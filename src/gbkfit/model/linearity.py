"""
How the models of galaxies are linear in their parameters
(see Component.linear_params and Galaxy.linear_params): the forms in
which an objective can solve their elements at each evaluation, rather
than fit them (see params.Solve and objective.solvable). An observation
adds the form of its flux scale (see observation.FluxScale).

References
----------
Rix H.-W. et al., 1997, ApJ 488, 702
"""

import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .components import Component


__all__ = [
    'Additive',
    'Orbits',
    'orbit_weights'
]


@dataclasses.dataclass(frozen=True)
class Additive:
    """
    The models are the sum of parts, each times one element (e.g. the
    amplitudes of the Gaussians of an MGE): the model with every element
    at 0, and the part of each at 1, give them all
    (see observation.GroupPlan.linear_pieces_d). Observations with data
    solve them together where their parts fall on the same data.
    """


@dataclasses.dataclass(frozen=True)
class Orbits:
    """
    The weights of the orbits of the stars of a spheroid: the moments of
    their light are linear in them in the series of the moments of the
    data (Rix et al. 1997; see objective.OrbitBlock). Observations with
    data that measure them always solve them, by one solve.
    """


def orbit_weights(component: Component) -> str | None:
    """
    Return the parameter of a component of the weights of the orbits of
    its stars (its parameter of the form Orbits,
    see Component.linear_params; e.g. that of a spheroid of
    Schwarzschild kinematics), if they move on orbits whose weights are
    solved, or None. Its part in the stage of its galaxy does not read
    them: only the observations of the orbits weigh the orbits by them
    (see OrbitMomentsPlan, and objective.OrbitBlock).

    Parameters
    ----------
    component : Component
        The component.

    Returns
    -------
    str or None
        The parameter, if any.
    """
    return next((
        name for name, form in component.linear_params().items()
        if isinstance(form, Orbits)), None)
