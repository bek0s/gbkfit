"""
How the models of galaxies are linear in their parameters (see
Component.linear_params and Galaxy.linear_params): the forms in which an
objective can solve their elements at each evaluation, rather than fit
them (see params.Solve and objective.solvable). An observation adds the
form of its flux scale (see observation.FluxScale).
"""

import dataclasses


__all__ = [
    'Additive',
    'Orbits'
]


@dataclasses.dataclass(frozen=True)
class Additive:
    """
    The models are the sum of parts, each times one element (e.g. the
    amplitudes of the Gaussians of an MGE): the model with every element
    at 0, and the part of each at 1, give them all (see
    observation.GroupPlan.linear_pieces_d). Observations with data solve
    them together where their parts fall on the same data.
    """


@dataclasses.dataclass(frozen=True)
class Orbits:
    """
    The weights of the orbits of the stars of a spheroid: the moments of
    their light are linear in them in the series of the moments of the
    data (Rix et al. 1997; see objective.OrbitBlock). Observations with
    data that measure them always solve them, by one solve.
    """
