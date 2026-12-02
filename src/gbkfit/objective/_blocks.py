"""
The blocks of the solved elements of an objective (see make_blocks), by
the form in which the models are linear in them (see solved_elements):
sums of parts (AdditiveBlock), weights of orbits (OrbitBlock), and flux
scales (ScaleBlock).
"""

from collections.abc import Mapping

from gbkfit.observation import GroupPlan
from ._additive_blocks import AdditiveBlock
from ._block import BasisBlock
from ._comparisons import Comparison
from ._orbit_blocks import orbit_block
from ._scale_blocks import FluxScales, ScaleBlock
from ._solvable import SolvedElements


__all__ = [
    'make_blocks'
]


def make_blocks(
        group_plan: GroupPlan,
        comparisons: Mapping[int, Comparison],
        solved: SolvedElements
) -> tuple[tuple[BasisBlock, ...], FluxScales]:
    """
    Return the blocks of the solved elements of an objective of a group
    plan, of the comparison of each observation with data (by index) and
    its solved elements by form (see solved_elements): those that the
    models are linear in, solved before the models (of the forms
    Additive and Orbits; independent of each other, see check_solves),
    and the flux scales, solved after them.
    """
    additive = tuple(
        AdditiveBlock(
            elements.elements, elements.runs, elements.observations,
            group_plan, comparisons)
        for elements in solved.additive)
    orbits = tuple(
        orbit_block(group_plan, comparisons, weights)
        for weights in solved.orbits)
    scales = FluxScales(group_plan, tuple(
        ScaleBlock(
            elements.observation, elements.param, elements.indices,
            elements.scale, elements.solve, comparisons[elements.observation])
        for elements in solved.scales), comparisons)
    return (*additive, *orbits), scales
