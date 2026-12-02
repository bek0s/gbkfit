"""
The blocks of the objective: solved elements that it solves together
(see Objective).
"""

import abc

from gbkfit.observation import ModelData
from gbkfit.params import ParamValues, Solution


__all__ = [
    'BasisBlock',
    'Block'
]


class Block(abc.ABC):
    """
    Solved elements that the objective solves together, by the form in
    which the models are linear in them (see solvable): those of the
    flux scale of an observation (ScaleBlock), of sums of parts of the
    models (AdditiveBlock, e.g. amplitudes of the light), or the weights
    of orbits (OrbitBlock).
    """

    @abc.abstractmethod
    def elements(self) -> tuple[str, ...]:
        """Return the names of the elements, in their order."""

    @abc.abstractmethod
    def likelihood(self) -> str:
        """
        Return what the log-likelihood takes of their values
        (see Solve.likelihood).
        """

    def close(self) -> None:
        """
        Release its memory, if any; the next solve allocates it again.
        """


class BasisBlock(Block):
    """
    Solved elements that the models are linear in, solved before the
    models are evaluated at their values (see Objective): of sums of
    parts of the models (AdditiveBlock) or the weights of orbits
    (OrbitBlock).
    """

    @abc.abstractmethod
    def solve(self, params: ParamValues) -> Solution:
        """
        Solve the elements at the values of the parameters, and return
        them. It overwrites the residuals of the comparisons of its
        observations.
        """

    @abc.abstractmethod
    def solved(
            self, params: ParamValues, solution: Solution
    ) -> ParamValues:
        """
        Return the values of the parameters with the elements at their
        values in a solution of them (copies of those it changes).
        """

    def models(self, params: ParamValues) -> dict[int, ModelData]:
        """
        Return the models of the observations that the objective
        compares with their data that it gives in place of the plan of
        the group, by index, on their drivers, at the values of the
        parameters (with its elements at theirs, see solved): e.g. the
        orbits in the series of the data, which the weights of orbits
        are solved in (see OrbitBlock); none by default.
        """
        return {}
