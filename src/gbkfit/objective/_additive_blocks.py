"""
The solves of the elements of the form Additive of an objective
(AdditiveBlock): elements of parameters that the models are sums of
parts in (e.g. amplitudes of the light of components;
see model.Additive), solved together to fit the observations whose
models take them (see GroupPlan.linear_pieces_d).
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from gbkfit.driver import DeviceArray
from gbkfit.observation import GroupPlan
from gbkfit.params import (
    ParamValues, Solution, Solve, element_name, solve_together,
    with_elements)
from ._block import BasisBlock
from ._comparisons import Comparison


__all__ = [
    'AdditiveBlock'
]


class _Sums(NamedTuple):
    """
    The memory of the sums of the elements of an observation
    (see AdditiveBlock), in float64: the rows R and the residuals r of
    the base, on its device, and N = R R^T and R r on the host (h) and
    the device (d).
    """
    rows: DeviceArray
    residuals: DeviceArray
    h_normal: np.ndarray
    d_normal: DeviceArray
    h_rhs: np.ndarray
    d_rhs: DeviceArray


class AdditiveBlock(BasisBlock):
    """
    Elements of parameters that the models are sums of parts in
    (see model.Additive; e.g. amplitudes of the light of components),
    solved together (see solve_together), where their parts of the model
    fall on the same data: in one or several observations
    (see Objective).

    The plan of the group gives the models of the observations as sums
    of parts in them (see GroupPlan.linear_pieces_d): the base, with
    them at 0, and the piece of each. The comparison of each observation
    weighs the pieces, the rows R (see Comparison.weighted_pieces), and
    gives the residuals r of the base (see Comparison.evaluate): the
    sums over the observations of N = R R^T and b = -R r are the normal
    equations of the elements.

    Parameters
    ----------
    elements : Sequence of tuple
        The elements: each the name of its parameter and its index (None
        for a scalar), in runs of one solve.
    runs : Sequence of tuple
        The runs of the elements of one solve: the solve, and the number
        of its elements.
    observations : Sequence of int
        The observations with data whose models take them, by index.
    group_plan : GroupPlan
        The plan of the observations, which gives their pieces.
    comparisons : Mapping of int to Comparison
        The comparison of each observation with data of the group, by
        index.
    """

    def __init__(
            self,
            elements: Sequence[tuple[str, int | None]],
            runs: Sequence[tuple[Solve, int]],
            observations: Sequence[int],
            group_plan: GroupPlan,
            comparisons: Mapping[int, Comparison]
    ):
        drivers = group_plan.observation_drivers()
        self._keys = tuple(elements)
        self._elements = tuple(
            element_name(*element) for element in elements)
        self._runs = tuple(runs)
        self._observations = tuple(observations)
        self._group_plan = group_plan
        self._comparisons = tuple(comparisons[i] for i in observations)
        self._drivers = tuple(drivers[i] for i in observations)
        self._sums: list[_Sums] = []

    def observations(self) -> tuple[int, ...]:
        """
        Return the observations with data whose models take them, by
        index.
        """
        return self._observations

    def elements(self) -> tuple[str, ...]:
        """Return the names of the elements, in their order."""
        return self._elements

    def likelihood(self) -> str:
        """
        Return what the log-likelihood takes of their values (see Solve;
        one for all, see check_together).
        """
        return self._runs[0][0].likelihood()

    def close(self) -> None:
        """Release its memory; the next solve allocates it again."""
        self._sums = []

    def solve(self, params: ParamValues) -> Solution:
        """
        Solve the elements from the pieces of the models of their
        observations at the values of the parameters
        (see GroupPlan.linear_pieces_d), and return them. It overwrites
        the residuals of the comparisons of the observations.
        """
        if not self._sums:
            self._prepare()
        pieces = self._group_plan.linear_pieces_d(
            params, self._keys, self._observations)
        size = len(self._keys)
        normal = np.zeros((size, size))
        rhs = np.zeros(size)
        for i, comparison, driver, sums in zip(
                self._observations, self._comparisons, self._drivers,
                self._sums):
            comparison.weighted_pieces(pieces[i], params, sums.rows)
            comparison.evaluate(pieces[i].base, params, {})
            driver.mem_copy_d2d(comparison.residual_vector_d(), sums.residuals)
            driver.math_matmul(sums.rows, sums.rows.T, out=sums.d_normal)
            driver.math_matmul(sums.rows, sums.residuals, out=sums.d_rhs)
            driver.mem_copy_d2h(sums.d_normal, sums.h_normal)
            driver.mem_copy_d2h(sums.d_rhs, sums.h_rhs)
            normal += sums.h_normal
            rhs -= sums.h_rhs
        return solve_together(
            [solve for solve, _ in self._runs],
            [count for _, count in self._runs], normal, rhs)

    def solved(
            self, params: ParamValues, solution: Solution
    ) -> ParamValues:
        return with_elements(params, self._keys, solution.values)

    def _prepare(self) -> None:
        """Allocate the memory of the sums of each observation."""
        size = len(self._keys)
        self._sums = []
        for comparison, driver in zip(self._comparisons, self._drivers):
            nvalues = comparison.residual_vector_d().size
            self._sums.append(_Sums(
                driver.mem_alloc_d((size, nvalues), np.float64),
                driver.mem_alloc_d(nvalues, np.float64),
                *driver.mem_alloc_s((size, size), np.float64),
                *driver.mem_alloc_s(size, np.float64)))
