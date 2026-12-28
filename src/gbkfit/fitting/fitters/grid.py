"""
The brute-force grid.
"""

import math
import typing
from collections.abc import Mapping
from typing import Annotated, Any, Self

import numpy as np
from annotated_types import Ge
from pydantic import PositiveInt

from gbkfit.config import InputError, Seed, check_options
from gbkfit.control import Stopped
from gbkfit.fitting.base import (
    FitRun, Fitter, FitterInfo, MeritChoice, NoSolutionError)
from gbkfit.fitting.fitparams import FitParam
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.progress import FitWork
from gbkfit.fitting.uncertainty import UncertaintyOptions
from gbkfit.params import FreeElement, Prior


__all__ = [
    'FitParamGrid',
    'FitterGrid'
]


class FitParamGrid(FitParam):
    """
    The options of a free element for a grid: its range, the number of
    its values, evenly spaced from the minimum to the maximum (both
    included), and its prior, if any (its chi-square counts in the cost
    of each point).

    Parameters
    ----------
    minimum, maximum : float
        The range (of an element: its bounds, or the support of its
        prior).
    n : int
        The number of values, at least 2 (of an element: its own, or by
        default that of the fitter).
    prior : Prior, optional
        The prior.

    Raises
    ------
    ValueError
        If the range is not finite or is empty, or n is not an integer
        of at least 2.
    """

    properties = ('min', 'max', 'n', 'prior')

    @classmethod
    def of(
            cls, element: FreeElement, defaults: Mapping[str, Any]
    ) -> Self:
        n = element.n() if element.n() is not None else defaults.get('n')
        if n is None:
            raise InputError(
                "a grid needs option 'n' (the number of values), of the "
                "element or of the fitter", ['n'])
        element.check_bounded("a grid needs option '{}'")
        return cls(element.minimum(), element.maximum(), n, element.prior())

    def __init__(
            self,
            minimum: float,
            maximum: float,
            n: int,
            prior: Prior | None = None
    ):
        if not (math.isfinite(minimum) and math.isfinite(maximum)
                and minimum < maximum):
            raise ValueError(
                f"the range of a grid must be finite and not empty; it is "
                f"[{minimum}, {maximum}]")
        if isinstance(n, bool) or not isinstance(n, int) or n < 2:
            raise InputError(
                f"option 'n' must be an integer of at least 2 (a fixed "
                f"value is not free); it is {n!r}", ['n'])
        self._minimum = float(minimum)
        self._maximum = float(maximum)
        self._n = n
        self._prior = prior

    def minimum(self) -> float:
        return self._minimum

    def maximum(self) -> float:
        return self._maximum

    def prior(self) -> Prior | None:
        return self._prior

    def values(self) -> np.ndarray:
        """Return its values on the grid."""
        return np.linspace(self._minimum, self._maximum, self._n)


class FitterGrid(Fitter):
    """
    A brute-force grid: the chi-square (or the AICp) at every
    combination of the values of the free elements. Like 3D Barolo's
    SPACEPAR, it evaluates the merit (see merit) at each point of the
    grid (see FitParamGrid), with the chi-square of the priors, if any
    (the cost of the optimizers; see FitProblem.cost), in batches. Its
    best solution is the point of the lowest. With two free elements and
    the others fixed, it maps how they trade off (e.g. the inclination
    and the rotation of a ring: free one element of each node-wise
    parameter).

    Its diagnostics 'grid' hold the names of the free elements, the
    values of each on the grid ('axes') and the cost of every point
    ('cost'; of the shape of the grid, the first element along the first
    axis; inf where the parameters cannot be evaluated, NaN where a
    stopped grid did not evaluate it).

    Parameters
    ----------
    batch : int, optional
        The number of points evaluated together.
    max_points : int, optional
        The most points the grid may have.
    n : int, optional
        The number of values of the free elements without their own
        (see FitParamGrid).
    merit : {'chi2', 'aicp'}, optional
        What it minimises (see Fitter): the chi-square, or the AICp.
    seed : int, optional
        The seed of the random numbers (of its uncertainty).
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution (by
        default, of merit 'aicp': none).

    Raises
    ------
    ValueError
        If batch or max_points is not positive, n is not an integer of
        at least 2, the merit and the uncertainty do not go together
        (see Fitter), or the grid has more than max_points points (when
        it runs).

    References
    ----------
    Di Teodoro, E. M., & Fraternali, F. 2015, MNRAS, 451, 3021
        (3D Barolo)
    """

    info = FitterInfo('grid', fit_param_class=FitParamGrid)

    config_titles = dict(
        batch='Points per batch',
        max_points='Maximum points',
        n='Values per element')

    @staticmethod
    def type() -> str:
        return 'grid'

    @staticmethod
    def type_title() -> str:
        return 'Grid search'

    def libraries(self) -> tuple[str, ...]:
        return ()

    def work(self, fit_params: Mapping[str, FitParam]) -> FitWork:
        params = typing.cast(Mapping[str, FitParamGrid], fit_params)
        return FitWork(1, 'point', math.prod(
            len(param.values()) for param in params.values()))

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), batch=self._batch, max_points=self._max_points,
            n=self._n, merit=self.merit()) | self.dump_common()

    def __init__(
            self,
            batch: PositiveInt = 1000,
            max_points: PositiveInt = 1_000_000,
            n: Annotated[int, Ge(2)] | None = None,
            merit: MeritChoice = 'chi2',
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterGrid.__init__, locals())
        super().__init__(seed, uncertainty, merit)
        self._batch = batch
        self._max_points = max_points
        self._n = n

    def _tuning(self) -> dict[str, Any]:
        return {} if self._n is None else dict(n=self._n)

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        params = typing.cast(list[FitParamGrid], fit_params)
        axes = [param.values() for param in params]
        shape = tuple(len(axis) for axis in axes)
        npoints = math.prod(shape)
        if npoints > self._max_points:
            raise ValueError(
                f"the grid has {npoints} points, more than max_points "
                f"({self._max_points}): give fewer values, or a larger "
                f"max_points")
        points = np.stack(
            np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(axes))
        # A grid asked to stop keeps the points it evaluated; each batch
        # counts in its progress
        costs = np.full(npoints, np.nan)
        stopped = False
        problem.set_done(0, npoints, 'points')
        for start in range(0, npoints, self._batch):
            end = min(start + self._batch, npoints)
            try:
                costs[start:end] = problem.cost_batch(points[start:end])
            except Stopped:
                stopped = True
                break
            problem.set_done(end, npoints, 'points')
        best = problem.best()
        if best is None and stopped:
            raise Stopped("the grid was stopped before a finite cost")
        if best is None:
            raise NoSolutionError(
                "the grid found no point with a finite cost")
        nevaluated = int(np.count_nonzero(~np.isnan(costs)))
        message = (
            f'stopped after {nevaluated} of {npoints} points' if stopped
            else f'evaluated the {npoints} points of the grid')
        return FitRun(
            solutions=[best[0]],
            success=not stopped,
            message=message,
            diagnostics=dict(grid=dict(
                names=list(problem.names()),
                axes=[axis.tolist() for axis in axes],
                cost=costs.reshape(shape).tolist())))
