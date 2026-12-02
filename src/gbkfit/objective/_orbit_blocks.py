"""
The solves of the weights of orbits of an objective (OrbitBlock): the
weights of the orbits of the stars of a spheroid (see model.Orbits),
solved to fit the observations with data that measure them, whose models
are linear in them in the series of their data (see OrbitRecording).
"""

import functools
from collections.abc import Mapping, Sequence

import numpy as np

from gbkfit.observation import GroupPlan, ModelData
from gbkfit.params import (
    ParamValues, ParamView, Solution, Solve, StageCache, solve_together_rows)
from gbkfit.utils import threadutils
from ._block import BasisBlock
from ._comparisons import Comparison
from ._orbit_series import OrbitRecording, OrbitSeries
from ._solvable import OrbitElements


__all__ = [
    'OrbitBlock',
    'orbit_block'
]


# The most threads of BLAS in the solves of the weights of orbits
# (see OrbitBlock.solve): more lose to their overheads (an AICp solve of
# 20000 weights on 1, 4, 8 and 22 threads of a 16-core laptop: 0.84,
# 0.48, 0.52 and 2.1 s for 305 rows; 29, 12.4, 12.8 and 18.7 s for 2495)
_BLAS_THREADS = 4


class OrbitBlock(BasisBlock):
    """
    The weights of the orbits of the stars of a spheroid, solved
    together to fit the moments of the bins of the observations with
    data that see them (see Objective), and the models of those
    observations that the objective compares with their data
    (see models).

    It records the orbits of the state of the spheroid (in the plan of
    the group, see GroupPlan.galaxy_states) in the series of the data of
    the bins (see OrbitRecording): the model of each moment of a bin is
    linear in the weights f there (see OrbitSeries), base + slope
    (moments @ f). Its comparison gives its residual c (model - data)
    (see Comparison.pointwise_factors): the rows of the data, c slope
    moments, and their targets, c (data - base). The constraints of the
    light of the orbits give the rows of constraints, which count with
    the prior of the weights (see solve_together_rows).

    The orbits are recorded again only when the parameters the recording
    reads (see OrbitRecording.reads) or the state of the spheroid
    change. The factors c read the parameters of the likelihoods of the
    observations (e.g. a fitted noise) alone: a solve keeps its solution
    while they and the recording keep theirs (see solve), e.g. while
    another observation of the group moves.

    Parameters
    ----------
    recording : OrbitRecording
        The recording of the orbits in the series of the data of its
        observations.
    group_plan : GroupPlan
        The plan of the group.
    comparisons : Mapping of int to Comparison
        The comparison of each observation with data of the group, by
        index.
    elements : Sequence of str
        The names of the elements of its weights, in their order.
    solve : Solve
        Their solve.
    """

    def __init__(
            self,
            recording: OrbitRecording,
            group_plan: GroupPlan,
            comparisons: Mapping[int, Comparison],
            elements: Sequence[str],
            solve: Solve
    ):
        self._recording = recording
        self._comparisons = tuple(
            comparisons[i] for i in recording.observations())
        # (the data of each observation, 0 where missing, by key)
        self._data = tuple(
            {key: np.nan_to_num(np.asarray(dataset[key].data(), float))
             for key in dataset}
            for dataset in (
                comparison.dataset() for comparison in self._comparisons))
        self._elements = tuple(elements)
        self._solve = solve
        self._group_plan = group_plan
        # The cache of its recordings: of the parameters the recording
        # reads, taking the state of the spheroid (its orbits); and that
        # of its solutions: of the parameters of the likelihoods of its
        # observations, taking its recordings
        self._series_cache: StageCache[OrbitSeries] = StageCache(
            recording.reads(),
            (group_plan.state_cache(*recording.component()),))
        self._cache: StageCache[Solution] = StageCache(
            (name for comparison in self._comparisons
             for name in comparison.likelihood().pdescs()),
            (self._series_cache,))

    def recording(self) -> OrbitRecording:
        """Return the recording."""
        return self._recording

    def elements(self) -> tuple[str, ...]:
        """Return the names of the elements of its weights."""
        return self._elements

    def likelihood(self) -> str:
        """
        Return what the log-likelihood takes of their values
        (see Solve).
        """
        return self._solve.likelihood()

    def close(self) -> None:
        """
        Release the memory of its recording (see OrbitRecording.close)
        and of its last solve; the next solve allocates it again.
        """
        self._recording.close()
        self._series_cache.forget()
        self._cache.forget()

    def solve(self, params: ParamValues) -> Solution:
        """
        Solve the weights at the values of the parameters, of the orbits
        in the series of the bins (see series), with BLAS on at most
        _BLAS_THREADS threads, and return them, with the residuals of
        the constraints of the light before those of their prior: those
        of its last solve if the parameters of the likelihoods of its
        observations and the recording are the same (see the class).
        """
        with self._group_plan.timers().measure('objective_orbits'), \
                threadutils.blas_limit(_BLAS_THREADS):
            series = self.series(params)
            return self._cache.evaluate(
                params, functools.partial(self._solved, series))

    def solved(
            self, params: ParamValues, solution: Solution
    ) -> ParamValues:
        return params | {self._recording.weights(): solution.values}

    def series(self, params: ParamValues) -> OrbitSeries:
        """
        Return the orbits in the series of the bins of its observations
        at the values of the parameters (see OrbitRecording.record), in
        the states of the galaxies of the plan there, with BLAS on one
        thread: those of its last recording if the parameters the
        recording reads and the state of the spheroid are the same.
        """
        plan = self._group_plan
        with plan.lock():
            states = plan.galaxy_states(params)
            with plan.timers().measure('model_orbits'), \
                    threadutils.single_threaded_blas():
                return self._series_cache.evaluate(params, functools.partial(
                    self._recording.record, states=states))

    def models(self, params: ParamValues) -> dict[int, ModelData]:
        """
        Return the models of its observations that the objective
        compares with their data, by index, on their drivers: the orbits
        in the series of their data (see series) at the weights in the
        parameters (see OrbitRecording.model_d).
        """
        series = self.series(params)
        return {
            i: self._recording.model_d(series, i, params)
            for i in self._recording.observations()}

    def _solved(self, series: OrbitSeries, params: ParamView) -> Solution:
        """
        Solve the weights (see solve), at the values of the parameters
        of the likelihoods of its observations.
        """
        rows, targets = [], []
        for comparison, data, i in zip(
                self._comparisons, self._data,
                self._recording.observations()):
            factors = comparison.pointwise_factors(
                series.moments[i].keys(), params)
            for key, moment in series.moments[i].items():
                factor = factors[key]
                rows.append((factor * moment.slope)[:, None] * moment.moments)
                targets.append(factor * (data[key] - moment.base))
        rows = np.vstack((*rows, series.light_rows))
        targets = np.concatenate((*targets, series.light_targets))
        ndata = len(rows) - len(series.light_rows)
        solution = solve_together_rows(
            [self._solve], [len(self._elements)], rows, targets, ndata)
        residuals = rows[ndata:] @ solution.values - targets[ndata:]
        return Solution(
            solution.values,
            np.concatenate((residuals, solution.residuals)),
            solution.log_term, solution.m_eff)


def orbit_block(
        group_plan: GroupPlan,
        comparisons: Mapping[int, Comparison],
        weights: OrbitElements
) -> OrbitBlock:
    """
    Return the block of the solved weights of the orbits of the stars of
    a spheroid of a group plan (see OrbitBlock), of the comparison of
    each observation with data (by index): its recording in the series
    of the data of the observations that measure them.
    """
    observations = weights.observations
    recording = OrbitRecording(
        group_plan.group(), weights.galaxy, weights.component, observations,
        [comparisons[i].dataset() for i in observations],
        group_plan.galaxy_drivers()[weights.galaxy],
        [group_plan.observation_drivers()[i] for i in observations])
    return OrbitBlock(
        recording, group_plan, comparisons, weights.elements, weights.solve)
