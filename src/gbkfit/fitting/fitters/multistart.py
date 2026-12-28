"""
Multi-start: a local fitter run from many starting points, for problems
with several minima.
"""

import math
import typing
from collections.abc import Sequence
from typing import Annotated, Any, NamedTuple

import numpy as np
import scipy.stats
from annotated_types import Gt
from pydantic import PositiveInt

from gbkfit.config import Seed, check_options, config_path
from gbkfit.control import StopControl
from gbkfit.fitting._subfits import Outcome, run_subfits
from gbkfit.fitting.base import (
    Bounds, FitRun, Fitter, FitterInfo, NoSolutionError, fitter_parser)
from gbkfit.fitting.fitparams import FitParam, FitParamBounded, FitParamClass
from gbkfit.fitting.fitters._detail import library_seed
from gbkfit.fitting.problem import FitCounts, FitProblem
from gbkfit.fitting.uncertainty import UncertaintyOptions
from gbkfit.objective import Objective
from gbkfit.params import EvaluationError, ParamSpace, Prior


__all__ = [
    'FitterMultiStart'
]


class FitterMultiStart(Fitter):
    """
    An optimizer (e.g. least squares, CMA-ES) run from many starting
    points, for problems with several minima. The starts are the given
    values, and points spread over the bounds (a scrambled Sobol
    sequence). The distinct minima it finds are the solutions, best
    first, each with its own uncertainty.

    Two minima are the same if they differ by less than 'tolerance'
    times the width of the bounds in every free element.

    The free elements take the options of the optimizer (e.g. sigma for
    CMA-ES), of which min and max are required: the starts are drawn
    between them. Each start runs the optimizer with these options, at
    another initial value (see FitParamBounded.with_value).

    The starts are the sub-fits of the fit, each with a fit problem and
    a random stream of its own: they run at once on the workers of the
    fit, if any (see Fitter.fit), or one after the other, and a fit that
    resumes takes those that finished from its log. The fit counts their
    model evaluations, and its raw results are the outcomes of the
    starts.

    Parameters
    ----------
    local : Fitter
        The optimizer: a fitter whose free elements take an initial
        value and bounds (see FitParamBounded; samplers do not). Its
        seed and uncertainty options are not used (those of multistart
        are); its merit is that of multistart (see Fitter), by which it
        ranks the minima.
    nstarts : int, optional
        The number of starts (the first is the given values).
    nsolutions : int, optional
        The most solutions to keep.
    tolerance : float, optional
        The distance below which two minima are the same, as a fraction
        of the width of the bounds.
    seed : int, optional
        The seed of the starts and the Laplace samples.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the solutions (by default, of
        merit 'aicp': none).

    Raises
    ------
    ValueError
        If the local fitter is not an optimizer, a number is not
        positive, the merit and the uncertainty do not go together
        (see Fitter), or a free element has no min or max (when it
        runs).
    RuntimeError
        If every start fails (when it runs).
    """

    info = FitterInfo('multistart')

    config_titles = dict(
        local='Optimizer',
        nstarts='Starts',
        nsolutions='Maximum solutions',
        tolerance='Distance of distinct minima')

    @staticmethod
    def type() -> str:
        return 'multistart'

    @staticmethod
    def type_title() -> str:
        return 'Multi-start'

    def fit_param_class(self) -> FitParamClass:
        # The options of the local fitter
        return self._local.fit_param_class()

    def libraries(self) -> tuple[str, ...]:
        return self._local.libraries()

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), local=fitter_parser.dump(self._local),
            nstarts=self._nstarts, nsolutions=self._nsolutions,
            tolerance=self._tolerance) | self.dump_common()

    def __init__(
            self,
            local: Fitter,
            nstarts: PositiveInt = 16,
            nsolutions: PositiveInt = 5,
            tolerance: Annotated[float, Gt(0)] = 1e-3,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterMultiStart.__init__, locals())
        super().__init__(seed, uncertainty, local.merit())
        if local.info.family not in ('least_squares', 'optimizer'):
            with config_path('local'):
                raise ValueError(
                    f"must be an optimizer, which starts from an initial "
                    f"value of each free element; '{local.type()}' is not")
        self._local = local
        # It needs what its local fitter needs: e.g. the residuals of
        # the objective, of least squares
        self.info = self.info._replace(needs=local.info.needs)
        self._nstarts = nstarts
        self._nsolutions = nsolutions
        self._tolerance = tolerance

    def local(self) -> Fitter:
        """Return the local fitter."""
        return self._local

    def _tuning(self) -> dict[str, Any]:
        return self._local._tuning()

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        params = typing.cast(list[FitParamBounded], fit_params)
        lower, upper, _ = Bounds.of(params)
        if not np.all(np.isfinite(upper - lower)):
            raise ValueError(
                "multistart needs min and max for every free element")
        starts = [np.array([p.value() for p in params])]
        if self._nstarts > 1:
            sobol = scipy.stats.qmc.Sobol(
                problem.ndim(), rng=library_seed(rng))
            # Sobol points are balanced in powers of 2; drawing a few
            # more and keeping the first is fine
            nsobol = 2 ** math.ceil(math.log2(self._nstarts - 1))
            points = sobol.random(nsobol)[:self._nstarts - 1]
            starts += list(lower + points * (upper - lower))
        seeds = np.random.SeedSequence(
            int(rng.integers(2 ** 63))).spawn(len(starts))
        log = problem.subfit_log()
        if log is not None:
            log.begin(dict(
                start=starts[0].tolist(), min=lower.tolist(),
                max=upper.tolist(), local=fitter_parser.dump(self._local),
                merit=problem.merit(), seed=self.seed()))

        def make(k: int) -> _Start:
            return _Start(
                problem.params(), problem.priors(),
                tuple(p.with_value(v) for v, p in zip(starts[k], params)),
                self._local, problem.merit(), seeds[k])
        ndone = 0
        problem.set_done(0, len(starts), 'starts')

        def report(k: int, outcome: Outcome, logged: bool) -> None:
            nonlocal ndone
            ndone += 1
            counts = outcome['counts']
            problem.add_counts(FitCounts(
                counts['nevals'], counts['nan_nevals'],
                counts['failed_nevals'],
                None if counts['best'] is None else tuple(counts['best'])))
            problem.set_done(ndone, len(starts), 'starts')
        # Each start: its run, or why it failed (e.g. a start where the
        # parameters cannot be evaluated), and its model evaluations
        outcomes = run_subfits(
            problem.objective(), _run_start, make, len(starts),
            problem.pool(), problem.control(), log, report)
        runs = [x for x in outcomes if 'error' not in x]
        starts_info = [
            {key: x[key] for key in ('error', 'cost', 'success') if key in x}
            | dict(nevals=x['counts']['nevals']) for x in outcomes]
        if not runs:
            raise NoSolutionError(
                f"every start of multistart failed; the first: "
                f"{starts_info[0]['error']}")
        # The minima, best first, and the distinct ones among them
        costs = [run['cost'] for run in runs]
        solutions: list[np.ndarray] = []
        for i in np.argsort(costs):
            x = np.array(runs[i]['solution'])
            if not any(np.all(np.abs(x - s) <= self._tolerance
                              * (upper - lower)) for s in solutions):
                solutions.append(x)
        nfailed = len(starts) - len(runs)
        return FitRun(
            solutions=solutions[:self._nsolutions],
            success=any(run['success'] for run in runs),
            message=f"{len(solutions)} distinct minima from "
                    f"{len(starts)} starts ({nfailed} failed)",
            diagnostics=dict(nminima=len(solutions), starts=starts_info),
            raw=outcomes)


class _Start(NamedTuple):
    """
    A start of multistart (see FitterMultiStart): the parameters, the
    priors of the free elements, their options at the start, the local
    fitter, its merit, and the seed of its random stream.
    """
    params: ParamSpace
    priors: Sequence[Prior | None] | None
    fit_params: tuple[FitParamBounded, ...]
    fitter: Fitter
    merit: str
    seed: np.random.SeedSequence


def _run_start(
        objective: Objective,
        start: _Start,
        control: StopControl
) -> Outcome:
    """
    Run the local fitter of a start on an objective of the fit (or a
    copy of it), with a fit problem of its own, until the control stops
    it: its outcome, its minimum (its solution, cost, and whether, and
    how, the fitter converged) or why it failed (e.g. the parameters
    cannot be evaluated at the start), with its model evaluations
    (see FitCounts).

    Raises
    ------
    Stopped
        If the control stopped it.
    """
    problem = FitProblem(
        objective, start.params, start.priors, control=control,
        merit=start.merit)
    try:
        run = start.fitter._run(
            problem, list(start.fit_params),
            np.random.default_rng(start.seed))
        x = run.solutions[0]
        outcome = dict(
            solution=np.asarray(x, dtype=float).tolist(),
            cost=float(problem.cost(x)), success=bool(run.success),
            message=str(run.message))
    except (EvaluationError, NoSolutionError, ValueError) as e:
        # A failed start, not a failed fit: one whose parameters cannot
        # be evaluated, or whose fitter fails (e.g. CMA-ES without a
        # point of a finite chi2, or a ValueError of scipy's
        # least_squares at a start whose residuals are not finite)
        outcome = dict(error=str(e))
    finally:
        problem.close()
    return outcome | dict(counts=problem.counts()._asdict())
