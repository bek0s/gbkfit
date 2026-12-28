"""
The UltraNest nested sampler.
"""

import contextlib
import logging
from collections.abc import Callable, Generator
from typing import Annotated, Any

import numpy as np
from annotated_types import Gt
from pydantic import PositiveInt

from gbkfit.config import Seed, check_options
from gbkfit.fitting.base import FitRun, Fitter, FitterInfo
from gbkfit.fitting.fitters._detail import (
    LOWEST_LOG_LIKELIHOOD, corrected_evidence, library_seed, seeded_globals)
from gbkfit.fitting.fitparams import FitParam, FitParamPrior
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.result import Evidence
from gbkfit.fitting.uncertainty import UncertaintyOptions


__all__ = [
    'FitterUltraNest'
]


class FitterUltraNest(Fitter):
    """
    Nested sampling with UltraNest (Buchner 2021): MLFriends regions,
    with as many live points as the posterior needs. It gives the
    posterior (weighted samples) and the evidence with its error; its
    best solution is the sample with the highest likelihood.

    The free elements take a prior (or min and max for a uniform prior;
    see FitParamPrior). The likelihood is evaluated in batches. Priors
    on several parameters go into the likelihood (a nested sampler
    draws each element alone), and a second run, on them alone,
    normalises the evidence.

    Parameters
    ----------
    min_num_live_points : int, optional
        The fewest live points.
    dlogz : float, optional
        The error of the evidence at which sampling stops.
    frac_remain : float, optional
        The largest fraction of the evidence left in the live points
        when sampling stops.
    min_ess : int, optional
        The fewest effective samples of the posterior.
    max_ncalls : int, optional
        The most likelihood evaluations of each run (by default, no
        limit).
    verbose : bool, optional
        Whether UltraNest reports its progress.
    seed : int, optional
        The seed of the random numbers.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution (by
        default, none: the samples give it).

    Raises
    ------
    ValueError
        If a number is not positive.

    References
    ----------
    Buchner, J. 2016, Stat. Comput., 26, 383 (RadFriends)
    Buchner, J. 2019, PASP, 131, 108005 (MLFriends)
    Buchner, J. 2021, JOSS, 6, 3001 (UltraNest)
    Skilling, J. 2006, Bayesian Anal., 1, 833 (nested sampling)
    """

    info = FitterInfo(
        'nested', ('posterior', 'evidence'), fit_param_class=FitParamPrior)

    config_titles = dict(
        min_num_live_points='Minimum live points',
        dlogz='Error of the evidence to stop at',
        frac_remain='Fraction of the evidence left',
        min_ess='Minimum effective samples',
        max_ncalls='Maximum evaluations',
        verbose='Print the progress')

    requires = {'ultranest': "pip install 'gbkfit[ultranest]'"}

    @staticmethod
    def type() -> str:
        return 'ultranest'

    @staticmethod
    def type_title() -> str:
        return 'UltraNest'

    def libraries(self) -> tuple[str, ...]:
        return ('ultranest',)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), min_num_live_points=self._min_num_live_points,
            dlogz=self._dlogz, frac_remain=self._frac_remain,
            min_ess=self._min_ess, max_ncalls=self._max_ncalls,
            verbose=self._verbose) | self.dump_common()

    def __init__(
            self,
            min_num_live_points: PositiveInt = 400,
            dlogz: Annotated[float, Gt(0)] = 0.5,
            frac_remain: Annotated[float, Gt(0)] = 0.01,
            min_ess: PositiveInt = 400,
            max_ncalls: PositiveInt | None = None,
            verbose: bool = False,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterUltraNest.__init__, locals())
        super().__init__(seed, uncertainty)
        self._min_num_live_points = min_num_live_points
        self._dlogz = dlogz
        self._frac_remain = frac_remain
        self._min_ess = min_ess
        self._max_ncalls = max_ncalls
        self._verbose = verbose

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        result = self._sample(
            problem, problem.nested_log_likelihood_batch, rng)
        evidence = _evidence(result)
        stopped = self._stopped(result)
        message = 'stopped by max_ncalls' if stopped else 'converged'
        if problem.has_joint_priors():
            normalisation = self._sample(
                problem, problem.joint_prior_log_density_batch, rng)
            evidence = corrected_evidence(evidence, _evidence(normalisation))
            if not stopped and self._stopped(normalisation):
                stopped = True
                message = 'the run on the joint priors stopped by max_ncalls'
        weighted = result['weighted_samples']
        return FitRun(
            solutions=[np.asarray(result['maximum_likelihood']['point'])],
            success=not stopped,
            message=message,
            samples=np.asarray(weighted['points']),
            weights=np.asarray(weighted['weights']),
            evidence=evidence,
            diagnostics=dict(
                ncall=int(result['ncall']), niter=int(result['niter']),
                ess=float(result['ess'])),
            raw=result)

    def _sample(
            self,
            problem: FitProblem,
            log_likelihood: Callable[[np.ndarray], np.ndarray],
            rng: np.random.Generator
    ) -> dict[str, Any]:
        """
        Run the sampler on a log-likelihood (of points, one per row)
        over the priors of the problem; return its result.
        """
        import ultranest

        # UltraNest takes only finite values
        def finite(xs: np.ndarray) -> np.ndarray:
            values = log_likelihood(xs)
            return np.where(
                np.isfinite(values), values, LOWEST_LOG_LIKELIHOOD)

        sampler = ultranest.ReactiveNestedSampler(
            list(problem.names()), finite, problem.prior_transform,
            vectorized=True, log_dir=None)
        # UltraNest draws NumPy's global random numbers
        with (seeded_globals(library_seed(rng)),
              _log_level('ultranest', logging.INFO if self._verbose
                         else logging.WARNING)):
            return sampler.run(
                min_num_live_points=self._min_num_live_points,
                dlogz=self._dlogz, frac_remain=self._frac_remain,
                min_ess=self._min_ess, max_ncalls=self._max_ncalls,
                show_status=self._verbose, viz_callback=False)

    def _stopped(self, result: dict[str, Any]) -> bool:
        """Return whether a run was stopped by max_ncalls."""
        return (self._max_ncalls is not None
                and result['ncall'] >= self._max_ncalls)


def _evidence(result: dict[str, Any]) -> Evidence:
    """Return the evidence of the result of a run."""
    return Evidence(
        log_z=float(result['logz']), log_z_error=float(result['logzerr']))


@contextlib.contextmanager
def _log_level(name: str, level: int) -> Generator[None]:
    """Set the level of a logger, and restore it afterwards."""
    logger = logging.getLogger(name)
    previous = logger.level
    logger.setLevel(level)
    try:
        yield
    finally:
        logger.setLevel(previous)
