"""
The dynesty nested samplers: static and dynamic.
"""

import abc
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Gt
from pydantic import PositiveInt

from gbkfit.config import Choices, Seed, check_options
from gbkfit.fitting.base import FitRun, Fitter, FitterInfo
from gbkfit.fitting.fitters._detail import corrected_evidence, library_seed
from gbkfit.fitting.fitparams import FitParam, FitParamPrior
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.result import Evidence
from gbkfit.fitting.uncertainty import UncertaintyOptions

if TYPE_CHECKING:
    import dynesty


__all__ = [
    'FitterDynestyDynamic',
    'FitterDynestyStatic'
]


_Sampler: TypeAlias = 'dynesty.NestedSampler | dynesty.DynamicNestedSampler'

# The options of the samplers: the bounds of the live points, and how
# new points are drawn in them
_Bound: TypeAlias = Annotated[
    Literal['multi', 'single', 'balls', 'cubes', 'none'], Choices(
        multi='Multiple ellipsoids', single='Single ellipsoid',
        balls='Balls around live points', cubes='Cubes around live points',
        none='None (unit cube)')]
_Sample: TypeAlias = Annotated[
    Literal['auto', 'unif', 'rwalk', 'slice', 'rslice'], Choices(
        auto='Automatic (by dimension)', unif='Uniform', rwalk='Random walk',
        slice='Slice', rslice='Random slice')]


class _FitterDynesty(Fitter, abc.ABC):
    """
    The base of the nested samplers of dynesty (static or dynamic, see
    _run_sampler): their common options, and their run on the
    likelihood over the priors and, of a problem with joint priors, on
    their density alone, for their normalisation.
    """

    info = FitterInfo(
        'nested', ('posterior', 'evidence'), batches=False,
        fit_param_class=FitParamPrior)

    config_titles = dict(
        nlive='Live points',
        bound='Bounds',
        sample='Sampling',
        maxcall='Maximum evaluations',
        verbose='Print the progress')

    requires = {'dynesty': "pip install 'gbkfit[dynesty]'"}

    def libraries(self) -> tuple[str, ...]:
        return ('dynesty',)

    def __init__(
            self,
            nlive: int,
            bound: str,
            sample: str,
            maxcall: int | None,
            verbose: bool,
            seed: int,
            uncertainty: UncertaintyOptions | None
    ):
        super().__init__(seed, uncertainty)
        self._nlive = nlive
        self._bound = bound
        self._sample = sample
        self._maxcall = maxcall
        self._verbose = verbose

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        results = self._run_sampler(
            problem, problem.nested_log_likelihood, rng).results
        evidence = _evidence(results)
        stopped = self._stopped(results)
        message = 'stopped by maxcall' if stopped else 'converged'
        if problem.has_joint_priors():
            normalisation = self._run_sampler(
                problem, problem.joint_prior_log_density, rng).results
            evidence = corrected_evidence(evidence, _evidence(normalisation))
            if not stopped and self._stopped(normalisation):
                stopped = True
                message = 'the run on the joint priors stopped by maxcall'
        return FitRun(
            solutions=[results.samples[np.argmax(results.logl)]],
            success=not stopped,
            message=message,
            samples=results.samples,
            weights=results.importance_weights(),
            evidence=evidence,
            diagnostics=dict(
                ncall=_ncall(results), niter=int(results.niter),
                efficiency=float(results.eff)),
            raw=results)

    @abc.abstractmethod
    def _run_sampler(
            self,
            problem: FitProblem,
            log_likelihood: Callable[[np.ndarray], float],
            rng: np.random.Generator
    ) -> _Sampler:
        """
        Run the sampler on a log-likelihood over the priors of the
        problem.
        """

    def _stopped(self, results: dynesty.results.Results) -> bool:
        """Return whether a run was stopped by maxcall."""
        return self._maxcall is not None and _ncall(results) >= self._maxcall


class FitterDynestyStatic(_FitterDynesty):
    """
    Static nested sampling with dynesty (Speagle 2020): a fixed number
    of live points. It gives the posterior (weighted samples) and the
    evidence with its error; its best solution is the sample with the
    highest likelihood.

    The free elements take a prior (or min and max for a uniform prior;
    see FitParamPrior). The likelihood is evaluated one point at a time
    (dynesty batches only through a pool). Priors on several parameters
    go into the likelihood (a nested sampler draws each element alone),
    and a second run, on them alone, normalises the evidence.

    Parameters
    ----------
    nlive : int, optional
        The number of live points.
    bound : {'multi', 'single', 'balls', 'cubes', 'none'}, optional
        The bounds of the live points.
    sample : {'auto', 'unif', 'rwalk', 'slice', 'rslice'}, optional
        How new points are drawn in the bounds ('auto' chooses by the
        number of free elements).
    dlogz : float, optional
        The run stops when the evidence left in the live points would
        raise log Z by less than this (by default, dynesty's).
    maxcall : int, optional
        The most likelihood evaluations of each run (by default, no
        limit).
    verbose : bool, optional
        Whether dynesty reports its progress.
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
    Skilling, J. 2006, Bayesian Anal., 1, 833 (nested sampling)
    Speagle, J. S. 2020, MNRAS, 493, 3132 (dynesty)
    """

    config_titles = dict(dlogz='Evidence left to stop at')

    config_unset = dict(dlogz='0.01 + 0.001 (live points - 1)')

    @staticmethod
    def type() -> str:
        return 'dynesty.static'

    @staticmethod
    def type_title() -> str:
        return 'Dynesty (static)'

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), nlive=self._nlive, bound=self._bound,
            sample=self._sample, dlogz=self._dlogz, maxcall=self._maxcall,
            verbose=self._verbose) | self.dump_common()

    def __init__(
            self,
            nlive: PositiveInt = 500,
            bound: _Bound = 'multi',
            sample: _Sample = 'auto',
            dlogz: Annotated[float, Gt(0)] | None = None,
            maxcall: PositiveInt | None = None,
            verbose: bool = False,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterDynestyStatic.__init__, locals())
        super().__init__(
            nlive, bound, sample, maxcall, verbose, seed, uncertainty)
        self._dlogz = dlogz

    def _run_sampler(
            self,
            problem: FitProblem,
            log_likelihood: Callable[[np.ndarray], float],
            rng: np.random.Generator
    ) -> dynesty.NestedSampler:
        import dynesty
        sampler = dynesty.NestedSampler(
            log_likelihood, problem.prior_transform, problem.ndim(),
            nlive=self._nlive, bound=self._bound, sample=self._sample,
            rstate=np.random.default_rng(library_seed(rng)))
        options = {} if self._dlogz is None else dict(dlogz=self._dlogz)
        sampler.run_nested(
            maxcall=self._maxcall, print_progress=self._verbose, **options)
        return sampler


class FitterDynestyDynamic(_FitterDynesty):
    """
    Dynamic nested sampling with dynesty (Speagle 2020; Higson et al.
    2019): live points are added where the posterior is. After a first
    run, batches of live points are added there, until the effective
    sample size of the posterior is reached. It gives the posterior
    (weighted samples) and the evidence with its error; its best
    solution is the sample with the highest likelihood.

    The free elements take a prior (or min and max for a uniform prior;
    see FitParamPrior). The likelihood is evaluated one point at a time
    (dynesty batches only through a pool). Priors on several parameters
    go into the likelihood (a nested sampler draws each element alone),
    and a second run, on them alone, normalises the evidence.

    Parameters
    ----------
    nlive : int, optional
        The number of live points of the first run and of each batch.
    bound : {'multi', 'single', 'balls', 'cubes', 'none'}, optional
        The bounds of the live points.
    sample : {'auto', 'unif', 'rwalk', 'slice', 'rslice'}, optional
        How new points are drawn in the bounds ('auto' chooses by the
        number of free elements).
    dlogz_init : float, optional
        The first run stops when the evidence left in the live points
        would raise log Z by less than this (by default, dynesty's).
    n_effective : int, optional
        The effective sample size of the posterior at which sampling
        stops (by default, dynesty's).
    maxcall : int, optional
        The most likelihood evaluations of each run (by default, no
        limit).
    verbose : bool, optional
        Whether dynesty reports its progress.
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
    Higson, E., Handley, W., Hobson, M., & Lasenby, A. 2019, Stat.
        Comput., 29, 891 (dynamic nested sampling)
    Skilling, J. 2006, Bayesian Anal., 1, 833 (nested sampling)
    Speagle, J. S. 2020, MNRAS, 493, 3132 (dynesty)
    """

    config_titles = dict(
        dlogz_init='Evidence left to end the first run',
        n_effective='Effective sample size')

    config_unset = dict(
        dlogz_init='0.01',
        n_effective='(free values)^2, at least 10000')

    @staticmethod
    def type() -> str:
        return 'dynesty.dynamic'

    @staticmethod
    def type_title() -> str:
        return 'Dynesty (dynamic)'

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), nlive=self._nlive, bound=self._bound,
            sample=self._sample, dlogz_init=self._dlogz_init,
            n_effective=self._n_effective, maxcall=self._maxcall,
            verbose=self._verbose) | self.dump_common()

    def __init__(
            self,
            nlive: PositiveInt = 500,
            bound: _Bound = 'multi',
            sample: _Sample = 'auto',
            dlogz_init: Annotated[float, Gt(0)] | None = None,
            n_effective: PositiveInt | None = None,
            maxcall: PositiveInt | None = None,
            verbose: bool = False,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterDynestyDynamic.__init__, locals())
        super().__init__(
            nlive, bound, sample, maxcall, verbose, seed, uncertainty)
        self._dlogz_init = dlogz_init
        self._n_effective = n_effective

    def _run_sampler(
            self,
            problem: FitProblem,
            log_likelihood: Callable[[np.ndarray], float],
            rng: np.random.Generator
    ) -> dynesty.DynamicNestedSampler:
        import dynesty
        sampler = dynesty.DynamicNestedSampler(
            log_likelihood, problem.prior_transform, problem.ndim(),
            nlive=self._nlive, bound=self._bound, sample=self._sample,
            rstate=np.random.default_rng(library_seed(rng)))
        options = dict(
            dlogz_init=self._dlogz_init, n_effective=self._n_effective)
        sampler.run_nested(
            maxcall=self._maxcall, print_progress=self._verbose,
            **{k: v for k, v in options.items() if v is not None})
        return sampler


def _evidence(results: dynesty.results.Results) -> Evidence:
    """Return the evidence of the results of a run."""
    return Evidence(
        log_z=float(results.logz[-1]),
        log_z_error=float(results.logzerr[-1]))


def _ncall(results: dynesty.results.Results) -> int:
    """Return the likelihood evaluations of a run."""
    return int(np.sum(results.ncall))
