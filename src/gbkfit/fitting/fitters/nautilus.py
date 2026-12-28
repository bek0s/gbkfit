"""
The nautilus nested sampler.
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from annotated_types import Gt
from pydantic import PositiveInt

from gbkfit.config import Seed, check_options
from gbkfit.fitting.base import FitRun, Fitter, FitterInfo
from gbkfit.fitting.fitters._detail import corrected_evidence, library_seed
from gbkfit.fitting.fitparams import FitParam, FitParamPrior
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.result import Evidence
from gbkfit.fitting.uncertainty import UncertaintyOptions

if TYPE_CHECKING:
    import nautilus


__all__ = [
    'FitterNautilus'
]


class FitterNautilus(Fitter):
    """
    Nested sampling with nautilus (Lange 2023): importance nested
    sampling with neural-network bounds. It gives the posterior
    (weighted samples) and the evidence; its best solution is the sample
    with the highest likelihood.

    The free elements take a prior (or min and max for a uniform prior;
    see FitParamPrior). The likelihood is evaluated in batches. Priors
    on several parameters go into the likelihood (a nested sampler
    draws each element alone), and a second run, on them alone,
    normalises the evidence.

    Parameters
    ----------
    n_live : int, optional
        The number of live points.
    n_networks : int, optional
        The number of neural networks of each bound.
    n_batch : int, optional
        The number of likelihood evaluations per batch (by default,
        nautilus': 100).
    f_live : float, optional
        The largest fraction of the evidence left in the live set when
        the exploration ends.
    n_eff : int, optional
        The effective sample size at which sampling stops.
    n_like_max : int, optional
        The most likelihood evaluations of each run (by default, no
        limit).
    discard_exploration : bool, optional
        Whether to discard the points of the exploration phase (for an
        unbiased posterior and evidence, at extra cost).
    timeout : float, optional
        The longest time of each run, in seconds (by default, no
        limit).
    verbose : bool, optional
        Whether nautilus reports its progress.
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
    Lange, J. U. 2023, MNRAS, 525, 3181
    """

    info = FitterInfo(
        'nested', ('posterior', 'evidence'), min_free=2,
        fit_param_class=FitParamPrior)

    config_titles = dict(
        n_live='Live points',
        n_networks='Neural networks',
        n_batch='Evaluations per batch',
        f_live='Fraction of the evidence left',
        n_eff='Effective sample size',
        n_like_max='Maximum evaluations',
        discard_exploration='Discard the exploration',
        timeout='Time limit',
        verbose='Print the progress')

    config_unset = dict(n_batch='100')

    requires = {'nautilus': "pip install 'gbkfit[nautilus]'"}

    @staticmethod
    def type() -> str:
        return 'nautilus'

    @staticmethod
    def type_title() -> str:
        return 'Nautilus'

    def libraries(self) -> tuple[str, ...]:
        return ('nautilus-sampler',)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), n_live=self._n_live,
            n_networks=self._n_networks, n_batch=self._n_batch,
            f_live=self._f_live, n_eff=self._n_eff,
            n_like_max=self._n_like_max,
            discard_exploration=self._discard_exploration,
            timeout=self._timeout, verbose=self._verbose
        ) | self.dump_common()

    def __init__(
            self,
            n_live: PositiveInt = 2000,
            n_networks: PositiveInt = 4,
            n_batch: PositiveInt | None = None,
            f_live: Annotated[float, Gt(0)] = 0.01,
            n_eff: PositiveInt = 10000,
            n_like_max: PositiveInt | None = None,
            discard_exploration: bool = False,
            timeout: Annotated[float, Gt(0)] | None = None,
            verbose: bool = False,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterNautilus.__init__, locals())
        super().__init__(seed, uncertainty)
        self._n_live = n_live
        self._n_networks = n_networks
        self._n_batch = n_batch
        self._f_live = f_live
        self._n_eff = n_eff
        self._n_like_max = n_like_max
        self._discard_exploration = discard_exploration
        self._timeout = timeout
        self._verbose = verbose

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        sampler, success = self._sample(
            problem, problem.nested_log_likelihood_batch, rng)
        points, log_w, log_l = sampler.posterior()
        evidence = Evidence(log_z=float(sampler.log_z), log_z_error=None)
        message = (
            'converged' if success else 'stopped by n_like_max or timeout')
        if problem.has_joint_priors():
            normalisation, converged = self._sample(
                problem, problem.joint_prior_log_density_batch, rng)
            evidence = corrected_evidence(evidence, Evidence(
                log_z=float(normalisation.log_z), log_z_error=None))
            if success and not converged:
                success = False
                message = (
                    'the run on the joint priors stopped by n_like_max or '
                    'timeout')
        return FitRun(
            solutions=[points[np.argmax(log_l)]],
            success=success,
            message=message,
            samples=points,
            weights=np.exp(log_w),
            evidence=evidence,
            diagnostics=dict(
                n_like=int(sampler.n_like), n_eff=float(sampler.n_eff),
                eta=float(sampler.eta)),
            raw=sampler)

    def _sample(
            self,
            problem: FitProblem,
            log_likelihood: Callable[[np.ndarray], np.ndarray],
            rng: np.random.Generator
    ) -> tuple[nautilus.Sampler, bool]:
        """
        Run the sampler on a log-likelihood (of points, one per row)
        over the priors of the problem; return it, and whether it
        converged.
        """
        import nautilus
        sampler = nautilus.Sampler(
            problem.prior_transform, log_likelihood,
            n_dim=problem.ndim(), n_live=self._n_live,
            n_networks=self._n_networks, n_batch=self._n_batch,
            vectorized=True, pass_dict=False,
            seed=library_seed(rng))
        success = sampler.run(
            f_live=self._f_live, n_eff=self._n_eff,
            n_like_max=self._n_like_max or math.inf,
            discard_exploration=self._discard_exploration,
            timeout=self._timeout or math.inf, verbose=self._verbose)
        return sampler, bool(success)
