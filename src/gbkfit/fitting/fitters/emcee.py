"""
The emcee MCMC sampler.
"""

import typing
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Ge
from pydantic import PositiveInt

from gbkfit.config import Choices, FinitePositive, Seed, check_options
from gbkfit.control import Stopped
from gbkfit.fitting.base import FitRun
from gbkfit.fitting.fitparams import FitParam, FitParamWalkers
from gbkfit.fitting.fitters._detail import (
    FitterWalkers, library_seed, start_walkers)
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.progress import FitWork
from gbkfit.fitting.uncertainty import UncertaintyOptions

if TYPE_CHECKING:
    import emcee


__all__ = [
    'FitParamEmcee',
    'FitterEmcee'
]


# The option of the moves of the walkers
_Moves: TypeAlias = Annotated[Literal['de', 'stretch'], Choices(
    de='Differential evolution', stretch='Stretch')]


class FitParamEmcee(FitParamWalkers):
    """
    The options of a free element for emcee: its prior, and where the
    walkers start (see FitParamWalkers).
    """


class FitterEmcee(FitterWalkers):
    """
    MCMC sampling with emcee (Foreman-Mackey et al. 2013): an ensemble
    of walkers, moved by differential evolution (default) or by
    stretches. It gives the posterior (the chain after the burn-in); its
    best solution is the point with the lowest chi-square it evaluated.

    The free elements take a prior, and optionally where the walkers
    start (see FitParamEmcee). The walkers are evaluated in batches.

    Parameters
    ----------
    nwalkers : int, optional
        The number of walkers (by default, the larger of 32 and 4 times
        the number of free elements; at least twice that number).
    nsteps : int, optional
        The number of steps of each walker.
    burnin : int, optional
        The steps discarded at the start (by default, half).
    thin : int, optional
        Keep every thin-th step of the chain.
    moves : {'de', 'stretch'}, optional
        The moves: 'de' is differential evolution (ter Braak 2006), and
        'stretch' the affine-invariant stretch move (slower to mix).
        (Not emcee's DESnookerMove: in emcee 3.1.6 its step is not along
        a unit vector, and it samples correlated posteriors too
        narrowly.)
    width : float, optional
        The width of the box of the starts of the walkers around the
        values of the free elements without their own
        (see FitParamWalkers).
    seed : int, optional
        The seed of the random numbers.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution (by
        default, none: the samples give it).

    Raises
    ------
    ValueError
        If nwalkers, nsteps or thin is not positive, burnin is not in
        [0, nsteps), thin keeps no step after the burn-in, width is not
        finite and positive, or (when it runs) the walkers are fewer
        than twice the free elements, or cannot start where the
        posterior density is positive.

    References
    ----------
    Foreman-Mackey, D., Hogg, D. W., Lang, D., & Goodman, J. 2013, PASP,
        125, 306 (emcee)
    Goodman, J., & Weare, J. 2010, CAMCoS, 5, 65 (stretch move)
    ter Braak, C. J. F. 2006, Stat. Comput., 16, 239 (differential
        evolution)
    """

    info = FitterWalkers.info._replace(fit_param_class=FitParamEmcee)

    requires = {'emcee': "pip install 'gbkfit[emcee]'"}

    @staticmethod
    def type() -> str:
        return 'emcee'

    @staticmethod
    def type_title() -> str:
        return 'Emcee'

    def libraries(self) -> tuple[str, ...]:
        return ('emcee',)

    def work(self, fit_params: Mapping[str, FitParam]) -> FitWork:
        return FitWork(self._walkers(len(fit_params)), 'step', self._nsteps)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), nwalkers=self._nwalkers, nsteps=self._nsteps,
            burnin=self._burnin, thin=self._thin, moves=self._moves,
            width=self._width) | self.dump_common()

    def __init__(
            self,
            nwalkers: PositiveInt | None = None,
            nsteps: PositiveInt = 5000,
            burnin: Annotated[int, Ge(0)] | None = None,
            thin: PositiveInt = 1,
            moves: _Moves = 'de',
            width: FinitePositive | None = None,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterEmcee.__init__, locals())
        super().__init__(
            nwalkers, nsteps, burnin, thin, moves, width, seed, uncertainty)

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        import emcee
        params = typing.cast(list[FitParamEmcee], fit_params)
        ndim = problem.ndim()
        nwalkers = self._walkers(ndim)
        burnin = self._burnin_steps()
        moves = (emcee.moves.DEMove() if self._moves == 'de'
                 else emcee.moves.StretchMove())
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, problem.log_posterior_batch, moves=moves,
            vectorize=True)
        sampler.random_state = np.random.RandomState(
            library_seed(rng)).get_state()
        # Each step of the chain goes to the log of the fit as it runs,
        # and counts in its progress; a fit asked to stop keeps the
        # chain so far (half of it burn-in, if shorter than the burn-in)
        stopped = False
        problem.set_done(0, self._nsteps, 'steps')
        try:
            for state in sampler.sample(
                    self._start(problem, params, nwalkers, rng),
                    iterations=self._nsteps):
                problem.record_chain(state.coords, state.log_prob)
                problem.set_done(sampler.iteration, self._nsteps, 'steps')
        except Stopped:
            stopped = True
        nsteps = sampler.iteration
        if burnin >= nsteps:
            burnin = nsteps // 2
        kept = nsteps - burnin
        if kept < 1:
            raise Stopped("emcee was stopped before its first steps")
        # emcee keeps steps thin - 1, 2 thin - 1, ... after the burn-in:
        # none of a stopped chain shorter than thin
        thin = min(self._thin, kept)
        samples = sampler.get_chain(discard=burnin, thin=thin, flat=True)
        tau = sampler.get_autocorr_time(discard=burnin, quiet=True)
        return self._result(
            problem, samples, tau, kept, nwalkers, nsteps, stopped,
            dict(acceptance_fraction=float(np.mean(
                sampler.acceptance_fraction))), sampler)

    @staticmethod
    def _start(
            problem: FitProblem,
            params: list[FitParamEmcee],
            nwalkers: int,
            rng: np.random.Generator
    ) -> emcee.State:
        """
        Return the starting points of the walkers and their posterior
        densities, all finite (see start_walkers).
        """
        import emcee
        coords, log_prob = start_walkers(problem, params, nwalkers, rng)
        return emcee.State(coords, log_prob=log_prob)
