"""
The emcee MCMC sampler.
"""

import typing
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Ge, Gt
from pydantic import FiniteFloat

from gbkfit.config import Choices, Seed, check_options, config_path
from gbkfit.fitting.base import FitRun, Fitter, FitterInfo
from gbkfit.control import Stopped
from gbkfit.fitting.fitparams import FitParam, FitParamClass, FitParamWalkers
from gbkfit.fitting.fitters._detail import start_walkers
from gbkfit.fitting.problem import FitProblem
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


class FitterEmcee(Fitter):
    """
    MCMC sampling with emcee (Foreman-Mackey et al. 2013): an ensemble
    of walkers, moved by differential evolution (default) or by
    stretches. It gives the posterior (the chain after the burn-in); its
    best solution is the point with the highest likelihood it evaluated.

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
        narrowly, by 12% on a 10-parameter fit.)
    width : float, optional
        The width of the box of the starts of the walkers around the
        values of the free elements without their own
        (see FitParamWalkers).
    seed : int, optional
        The seed of the random numbers.
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution.

    Raises
    ------
    ValueError
        If nwalkers, nsteps or thin is not positive, burnin is not in
        [0, nsteps), thin keeps no step after the burn-in, or width is
        not finite and positive.
    """

    info = FitterInfo('mcmc', ('posterior',))

    config_titles = dict(
        nwalkers='Walkers',
        nsteps='Steps',
        burnin='Burn-in',
        thin='Thinning',
        moves='Moves',
        width='Width of the starts')

    requires = {'emcee': "pip install 'gbkfit[emcee]'"}

    @staticmethod
    def type() -> str:
        return 'emcee'

    @staticmethod
    def type_title() -> str:
        return 'Emcee'

    @staticmethod
    def fit_param_class() -> FitParamClass:
        return FitParamEmcee

    def libraries(self) -> tuple[str, ...]:
        return ('emcee',)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), nwalkers=self._nwalkers, nsteps=self._nsteps,
            burnin=self._burnin, thin=self._thin, moves=self._moves,
            width=self._width) | self.dump_common()

    def __init__(
            self,
            nwalkers: Annotated[int, Gt(0)] | None = None,
            nsteps: Annotated[int, Gt(0)] = 5000,
            burnin: Annotated[int, Ge(0)] | None = None,
            thin: Annotated[int, Gt(0)] = 1,
            moves: _Moves = 'de',
            width: Annotated[FiniteFloat, Gt(0)] | None = None,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterEmcee.__init__, locals())
        super().__init__(seed, uncertainty)
        if burnin is not None and burnin >= nsteps:
            with config_path('burnin'):
                raise ValueError(
                    f"must be below nsteps ({nsteps}); it is {burnin}")
        kept = nsteps - (nsteps // 2 if burnin is None else burnin)
        if thin > kept:
            with config_path('thin'):
                raise ValueError(
                    f"{thin} keeps no step of the {kept} after the burn-in")
        self._nwalkers = nwalkers
        self._nsteps = nsteps
        self._burnin = burnin
        self._thin = thin
        self._moves = moves
        self._width = width

    def _tuning(self) -> dict[str, Any]:
        return {} if self._width is None else dict(width=self._width)

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        import emcee
        params = typing.cast(list[FitParamEmcee], fit_params)
        ndim = problem.ndim()
        nwalkers = self._nwalkers or max(32, 4 * ndim)
        if nwalkers < 2 * ndim:
            raise ValueError(
                f"emcee needs at least {2 * ndim} walkers (twice the free "
                f"elements); nwalkers is {nwalkers}")
        burnin = self._nsteps // 2 if self._burnin is None else self._burnin
        moves = emcee.moves.DEMove() if self._moves == 'de' \
            else emcee.moves.StretchMove()
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, problem.log_posterior_batch, moves=moves,
            vectorize=True)
        sampler.random_state = np.random.RandomState(
            int(rng.integers(2 ** 31))).get_state()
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
        if nsteps - burnin < 1:
            raise Stopped("emcee was stopped before its first steps")
        samples = sampler.get_chain(discard=burnin, thin=self._thin, flat=True)
        tau = sampler.get_autocorr_time(discard=burnin, quiet=True)
        converged = not stopped and (nsteps - burnin) > 50 * np.max(tau)
        best = problem.best()
        if best is None:
            raise RuntimeError("emcee found no point with a finite chi2")
        if stopped:
            message = f'stopped after {nsteps} of {self._nsteps} steps'
        elif converged:
            message = 'the chain after the burn-in is longer than 50 ' \
                'autocorrelation times'
        else:
            message = 'the chain after the burn-in is shorter than 50 ' \
                'autocorrelation times: run longer'
        return FitRun(
            solutions=[best[0]],
            success=bool(converged),
            message=message,
            samples=samples,
            diagnostics=dict(
                acceptance_fraction=float(np.mean(
                    sampler.acceptance_fraction)),
                autocorr_time=dict(zip(problem.names(), tau.tolist())),
                n_eff=float((nsteps - burnin) * nwalkers / np.max(tau)),
                nsteps=nsteps),
            raw=sampler)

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
