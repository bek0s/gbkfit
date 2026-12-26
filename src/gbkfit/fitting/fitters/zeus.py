"""
The zeus ensemble slice sampler.
"""

import typing
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Ge
from pydantic import PositiveInt

from gbkfit.config import (
    Choices, FinitePositive, Seed, check_options, config_path)
from gbkfit.control import Stopped
from gbkfit.fitting.base import FitRun
from gbkfit.fitting.fitparams import FitParam, FitParamWalkers
from gbkfit.fitting.fitters._detail import (
    FitterWalkers, library_seed, seeded_globals, start_walkers)
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.uncertainty import UncertaintyOptions


__all__ = [
    'FitParamZeus',
    'FitterZeus'
]


# The option of the moves of the walkers ('global' is a keyword)
_Moves: TypeAlias = Annotated[Literal['differential', 'global'], Choices({
    'differential': 'Differential', 'global': 'Global (several modes)'})]


class FitParamZeus(FitParamWalkers):
    """
    The options of a free element for zeus: its prior, and where the
    walkers start (see FitParamWalkers).
    """


class FitterZeus(FitterWalkers):
    """
    MCMC sampling with zeus (Karamanis & Beutler 2021; Karamanis,
    Beutler & Peacock 2021): an ensemble slice sampler. Each walker
    moves along a direction drawn from the other walkers, by slice
    sampling along it, whose scale zeus tunes as it runs: there is no
    step size to choose, and every step moves, at a few evaluations of
    each walker. It gives the posterior (the chain after the burn-in);
    its best solution is the point with the lowest chi-square it
    evaluated.

    The free elements take a prior, and optionally where the walkers
    start (see FitParamZeus). The walkers are evaluated in batches.

    Parameters
    ----------
    nwalkers : int, optional
        The number of walkers, even (by default, the larger of 32 and 4
        times the number of free elements; at least twice that number).
    nsteps : int, optional
        The number of steps of each walker.
    burnin : int, optional
        The steps discarded at the start (by default, half).
    thin : int, optional
        Keep every thin-th step of the chain.
    moves : {'differential', 'global'}, optional
        The directions of the walkers: 'differential' (the default), the
        differences of pairs of the other walkers; or 'global', for
        posteriors of several modes, the differences between the
        components of a Gaussian mixture of the other walkers, which
        jump between modes (after the burn-in, which takes
        'differential', as zeus advises).
    light_mode : bool, optional
        Do not widen the slices after zeus has tuned their scale: fewer
        evaluations, for posteriors that are nearly Gaussian.
    width : float, optional
        The width of the box of the starts of the walkers around the
        values of the free elements without their own
        (see FitParamWalkers).
    seed : int, optional
        The seed of the random numbers (zeus draws the global ones of
        NumPy and of the module random, which it seeds for the run, and
        restores after it).
    uncertainty : UncertaintyOptions, optional
        How to work out the uncertainty of the best solution (by
        default, none: the samples give it).

    Raises
    ------
    ValueError
        If nwalkers is not even and positive, nsteps or thin is not
        positive, burnin is not in [0, nsteps), thin keeps no step after
        the burn-in, the moves are 'global' without a burn-in, width is
        not finite and positive, or (when it runs) the walkers are fewer
        than twice the free elements, or cannot start where the
        posterior density is positive.

    References
    ----------
    Karamanis, M., & Beutler, F. 2021, Stat. Comput., 31, 61 (ensemble
        slice sampling)
    Karamanis, M., Beutler, F., & Peacock, J. A. 2021, MNRAS, 508, 3589
        (zeus)
    """

    config_titles = dict(light_mode='Light mode')

    info = FitterWalkers.info._replace(fit_param_class=FitParamZeus)

    requires = {'zeus': "pip install 'gbkfit[zeus]'"}

    @staticmethod
    def type() -> str:
        return 'zeus'

    @staticmethod
    def type_title() -> str:
        return 'Zeus'

    def libraries(self) -> tuple[str, ...]:
        return ('zeus',)

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), nwalkers=self._nwalkers, nsteps=self._nsteps,
            burnin=self._burnin, thin=self._thin, moves=self._moves,
            light_mode=self._light_mode, width=self._width
        ) | self.dump_common()

    def __init__(
            self,
            nwalkers: PositiveInt | None = None,
            nsteps: PositiveInt = 2000,
            burnin: Annotated[int, Ge(0)] | None = None,
            thin: PositiveInt = 1,
            moves: _Moves = 'differential',
            light_mode: bool = False,
            width: FinitePositive | None = None,
            seed: Seed = 0,
            uncertainty: UncertaintyOptions | None = None
    ):
        check_options(FitterZeus.__init__, locals())
        if nwalkers is not None and nwalkers % 2:
            with config_path('nwalkers'):
                raise ValueError(
                    f"must be even (zeus moves two halves of the walkers in "
                    f"turn); it is {nwalkers}")
        super().__init__(
            nwalkers, nsteps, burnin, thin, moves, width, seed, uncertainty)
        if moves == 'global' and self._burnin_steps() == 0:
            with config_path('moves'):
                raise ValueError(
                    "'global' moves start after a burn-in: give a positive "
                    "burnin")
        self._light_mode = light_mode

    def _stages(self) -> list[tuple[Any, int]]:
        """
        Return the moves of the run and their steps: the differential
        move for all of them, or for the burn-in and then the global
        move.
        """
        import zeus
        if self._moves == 'differential':
            return [(zeus.moves.DifferentialMove(), self._nsteps)]
        burnin = self._burnin_steps()
        return [(zeus.moves.DifferentialMove(), burnin),
                (zeus.moves.GlobalMove(), self._nsteps - burnin)]

    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        import zeus
        params = typing.cast(list[FitParamZeus], fit_params)
        ndim = problem.ndim()
        nwalkers = self._walkers(ndim)
        coords, log_prob = start_walkers(problem, params, nwalkers, rng)
        # Each step of the chain goes to the log of the fit as it runs,
        # and counts in its progress (the steps of every stage); a fit
        # asked to stop keeps the chain so far (half of it burn-in, if
        # shorter than the burn-in)
        stopped = False
        nsteps = ncall = 0
        samplers = []
        problem.set_done(0, self._nsteps, 'steps')
        with seeded_globals(library_seed(rng)):
            for move, steps in self._stages():
                sampler = zeus.EnsembleSampler(
                    nwalkers, ndim, problem.log_posterior_batch, moves=move,
                    vectorize=True, light_mode=self._light_mode,
                    verbose=False)
                samplers.append(sampler)
                try:
                    for x, z, _ in sampler.sample(
                            coords, log_prob0=log_prob, iterations=steps,
                            progress=False):
                        problem.record_chain(x, z)
                        problem.set_done(
                            nsteps + sampler.iteration, self._nsteps, 'steps')
                except Stopped:
                    stopped = True
                nsteps += sampler.iteration
                ncall += int(sampler.ncall)
                if stopped:
                    break
                coords = sampler.get_last_sample()
                log_prob = sampler.get_last_log_prob()
        # The chain is that of the last stage with steps (that of the
        # burn-in, if stopped before the first step of the global move)
        sampler = next((s for s in reversed(samplers) if s.iteration), None)
        if sampler is None:
            raise Stopped("zeus was stopped before its first steps")
        # A fit stopped within the burn-in keeps half of its chain
        burnin = self._burnin_steps()
        burnin = burnin if burnin < nsteps else nsteps // 2
        # The steps of the burn-in in the chain of that stage
        discard = max(0, burnin - (nsteps - sampler.iteration))
        samples = sampler.get_chain(
            flat=True, discard=discard, thin=self._thin)
        tau = zeus.AutoCorrTime(sampler.get_chain(discard=discard))
        kept = sampler.iteration - discard
        return self._result(
            problem, samples, tau, kept, nwalkers, nsteps, stopped,
            dict(ncall=ncall), sampler)
