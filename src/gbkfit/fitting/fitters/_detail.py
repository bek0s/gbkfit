"""
Helpers shared by the fitters.
"""

import contextlib
import logging
import math
import random
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from gbkfit.config import config_path
from gbkfit.fitting.base import FitRun, Fitter, FitterInfo, NoSolutionError
from gbkfit.fitting.fitparams import FitParamLeastSquares, FitParamWalkers
from gbkfit.fitting.result import Evidence
from gbkfit.fitting.uncertainty import (
    UncertaintyOptions, finite_difference_steps, jacobian)
from gbkfit.params import ModelEvaluationError
from gbkfit.utils import threadutils

if TYPE_CHECKING:
    from gbkfit.fitting.problem import FitProblem


_log = logging.getLogger(__name__)

# The log-likelihood that samplers which take only finite values
# (UltraNest, DNest4) get where the parameters cannot be evaluated: so
# low that its posterior weight underflows to 0 (UltraNest's
# documentation suggests a very low value)
LOWEST_LOG_LIKELIHOOD = -1e300


class FitterWalkers(Fitter):
    """
    The base of the fitters of an ensemble of walkers (e.g. emcee and
    zeus): their options of the chain and of the starts of the walkers,
    the checks of them, and their result.

    Parameters
    ----------
    nwalkers : int or None
        The number of walkers (by default, the larger of 32 and 4 times
        the number of free elements).
    nsteps : int
        The number of steps.
    burnin : int or None
        The steps of the burn-in (by default, half of them).
    thin : int
        Keep every thin-th step of the chain after the burn-in.
    moves : str
        The moves of the walkers.
    width : float or None
        The width of the starts of the walkers (see FitParamWalkers).
    seed, uncertainty
        See Fitter.

    Raises
    ------
    ValueError
        If burnin is not below nsteps, or thin keeps no step after the
        burn-in.
    """

    info = FitterInfo('mcmc', ('posterior',))

    config_titles = dict(
        nwalkers='Walkers',
        nsteps='Steps',
        burnin='Burn-in',
        thin='Thinning',
        moves='Moves',
        width='Width of the starts')

    def __init__(
            self,
            nwalkers: int | None,
            nsteps: int,
            burnin: int | None,
            thin: int,
            moves: str,
            width: float | None,
            seed: int,
            uncertainty: UncertaintyOptions | None
    ):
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

    def _burnin_steps(self) -> int:
        """Return the steps of the burn-in: given, or half of them."""
        return self._nsteps // 2 if self._burnin is None else self._burnin

    def _tuning(self) -> dict[str, Any]:
        return {} if self._width is None else dict(width=self._width)

    def _walkers(self, ndim: int) -> int:
        """
        Return the number of walkers of a fit of ndim free elements.

        Raises
        ------
        ValueError
            If they are fewer than twice the free elements.
        """
        nwalkers = self._nwalkers or max(32, 4 * ndim)
        if nwalkers < 2 * ndim:
            raise ValueError(
                f"{self.type()} needs at least {2 * ndim} walkers (twice "
                f"the free elements); nwalkers is {nwalkers}")
        return nwalkers

    def _result(
            self,
            problem: FitProblem,
            samples: np.ndarray,
            tau: np.ndarray,
            kept: int,
            nwalkers: int,
            nsteps: int,
            stopped: bool,
            diagnostics: dict[str, Any],
            raw: Any
    ) -> FitRun:
        """
        Return the result of a run: its best point, and the chain after
        the burn-in (kept steps of nwalkers), converged if it is longer
        than 50 autocorrelation times (tau) and the run was not stopped.
        """
        converged = not stopped and kept > 50 * np.max(tau)
        # The walkers started at finite posteriors (see start_walkers),
        # so at finite chi-squares
        best = problem.best()
        assert best is not None
        if stopped:
            message = f'stopped after {nsteps} of {self._nsteps} steps'
        elif converged:
            message = (
                'the chain after the burn-in is longer than 50 '
                'autocorrelation times')
        else:
            message = (
                'the chain after the burn-in is shorter than 50 '
                'autocorrelation times: run longer')
        return FitRun(
            solutions=[best[0]],
            success=bool(converged),
            message=message,
            samples=samples,
            diagnostics=diagnostics | dict(
                autocorr_time=dict(zip(problem.names(), tau.tolist())),
                n_eff=float(kept * nwalkers / np.max(tau)),
                nsteps=nsteps),
            raw=raw)


def start_walkers(
        problem: FitProblem,
        params: Sequence[FitParamWalkers],
        nwalkers: int,
        rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the starting points of an ensemble of walkers and their
    posterior densities, all finite: in the support of the prior, and
    where the parameters can be evaluated (redrawn up to 100 times).

    Raises
    ------
    ValueError
        If no finite posterior density was drawn for some walker.
    """
    coords = np.stack(
        [p.sample_start(rng, nwalkers) for p in params], axis=1)
    log_prob = problem.log_posterior_batch(coords)
    for _ in range(100):
        bad = np.flatnonzero(~np.isfinite(log_prob))
        if not len(bad):
            return coords, log_prob
        coords[bad] = np.stack(
            [p.sample_start(rng, len(bad)) for p in params], axis=1)
        log_prob[bad] = problem.log_posterior_batch(coords[bad])
    raise ValueError(
        "could not start the walkers where the posterior density is "
        "positive")


def library_seed(rng: np.random.Generator) -> int:
    """
    Return a seed drawn from rng for a library that takes an integer
    seed (below 2**31, which every one takes).
    """
    return int(rng.integers(2 ** 31))


@contextlib.contextmanager
def seeded_globals(seed: int) -> Generator[None]:
    """
    Seed the global random numbers of NumPy and of the module random,
    which some libraries draw (zeus, UltraNest) or seed (pycma), and
    restore their states afterwards: a fit leaves them as it found
    them.
    """
    numpy_state, random_state = np.random.get_state(), random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(random_state)


def relative_step(
        precision: float,
        scheme: Literal['forward', 'central']
) -> float:
    """
    Return the best relative step of finite differences for models of a
    precision (see FitProblem.precision): its square root for forward
    differences, and its cube root for central ones.
    """
    return precision ** (1 / 3 if scheme == 'central' else 1 / 2)


def relative_steps(
        params: Sequence[FitParamLeastSquares],
        precision: float,
        scheme: Literal['forward', 'central']
) -> np.ndarray:
    """
    Return the relative step of the finite differences of each free
    element: its own (or that of the fitter: see FitParamLeastSquares),
    or else the best for models of a precision (see relative_step).
    """
    best = relative_step(precision, scheme)
    steps = (param.step() for param in params)
    return np.array([best if step is None else step for step in steps])


def corrected_evidence(
        evidence: Evidence,
        normalisation: Evidence
) -> Evidence:
    """
    Return the evidence of a nested sampler corrected for the priors on
    several parameters (see JointPrior).

    A nested sampler draws its points through the priors of the elements
    one at a time (FitProblem.prior_transform), which cannot hold a
    prior on several elements; so that goes into its likelihood instead
    (FitProblem.nested_log_likelihood_batch), as BayesianBBarolo adds
    its curvature penalty. The posterior is exact, but the evidence is
    then that of the prior pi(x) e^(-chi2/2) unnormalised: C times the
    evidence, with C = int pi(x) e^(-chi2/2) dx, which depends on the
    priors alone, not on the data (a strong smoothness prior over 30
    rings can make it 1e-20). C is the evidence of a run of the same
    sampler on the priors alone
    (FitProblem.joint_prior_log_density_batch; no models, so cheap):
    log Z = log Z' - log C, with the errors added in quadrature.

    Parameters
    ----------
    evidence : Evidence
        The evidence of the run on the likelihood with these priors.
    normalisation : Evidence
        The evidence of the run on these priors alone (C).
    """
    errors = (evidence.log_z_error, normalisation.log_z_error)
    return Evidence(
        log_z=evidence.log_z - normalisation.log_z,
        log_z_error=None if None in errors else math.hypot(*errors))


def inside_bounds(
        x: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        steps: np.ndarray
) -> np.ndarray:
    """
    Return values moved off their bounds by a step (to the middle, if
    the bounds are narrower than two steps). Least-squares methods need
    this: the map of bounded values of MINPACK (lmfit's leastsq, scipy's
    'lm') is flat at the bounds, and TRF's first steps from a bound are
    tiny, so a value that starts on one does not move.
    """
    inside = np.clip(x, lower + steps, upper - steps)
    narrow = upper - lower < 2 * steps
    inside[narrow] = (lower[narrow] + upper[narrow]) / 2
    return inside


def run_to_best(
        problem: FitProblem,
        run: Callable[[np.ndarray], FitRun],
        x0: np.ndarray
) -> FitRun:
    """
    Run a least-squares method from a start, and again from the best
    point evaluated for as long as it converges to a worse one.

    A method moves to its own steps alone, never to a point of the
    finite differences. Where the model has a hard edge (e.g. a range of
    azimuth), or the step is large, the Jacobian misleads it, and it can
    stop next to a better point of them.

    Parameters
    ----------
    problem : FitProblem
        The problem.
    run : Callable
        Runs the method from a start (one solution, of the least sum of
        squares).
    x0 : np.ndarray
        The start.

    Returns
    -------
    FitRun
        The last run that improved the solution.
    """
    fit = run(x0)
    residuals = problem.residuals(fit.solutions[0])
    while fit.success:
        cost = float(residuals @ residuals)
        best = problem.best()
        # A gain of less than a tenth of the reduced chi-square is
        # within the noise
        if best is None or cost - best[1] <= 0.1 * cost / residuals.size:
            break
        again = run(best[0])
        residuals = problem.residuals(again.solutions[0])
        if not residuals @ residuals < cost:
            break
        fit = again
    return fit


class LeastSquaresFunctions:
    """
    Residuals and their Jacobian by finite differences, for
    least-squares libraries that take a Jacobian function.

    Their own finite differences do not suit GBKFIT's models: scipy's
    steps are relative to |x|, and at x = 0 (a common start, e.g. of
    xpos or vsys) fall back to a step for float64 (1.5e-8), below the
    precision of float32 models, so the Jacobian column is 0 and the
    value never moves. These steps are of the scale of each value
    (see finite_difference_steps).

    The last residuals are kept, so a forward-difference Jacobian at the
    point evaluated last costs one evaluation per variable. The steps of
    a Jacobian are evaluated in one batch
    (see FitProblem.residuals_batch).

    A variable whose column of a Jacobian is 0 (the residuals do not
    change at its step) is a warning, once: whether they change at 100
    times the step (the step is below the precision of the model) or
    not. It may move elsewhere: a value can matter only where others
    let it. If they change with none at the start, the library could
    not move from there: an error.

    Parameters
    ----------
    func_batch : Callable
        The residuals at several values of the variables (one per row),
        a new array for each.
    lower, upper : np.ndarray
        The bounds of the variables.
    scales : np.ndarray
        The typical scales of the variables (see FitParam.scale).
    scheme : {'forward', 'central'}
        The finite differences.
    relative : float or np.ndarray
        The relative step: one for all, or of each variable
        (see relative_steps).
    names : Sequence[str]
        The names of the variables (of the warnings).
    takes_bad_points : bool, optional
        Whether the library takes residuals that are not finite, at a
        point that the objective cannot evaluate
        (see FitProblem.residuals_batch; e.g. scipy's 'trf' and
        'dogbox', which shrink their step), or not (MINPACK: scipy's
        'lm', lmfit's 'leastsq'), which is then an error.
    """

    def __init__(
            self,
            func_batch: Callable[[np.ndarray], Sequence[np.ndarray]],
            lower: np.ndarray,
            upper: np.ndarray,
            scales: np.ndarray,
            scheme: Literal['forward', 'central'],
            relative: float | np.ndarray,
            names: Sequence[str],
            takes_bad_points: bool = True
    ):
        self._func_batch = func_batch
        self._names = tuple(names)
        self._flat: set[int] = set()
        self._takes_bad_points = takes_bad_points
        self._lower = lower
        self._upper = upper
        self._scales = scales
        self._scheme: Literal['forward', 'central'] = scheme
        self._relative = relative
        self._last_x: np.ndarray | None = None
        self._last_residuals: np.ndarray | None = None
        self._last_jacobian_x: np.ndarray | None = None
        self._last_jacobian: np.ndarray | None = None
        self._best_x: np.ndarray | None = None
        self._best_cost = np.inf

    def best(self) -> np.ndarray | None:
        """
        Return the point of the lowest sum of squared residuals that the
        library asked for, if any.
        """
        return None if self._best_x is None else self._best_x.copy()

    def residuals(self, x: np.ndarray) -> np.ndarray:
        """
        Return the residuals at x (a new array).

        Raises
        ------
        ModelEvaluationError
            If the objective cannot evaluate x, and the library does not
            take such points (see takes_bad_points).
        """
        residuals = self._func_batch(np.atleast_2d(x))[0]
        if not self._takes_bad_points and not np.all(np.isfinite(residuals)):
            raise ModelEvaluationError(
                f"the objective cannot be evaluated at the free values "
                f"{np.asarray(x).tolist()}, which MINPACK (scipy's 'lm', "
                f"lmfit's 'leastsq') cannot take: use scipy's 'trf' or "
                f"lmfit's 'least_squares', which take them as bad steps")
        self._last_x = np.array(x, dtype=float)
        self._last_residuals = residuals
        # See FitProblem.residuals
        with threadutils.single_threaded_blas():
            cost = float(residuals @ residuals)
        if cost < self._best_cost:
            self._best_cost = cost
            self._best_x = self._last_x.copy()
        return residuals

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """
        Return the Jacobian of the residuals at x (a new array; that of
        the last point is kept, since some libraries ask for it twice).

        Raises
        ------
        NoSolutionError
            If the residuals change with no variable at the start (the
            first Jacobian).
        """
        x = np.array(x, dtype=float)
        if not np.array_equal(x, self._last_jacobian_x):
            f0 = (self._last_residuals if np.array_equal(x, self._last_x)
                  else None)
            steps = finite_difference_steps(
                x, self._scales, self._relative)
            start = self._last_jacobian is None
            self._last_jacobian = jacobian(
                self._func_batch, x, steps, self._lower, self._upper,
                self._scheme, f0)
            self._check_flat(x, steps, f0, start)
            self._last_jacobian_x = x
        return self._last_jacobian.copy()

    def _check_flat(
            self,
            x: np.ndarray,
            steps: np.ndarray,
            f0: np.ndarray | None,
            start: bool
    ) -> None:
        """
        Warn of the variables of zero columns of the last Jacobian (at
        x), each once, or raise if all are zero at the start (see
        jacobian).
        """
        flat = np.flatnonzero(~np.any(self._last_jacobian, axis=0))
        new = [i for i in flat if i not in self._flat]
        if not new:
            return
        self._flat.update(new)
        wider = self._change_at_wider_steps(x, steps, f0, new)
        if start and len(flat) == len(x):
            raise NoSolutionError(
                "no free value changes the residuals at the start at its "
                "step of the finite differences, "
                + ("but some do at 100 times it: give the fitter a larger "
                   "step" if any(wider) else
                   "even at 100 times it: the fit cannot move"))
        for i, moves in zip(new, wider):
            _log.warning(
                "the residuals do not change with %s here at its step of "
                "the finite differences, %s", self._names[i],
                "but do at 100 times it: give it a larger step"
                if moves else "nor at 100 times it: it cannot move from here")

    def _change_at_wider_steps(
            self,
            x: np.ndarray,
            steps: np.ndarray,
            f0: np.ndarray | None,
            indices: list[int]
    ) -> list[bool]:
        """
        Return whether the residuals change with each of the variables
        (of the indices) at 100 times its step from x.
        """
        def func_batch(points: np.ndarray) -> Sequence[np.ndarray]:
            full = np.repeat(x[None, :], len(points), axis=0)
            full[:, indices] = points
            return self._func_batch(full)
        wider = jacobian(
            func_batch, x[indices], 100 * steps[indices],
            self._lower[indices], self._upper[indices], self._scheme, f0)
        return np.any(wider, axis=0).tolist()
