"""
The problem that fitters solve: the objective as functions of the free
values.
"""

import logging
import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import (
    TYPE_CHECKING, Literal, NamedTuple, TypeAlias, cast, get_args)

import numpy as np
import numpy.typing as npt

from gbkfit.control import StopControl, Stopped
from gbkfit.fitting.evaluation_log import EvaluationLog, SubFitLog, fingerprint
from gbkfit.fitting.progress import FitProgress, ProgressObserver
from gbkfit.objective import Merits, Objective
from gbkfit.params import (
    EvaluationError, ModelEvaluationError, ParamEvaluationError, ParamSpace,
    ParamValues, Prior, joint_prior_residuals)
from gbkfit.utils import threadutils

if TYPE_CHECKING:
    from gbkfit.parallel import WorkerPool


_log = logging.getLogger(__name__)


__all__ = [
    'MERITS',
    'FitCounts',
    'FitProblem'
]


# What optimizers may minimise (see FitProblem.cost): fields of Merits
Merit: TypeAlias = Literal['chi2', 'aicp']
MERITS: tuple[Merit, ...] = get_args(Merit)


class FitCounts(NamedTuple):
    """
    The model evaluations of a fit problem (see FitProblem.counts):
    their numbers (see FitProblem.nevals, nan_nevals and failed_nevals),
    and the best point and its chi-square (see FitProblem.best), if any;
    of a sub-fit, those that its fit adds to its own (see add_counts).
    """
    nevals: int
    nan_nevals: int
    failed_nevals: int
    best: tuple[list[float], float] | None


# The numbers of a point whose parameters cannot be evaluated
_UNEVALUATED = Merits(chi2=math.inf, log_likelihood=-math.inf, aicp=math.inf)


class FitProblem:
    """
    The objective of a fit as functions of the free values: a vector x
    in the order of ParamSpace.free_properties. Fitters call these
    functions; the problem counts the model evaluations and keeps the
    best point seen.

    Values for which the parameters cannot be evaluated (e.g. outside
    their valid range; see ParamEvaluationError) give a chi-square of
    inf and a log-likelihood of -inf; residuals give infinities, or
    raise the error at the start (see residuals_batch). So do the values
    for which the priors on several parameters cannot be (e.g. where a
    derived value that they read is not finite;
    see ParamSpace.expression): a cost of inf, a log-prior and what
    nested samplers integrate of -inf.

    Optimizers minimise its merit (see cost): the chi-square, or the
    AICp (see Objective.aicp; e.g. of models whose solved values are
    regularised). Free elements may have priors: samplers need one for
    each, optimizers take any (then they minimise the merit plus the
    chi-square of the priors, see cost, and the residuals include those
    of the priors). The parameters may also have priors on several of
    them at once (see ParamSpace and JointPrior), which add to the
    priors of the elements the same way.

    The batch functions take several points (one per row). With a pool
    of workers (see WorkerPool), they evaluate them at once, on copies
    of the objective; the problem counts, keeps, logs and reports them
    in their order, as without one.

    The problem reports the progress of the fit to the given observers
    (see FitProgress): at most every interval seconds as it evaluates or
    as the fitter says how far it is (see set_done), when the stage
    changes (see set_stage), and at the end (see finish).
    An observer that raises is logged and dropped: the fit goes on.

    A model evaluation whose chi-square or log-likelihood is not a
    number (e.g. of a model that is NaN where the data have values)
    counts as one whose parameters cannot be evaluated (inf and -inf);
    residuals with NaN go to the fitter as they are (least-squares
    libraries reject or refuse them). Both are counted (see nan_nevals),
    and the first is logged.

    Every model evaluation raises Stopped once the control (if any) is
    stopped: those of a batch before it count, without a pool (with one,
    a batch raises it before and after the workers evaluate it, and none
    of the batch count). The numbers of each evaluation (see Merits; of
    residuals too, but not the residuals) go to the log (if any), and
    those of a fit that resumes come from it while it lasts
    (see EvaluationLog).

    Parameters
    ----------
    objective : Objective
        The objective.
    params : ParamSpace
        The parameters of the models of the objective.
    priors : Sequence of Prior or None, optional
        The prior of each free element, in order (None for an element
        without one).
    observers : Sequence of ProgressObserver, optional
        Who receives the progress of the fit.
    interval : float, optional
        The least time between two reports as it evaluates (s).
    control : StopControl, optional
        The control of the fit, to stop it.
    log : EvaluationLog, optional
        The log of the evaluations (of a fit that resumes, or a new
        one).
    pool : WorkerPool, optional
        Workers of copies of the objective, which evaluate the batches
        at once.
    merit : {'chi2', 'aicp'}, optional
        What optimizers minimise (see cost).

    Raises
    ------
    ValueError
        If the parameter space lacks parameters of the objective, the
        objective does not solve its solved elements
        (see Objective.solves), nothing is free, the number of priors is
        wrong, the log is of a fit of other free elements, the pool is
        of another objective, or the merit is unknown.
    ValueError
        If a prior on several parameters is invalid.
    """

    def __init__(
            self,
            objective: Objective,
            params: ParamSpace,
            priors: Sequence[Prior | None] | None = None,
            observers: Sequence[ProgressObserver] = (),
            interval: float = 2.0,
            control: StopControl | None = None,
            log: EvaluationLog | None = None,
            pool: WorkerPool | None = None,
            merit: Merit = 'chi2',
            step_models: int | None = None
    ):
        if missing := set(objective.pdescs()) - set(params.pdescs()):
            raise ValueError(
                f"these parameters of the objective are missing from the "
                f"parameter space: {sorted(missing)}")
        if objective.solves() != params.solves():
            raise ValueError(
                "the objective must solve the solved elements of the "
                "parameters, with their solves: make it with "
                "Objective(group_plan, likelihoods, params.solves())")
        names = tuple(params.free_properties())
        if not names:
            raise ValueError("no parameter is free")
        if priors is not None and len(priors) != len(names):
            raise ValueError(
                f"expected {len(names)} priors, one per free element, got "
                f"{len(priors)}")
        if pool is not None and pool.objective() is not objective:
            raise ValueError("the pool is of workers of another objective")
        if merit not in MERITS:
            raise ValueError(
                f"the merit must be one of {list(MERITS)}; it is {merit!r}")
        self._objective = objective
        self._params = params
        self._names = names
        self._priors = None if priors is None else tuple(priors)
        if self._priors is not None and set(self._priors) == {None}:
            self._priors = None
        self._joint = joint_prior_residuals(
            params, objective.group_plan().functions())
        # What the cost of optimizers is: the chi-square, or else a
        # cost of its own, see cost
        self._cost_merit = (
            'chi2' if merit == 'chi2' and not self.has_priors() else 'cost')
        # What the chi-squares recorded are, see FitProgress.merit
        self._recorded = 'chi2'
        self._precision = max(
            float(np.finfo(obs.dtype()).eps)
            for obs in objective.group().observations())
        self._nevals = 0
        self._nan_nevals = 0
        self._failed_nevals = 0
        # The number of residuals, once a point was evaluated:
        # see residuals_batch
        self._nresiduals: int | None = None
        self._best_x: np.ndarray | None = None
        self._best_chi2 = math.inf
        self._observers = tuple(observers)
        self._interval = interval
        self._stage = 'fit'
        # How far the fitter is, of one of a fixed length: done, total
        # and unit; see set_done
        self._done: tuple[int, int, str] | None = None
        # The models of each of its steps; see FitProgress.step_models
        self._step_models = step_models
        self._start = time.perf_counter()
        self._last_chi2 = math.inf
        self._last_report = self._start
        self._control = control
        self._log = log
        self._pool = pool
        self._merit = merit
        if log is not None:
            log.begin(names, fingerprint(objective.datasets()))

    def objective(self) -> Objective:
        """Return the objective."""
        return self._objective

    def params(self) -> ParamSpace:
        """Return the parameter space."""
        return self._params

    def names(self) -> tuple[str, ...]:
        """Return the names of the free elements, in order."""
        return self._names

    def ndim(self) -> int:
        """Return the number of free elements."""
        return len(self._names)

    def priors(self) -> tuple[Prior | None, ...] | None:
        """
        Return the priors of the free elements (None for one without),
        if any has one.
        """
        return self._priors

    def merit(self) -> str:
        """Return what optimizers minimise (see cost)."""
        return self._merit

    def precision(self) -> float:
        """
        Return the relative precision of the models: the machine epsilon
        of the least precise observation (e.g. 1.2e-7 for float32). It
        sets the steps of finite differences.
        """
        return self._precision

    def nevals(self) -> int:
        """Return the number of model evaluations so far."""
        return self._nevals

    def nan_nevals(self) -> int:
        """
        Return the number of model evaluations so far whose chi-square
        was not a number.
        """
        return self._nan_nevals

    def failed_nevals(self) -> int:
        """
        Return the number of evaluations so far where the parameters,
        the model or a solve failed (see EvaluationError).
        """
        return self._failed_nevals

    def best(self) -> tuple[np.ndarray, float] | None:
        """
        Return the point with the lowest chi-square so far, and its
        chi-square (of optimizers: the lowest cost, see cost).
        """
        if self._best_x is None:
            return None
        return self._best_x.copy(), self._best_chi2

    def counts(self) -> FitCounts:
        """
        Return the numbers of its model evaluations so far, and its best
        point (in JSON values: e.g. for the log of the sub-fits of a
        fit).
        """
        best = (
            None if self._best_x is None
            else (self._best_x.tolist(), float(self._best_chi2)))
        return FitCounts(
            self._nevals, self._nan_nevals, self._failed_nevals, best)

    def add_counts(self, counts: FitCounts) -> None:
        """
        Add the model evaluations of a sub-fit of the fit (e.g. a start
        of multistart, run on its own problem; see run_subfits) to its
        own (reported with the next report; see set_done).
        """
        self._nevals += counts.nevals
        self._nan_nevals += counts.nan_nevals
        self._failed_nevals += counts.failed_nevals
        if counts.best is not None:
            x, chi2 = counts.best
            self._last_chi2 = chi2
            if chi2 < self._best_chi2:
                self._best_chi2 = chi2
                self._best_x = np.array(x, dtype=float)

    def pool(self) -> WorkerPool | None:
        """Return the workers of copies of the objective, if any."""
        return self._pool

    def control(self) -> StopControl | None:
        """Return the control of the fit, if any."""
        return self._control

    def subfit_log(self) -> SubFitLog | None:
        """
        Return the log of the outcomes of the sub-fits of the fit
        (see EvaluationLog.subfits), if it has a log.
        """
        return None if self._log is None else self._log.subfits()

    def derived_elements(self, values: ParamValues) -> dict[str, float]:
        """
        Return the value of each element of each derived value at the
        values of the parameters, with the functions of the models of
        the objective (see ParamSpace.derived_elements).

        Raises
        ------
        ParamEvaluationError
            If an expression fails.
        """
        return self._params.derived_elements(
            values, self._objective.group_plan().functions())

    def evaluate(self, x: npt.ArrayLike) -> ParamValues:
        """
        Return the values of all parameters at the given free values.

        Raises
        ------
        ParamEvaluationError
            If the parameters cannot be evaluated there.
        """
        return self._params.evaluate(np.asarray(x, dtype=float))

    def residuals(self, x: npt.ArrayLike) -> np.ndarray:
        """
        Return the weighted residuals that count at the given free
        values, in a new array (see Objective.residuals), followed by
        those of the priors (see prior_residuals).

        Raises
        ------
        EvaluationError
            If the parameters, the model, a solve or the priors on
            several parameters fail there, before any point was
            evaluated (after it, see residuals_batch).
        TypeError
            If a prior has no residual (see Prior.has_residual).
        Stopped
            If the fit was asked to stop.
        """
        return self.residuals_batch(np.atleast_2d(x))[0]

    def residuals_batch(self, xs: npt.ArrayLike) -> list[np.ndarray]:
        """
        Return the residuals at each point (one per row; see residuals):
        infinities at a point where the parameters cannot be evaluated,
        the model or a solve fails, or the priors on several parameters
        do (counted as by the other fitters, see failed_nevals), so that
        least squares take it as a bad step (e.g. scipy's trust region
        shrinks), once they had a point they could evaluate (the start).

        Raises
        ------
        EvaluationError
            If one of those fails at a point before any point was
            evaluated.
        """
        xs = _points(xs)
        values = []
        for x in xs:
            try:
                values.append(self.evaluate(x))
            except ParamEvaluationError as e:
                values.append(e)
        evaluated = self.map_objective(_residuals_or_failure, [
            value for value in values
            if not isinstance(value, ParamEvaluationError)])
        batch = []
        for x, value in zip(xs, values):
            result = (
                value if isinstance(value, ParamEvaluationError)
                else next(evaluated))
            if isinstance(result, EvaluationError):
                batch.append(self._unevaluated_residuals(x, result))
                if self._log is not None:
                    self._log.append(x, _UNEVALUATED)
                continue
            residuals, merits = result
            if self._log is not None:
                self._log.append(x, merits)
            if self.has_priors():
                try:
                    residuals = np.concatenate(
                        [residuals, self.prior_residuals(x, strict=True)])
                except ParamEvaluationError as e:
                    # A prior on several parameters fails: a bad step,
                    # of a model evaluated (see cost_batch)
                    batch.append(self._unevaluated_residuals(x, e))
                    self._record(x, math.inf, self._cost_merit)
                    continue
            self._nresiduals = residuals.size
            # A multithreaded dot product leaves the BLAS threads
            # spinning into the next evaluation
            with threadutils.single_threaded_blas():
                cost = float(residuals @ residuals)
            # Not a number: counted as by the other functions, not as an
            # evaluation
            if math.isnan(cost):
                self._count_nan(x)
            else:
                self._record(x, cost, self._cost_merit)
            batch.append(residuals)
        return batch

    def _unevaluated_residuals(
            self, x: np.ndarray, failure: EvaluationError
    ) -> np.ndarray:
        """
        Return the residuals of a point that cannot be evaluated
        (see residuals_batch): infinities, of the number of those of the
        points evaluated before (with those of the priors), counted as
        by the other fitters (see _merits); or raise the failure if
        there were none.
        """
        if self._nresiduals is None:
            raise failure
        self._count_failed(x, failure)
        return np.full(self._nresiduals, np.inf)

    def chi2(self, x: npt.ArrayLike) -> float:
        """Return the chi-square at the given free values."""
        return float(self.chi2_batch(np.atleast_2d(x))[0])

    def cost(self, x: npt.ArrayLike) -> float:
        """
        Return what optimizers minimise at the given free values: the
        merit (see Merits: the chi-square, or the AICp) plus the
        chi-square of the priors (see Prior.chi2; with the chi-square,
        -2 log of the posterior, up to a constant), or the merit without
        priors.
        """
        return float(self.cost_batch(np.atleast_2d(x))[0])

    def prior_chi2(self, x: npt.ArrayLike) -> float:
        """
        Return the chi-square of the priors at the given free values
        (see Prior.chi2), with that of the priors on several parameters
        (the sum of the squares of their residuals; see JointPrior); 0
        without priors.

        Raises
        ------
        ParamEvaluationError
            If there are priors on several parameters, and the
            parameters cannot be evaluated there.
        """
        joint = self._joint_residuals(x)
        return float(sum(
            prior.chi2(value) for prior, value in self._given_priors(x))
            + joint @ joint)

    def prior_residuals(
            self,
            x: npt.ArrayLike,
            strict: bool = False
    ) -> np.ndarray:
        """
        Return the residuals of the priors that have them at the given
        free values (see Prior.residual), in the order of the elements,
        then those of the priors on several parameters (see JointPrior);
        empty without priors. With strict, raise TypeError for a prior
        without one.

        Raises
        ------
        ParamEvaluationError
            If there are priors on several parameters, and the
            parameters cannot be evaluated there.
        """
        return np.concatenate([np.array([
            prior.residual(value) for prior, value in self._given_priors(x)
            if strict or prior.has_residual()], dtype=float),
            self._joint_residuals(x)])

    def log_likelihood(self, x: npt.ArrayLike) -> float:
        """
        Return the log-likelihood at the given free values
        (see Objective.log_likelihood).
        """
        return float(self.log_likelihood_batch(np.atleast_2d(x))[0])

    def log_prior(self, x: npt.ArrayLike) -> float:
        """
        Return the log of the prior density at the given free values:
        with priors on several parameters, up to a constant (their
        -chi2 / 2; see JointPrior); -inf where the parameters cannot be
        evaluated.

        Raises
        ------
        RuntimeError
            If the problem has no priors.
        """
        if not self.has_priors():
            raise RuntimeError("the problem has no priors")
        log_prior = float(sum(
            prior.log_pdf(value) for prior, value in self._given_priors(x)))
        if not (self._joint and math.isfinite(log_prior)):
            return log_prior
        try:
            joint = self._joint_residuals(x)
        except ParamEvaluationError as e:
            self._count_failed(x, e)
            return -math.inf
        return log_prior - 0.5 * float(joint @ joint)

    def log_posterior(self, x: npt.ArrayLike) -> float:
        """
        Return the log of the posterior density (up to a constant) at
        the given free values. Points outside the support of the priors
        are not evaluated.

        Raises
        ------
        Stopped
            If the fit was asked to stop.
        """
        return float(self.log_posterior_batch(np.atleast_2d(x))[0])

    def prior_transform(self, u: npt.ArrayLike) -> np.ndarray:
        """
        Return the free values of points of the unit cube, by the ppf of
        each prior (the transform of nested samplers).

        Parameters
        ----------
        u : ArrayLike
            One point, or one per row.

        Returns
        -------
        np.ndarray
            The free values, of the shape of u.

        Raises
        ------
        RuntimeError
            If the problem has no priors.
        """
        priors = self._require_priors()
        u = np.asarray(u, dtype=float)
        x = np.empty_like(u)
        for i, prior in enumerate(priors):
            x[..., i] = prior.ppf(u[..., i])
        return x

    def chi2_batch(self, xs: npt.ArrayLike) -> np.ndarray:
        """Return the chi-square of each point (one per row)."""
        chi2 = []
        for x, merits in self._merits(_points(xs)):
            if merits is None:
                chi2.append(math.inf)
                continue
            self._record(x, merits.chi2, 'chi2')
            chi2.append(merits.chi2)
        return np.array(chi2)

    def cost_batch(self, xs: npt.ArrayLike) -> np.ndarray:
        """Return the cost of each point (one per row; see cost)."""
        costs = []
        for x, merits in self._merits(_points(xs)):
            if merits is None:
                costs.append(math.inf)
                continue
            try:
                cost = getattr(merits, self._merit) + self.prior_chi2(x)
            except ParamEvaluationError as e:
                self._count_failed(x, e)
                cost = math.inf
            self._record(x, cost, self._cost_merit)
            costs.append(cost)
        return np.array(costs)

    def log_likelihood_batch(self, xs: npt.ArrayLike) -> np.ndarray:
        """Return the log-likelihood of each point (one per row)."""
        log_likelihoods = []
        for x, merits in self._merits(_points(xs)):
            if merits is None:
                log_likelihoods.append(-math.inf)
                continue
            self._record(x, merits.chi2, 'chi2')
            log_likelihoods.append(merits.log_likelihood)
        return np.array(log_likelihoods)

    def log_posterior_batch(self, xs: npt.ArrayLike) -> np.ndarray:
        """
        Return the log-posterior of each point (one per row;
        see log_posterior).
        """
        self._check_stop()
        xs = _points(xs)
        log_prior = np.array([self.log_prior(x) for x in xs])
        inside = np.isfinite(log_prior)
        log_posterior = np.full(len(xs), -math.inf)
        log_posterior[inside] = (
            log_prior[inside] + self.log_likelihood_batch(xs[inside]))
        return log_posterior

    def has_priors(self) -> bool:
        """
        Return whether there are priors: of free elements (see priors),
        or on several parameters (see has_joint_priors).
        """
        return self._priors is not None or self.has_joint_priors()

    def has_joint_priors(self) -> bool:
        """
        Return whether the parameters have priors on several of them
        (see JointPrior).
        """
        return bool(self._joint)

    def nested_log_likelihood(self, x: npt.ArrayLike) -> float:
        """
        Return what nested samplers integrate over the priors of the
        elements at the given free values
        (see nested_log_likelihood_batch).
        """
        return float(self.nested_log_likelihood_batch(np.atleast_2d(x))[0])

    def nested_log_likelihood_batch(self, xs: npt.ArrayLike) -> np.ndarray:
        """
        Return what nested samplers integrate over the priors of the
        elements (see prior_transform) at each point (one per row): the
        log-likelihood (see log_likelihood_batch), plus the log of the
        priors on several parameters, -chi2 / 2 (see JointPrior), which
        a prior transform cannot draw from (it draws each element
        alone).

        Their evidence is then that of these priors unnormalised, C
        times the evidence (see joint_prior_log_density_batch).
        """
        xs = _points(xs)
        log_likelihood = self.log_likelihood_batch(xs)
        if self._joint:
            for i, x in enumerate(xs):
                if np.isfinite(log_likelihood[i]):
                    log_likelihood[i] += self.joint_prior_log_density(x)
        return log_likelihood

    def joint_prior_log_density(self, x: npt.ArrayLike) -> float:
        """
        Return the log of the priors on several parameters at the given
        free values (see joint_prior_log_density_batch).
        """
        return float(self.joint_prior_log_density_batch(
            np.atleast_2d(x))[0])

    def joint_prior_log_density_batch(
            self,
            xs: npt.ArrayLike
    ) -> np.ndarray:
        """
        Return the log of the priors on several parameters, -chi2 / 2
        (see JointPrior), at each point (one per row; -inf where the
        parameters or the priors cannot be evaluated), without the
        models of the observations (with the functions of the models
        that the derived values they read take,
        see ParamSpace.derived_values): nested samplers integrate it
        over the priors of the elements, which gives the normalisation
        that their evidence lacks (see nested_log_likelihood_batch). It
        does not count, keep or log the points, but those where the
        priors fail (see failed_nevals).
        """
        log_density = []
        for x in _points(xs):
            try:
                joint = self._joint_residuals(x)
            except ParamEvaluationError as e:
                self._count_failed(x, e)
                log_density.append(-math.inf)
                continue
            log_density.append(-0.5 * float(joint @ joint))
        return np.array(log_density)

    def map_objective[T](
            self,
            function: Callable[[Objective, ParamValues], T],
            values: Sequence[ParamValues]
    ) -> Iterator[T]:
        """
        Yield function(objective, v) for each of the given parameter
        values v (see evaluate), in order: with a pool, on its workers
        at once (see WorkerPool; the function and the values are pickled
        for those of other processes); else on the objective, one after
        the other as they are taken. It does not count, keep or log the
        evaluations (the other functions do).

        Raises
        ------
        Stopped
            At an evaluation, if the fit was asked to stop.
        """
        if self._pool is not None:
            self._check_stop()
            evaluated = self._pool.map(function, values)
            self._check_stop()
            yield from evaluated
        else:
            function = self._stoppable(function)
            for v in values:
                yield function(self._objective, v)

    def _require_priors(self) -> tuple[Prior, ...]:
        """
        Return the priors, or raise RuntimeError unless every free
        element has one.
        """
        if self._priors is None or None in self._priors:
            raise RuntimeError("not every free element has a prior")
        return cast(tuple[Prior, ...], self._priors)

    def _joint_residuals(self, x: npt.ArrayLike) -> np.ndarray:
        """
        Return the residuals of the priors on several parameters at the
        given free values (empty without them).
        """
        if not self._joint:
            return np.empty(0)
        values = self._params.without_solved(self.evaluate(x))
        return np.concatenate([residuals(values) for residuals in self._joint])

    def _given_priors(
            self,
            x: npt.ArrayLike
    ) -> list[tuple[Prior, float]]:
        """Return the priors there are, with their free values."""
        if self._priors is None:
            return []
        return [
            (prior, value) for prior, value in zip(
                self._priors, np.asarray(x, dtype=float).tolist())
            if prior is not None]

    def record_chain(
            self,
            positions: np.ndarray,
            log_probs: np.ndarray
    ) -> None:
        """
        Write a step of the chain of an MCMC sampler to the log, if any
        (see EvaluationLog.record_chain).
        """
        if self._log is not None:
            self._log.record_chain(positions, log_probs)

    def close(self) -> None:
        """Close the log, if any."""
        if self._log is not None:
            self._log.close()

    def _check_stop(self) -> None:
        """Raise Stopped if the fit was asked to stop."""
        if self._control is not None and self._control.stopped():
            raise Stopped("the fit was asked to stop")

    def _stoppable[T](
            self,
            function: Callable[[Objective, ParamValues], T]
    ) -> Callable[[Objective, ParamValues], T]:
        """
        Return the function of an evaluation, which raises Stopped first
        if the fit was asked to stop.
        """
        def stoppable(objective: Objective, values: ParamValues) -> T:
            self._check_stop()
            return function(objective, values)
        return stoppable

    def _merits(
            self,
            xs: np.ndarray
    ) -> Iterator[tuple[np.ndarray, Merits | None]]:
        """
        Yield each point (one per row) with its numbers (see Merits), or
        None where the parameters cannot be evaluated, the model or a
        solve fails (counted; see failed_nevals), or the numbers are not
        numbers: from the log while a fit that resumes replays it, else
        from the objective (see map_objective), and logged (None as
        infinities, numbers that are not as they are).

        Raises
        ------
        Stopped
            If the fit was asked to stop.
        """
        # The log replays the first points of a batch at most: its
        # replay ends at the first point it does not have
        new = []
        for x in xs:
            logged = None if self._log is None else self._log.replay(x)
            if logged is not None:
                yield x, self._evaluated(x, logged)
                continue
            try:
                new.append((x, self.evaluate(x)))
            except ParamEvaluationError as e:
                self._count_failed(x, e)
                new.append((x, None))
        evaluated = self.map_objective(
            _merits_or_failure,
            [values for _, values in new if values is not None])
        for x, values in new:
            merits = _UNEVALUATED if values is None else next(evaluated)
            if isinstance(merits, ModelEvaluationError):
                self._count_failed(x, merits)
                merits = _UNEVALUATED
            if self._log is not None:
                self._log.append(x, merits)
            yield x, self._evaluated(x, merits)

    def _evaluated(self, x: np.ndarray, merits: Merits) -> Merits | None:
        """
        Return the numbers of a point, or None for those of a point
        whose parameters could not be evaluated (infinities), or that
        are not numbers (counted).
        """
        if any(math.isnan(number) for number in merits):
            self._count_nan(x)
            return None
        return None if merits == _UNEVALUATED else merits

    def _count_nan(self, x: np.ndarray) -> None:
        """
        Count a model evaluation whose chi-square is not a number, and
        log the first.
        """
        if not self._nan_nevals:
            _log.warning(
                "the chi-square is not a number at the free values %s (e.g. "
                "a model that is NaN where the data have values); see the "
                "diagnostics 'nan_nevals' of the result",
                dict(zip(self._names, np.asarray(x).tolist())))
        self._nan_nevals += 1

    def _count_failed(self, x: np.ndarray, failure: EvaluationError) -> None:
        """
        Count an evaluation where the parameters (e.g. a tie, a
        transform or a joint prior), the model or a solve failed, and
        log the first, with its message (which says what is wrong).
        """
        if not self._failed_nevals:
            _log.warning(
                "the parameters or the model cannot be evaluated at the free "
                "values %s (%s): such points count as ones the fitter cannot "
                "evaluate; see the diagnostics 'failed_nevals' of the result",
                dict(zip(self._names, np.asarray(x).tolist())), failure)
        self._failed_nevals += 1

    def set_stage(self, stage: str) -> None:
        """
        Set what the fit is doing (see FitProgress.stage), and report
        it; how far the fitter was is not of the new stage
        (see set_done).
        """
        self._stage = stage
        self._done = None
        self._report()

    def set_done(self, done: int, total: int, unit: str) -> None:
        """
        Set how far a fitter of a fixed length is
        (see FitProgress.done): done of total, in its unit
        (e.g. 'steps'); reported now if the interval has passed (e.g. of
        a fitter whose evaluations its workers count, as multistart's
        starts) or the fitter is done, else with the next report.
        """
        self._done = (done, total, unit)
        if self._observers and (
                done >= total
                or time.perf_counter() - self._last_report >= self._interval):
            self._report()

    def finish(self) -> None:
        """Report the end of the fit."""
        self._report(final=True)

    def _record(self, x: npt.ArrayLike, chi2: float, merit: str) -> None:
        """
        Count an evaluation of the chi-square, or of the cost, of the
        given merit (see FitProgress.merit), keep the point if it is the
        best, and report the progress if the interval has passed.
        """
        self._nevals += 1
        self._recorded = merit
        self._last_chi2 = chi2
        if chi2 < self._best_chi2:
            self._best_chi2 = chi2
            self._best_x = np.array(x, dtype=float)
        if (self._observers and time.perf_counter() - self._last_report
                >= self._interval):
            self._report()

    def _report(self, final: bool = False) -> None:
        """Report the progress to the observers."""
        now = time.perf_counter()
        self._last_report = now
        if not self._observers:
            return
        best = (
            None if self._best_x is None
            else dict(zip(self._names, self._best_x.tolist())))
        done, total, unit = self._done or (None, None, None)
        progress = FitProgress(
            self._stage, self._nevals, now - self._start, self._last_chi2,
            self._best_chi2, best, final, self._recorded, done, total, unit,
            self._step_models)
        failed = []
        for observer in self._observers:
            try:
                observer(progress)
            except Exception:
                _log.exception(
                    "a progress observer failed; the fit goes on without it")
                failed.append(observer)
        self._observers = tuple(
            observer for observer in self._observers
            if observer not in failed)


def _merits_or_failure(
        objective: Objective, values: ParamValues
) -> Merits | ModelEvaluationError:
    """
    Return the merits of an objective at the values of the parameters,
    or the failure of its model or a solve there
    (see ModelEvaluationError), which a point of a batch must not raise
    for the others.
    """
    try:
        return objective.merits(values)
    except ModelEvaluationError as e:
        return e


def _residuals_or_failure(
        objective: Objective, values: ParamValues
) -> tuple[np.ndarray, Merits] | ModelEvaluationError:
    """
    Return the residuals that count and the merits of an objective at
    the values of the parameters (see Objective.residuals), or the
    failure of its model or a solve there (see _merits_or_failure).
    """
    try:
        return objective.residuals_and_merits(values, counted_only=True)
    except ModelEvaluationError as e:
        return e


def _points(xs: npt.ArrayLike) -> np.ndarray:
    """Return points of free values, one per row."""
    return np.atleast_2d(np.asarray(xs, dtype=float))
