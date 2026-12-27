"""
The base class of the fitters, and what their runs give.
"""

import abc
import copy
import dataclasses
import importlib.metadata
import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import (
    TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple, Self,
    TypeAlias)

import numpy as np

import gbkfit.units
from gbkfit.config import (
    Choices, InputError, TypedParser, TypedSerializable, check_options,
    config_path, raise_all)
from gbkfit.control import StopControl, Stopped
from gbkfit.fitting._judgement import fit_warnings
from gbkfit.fitting._orientations import in_range
from gbkfit.fitting.evaluation_log import EvaluationLog
from gbkfit.fitting.fitparams import FitParam, FitParamClass
from gbkfit.fitting.problem import FitProblem, Merit
from gbkfit.fitting.progress import FitWork, ProgressObserver
from gbkfit.fitting.result import (
    Evidence, FitResult, FitSolution, Posterior)
from gbkfit.fitting.uncertainty import (
    UncertaintyOptions, covariance, laplace_posterior, sample_values)
from gbkfit.objective import Objective
from gbkfit.params import (
    EvaluationError, ParamEvaluationError, ParamSpace, joint_prior_residuals)

if TYPE_CHECKING:
    from gbkfit.objective import Likelihoods
    from gbkfit.parallel import WorkerPool


_log = logging.getLogger(__name__)


__all__ = [
    'FITTER_FAMILY_TITLES',
    'FitRun',
    'Fitter',
    'FitterInfo',
    'NoSolutionError',
    'fitter_parser'
]


# The option of what an optimizer minimises (see MERITS)
MeritChoice: TypeAlias = Annotated[
    Merit, Choices(chi2='Chi-square', aicp='AICp')]


class FitterInfo(NamedTuple):
    """
    What a kind of fitter is and gives, and what it needs
    (see Fitter.info): its fits check it (see Fitter.load_fit_params and
    Fitter.fit), and it can be asked of its class (e.g. which samplers
    give an evidence). The properties of the free elements that it reads
    are those of the class of its options (see Fitter.fit_param_class
    and FitParam.properties).

    Attributes
    ----------
    family : {'least_squares', 'optimizer', 'mcmc', 'nested', 'grid',
              'multistart'}
        What it is: least squares (of the residuals), an optimizer of
        one number (its merit, see FitProblem.cost), a sampler of Markov
        chains, a nested sampler, a grid, or runs of an optimizer from
        many starts (see FitterMultiStart).
    gives : tuple of {'posterior', 'evidence'}
        What it gives besides its solutions and their uncertainty
        (see UncertaintyOptions).
    needs : tuple of {'residuals'}
        What it needs of the objective: its residuals
        (see Objective.gives_residuals).
    batches : bool
        Whether it evaluates points in batches, which workers evaluate
        at once (see WorkerPool; of multistart, its starts, which they
        run at once).
    min_free : int
        The fewest free elements that it fits.
    fit_param_class : type or None
        The class of the options of its free elements (see FitParam);
        None for a fitter that takes those of another (multistart).
    """
    family: Literal[
        'least_squares', 'optimizer', 'mcmc', 'nested', 'grid',
        'multistart']
    gives: tuple[Literal['posterior', 'evidence'], ...] = ()
    needs: tuple[Literal['residuals'], ...] = ()
    batches: bool = True
    min_free: int = 1
    fit_param_class: FitParamClass | None = None


# The families of fitters (see FitterInfo.family), each with its title,
# in the order people meet them: from the quickest to the most thorough
FITTER_FAMILY_TITLES = dict(
    least_squares='Least squares',
    optimizer='Optimizer',
    grid='Grid',
    multistart='Multi-start',
    mcmc='MCMC',
    nested='Nested sampling')


@dataclasses.dataclass
class FitRun:
    """
    What the run of a fitter gives (see Fitter._run).

    Attributes
    ----------
    solutions : list of np.ndarray
        The free values of each solution, best first.
    success : bool
        Whether the fitter reports success.
    message : str
        The message of the fitter.
    samples : np.ndarray, optional
        The free values of the posterior samples (samplers), one per
        row.
    unused : np.ndarray, optional
        Which free elements each sample does not use (e.g. the rows of a
        table that DNest4 leaves out; samples by free elements, bool):
        NaN in the posterior. The samples hold the values with which the
        model was evaluated there.
    weights : np.ndarray, optional
        The weight of each sample (nested samplers).
    evidence : Evidence, optional
        The evidence (nested samplers).
    diagnostics : dict, optional
        Numbers that tell how well the fitter worked.
    raw : object, optional
        The result object of the fitter's library.
    """
    solutions: list[np.ndarray]
    success: bool
    message: str
    samples: np.ndarray | None = None
    unused: np.ndarray | None = None
    weights: np.ndarray | None = None
    evidence: Evidence | None = None
    diagnostics: dict[str, Any] = dataclasses.field(default_factory=dict)
    raw: object = None


class NoSolutionError(RuntimeError):
    """
    A fitter found no point with a finite cost (e.g. the parameters
    cannot be evaluated anywhere it looked), or could not move from its
    start (no free value changes the residuals there). A bootstrap
    counts such a refit as failed, and a multistart such a start.
    """


class Fitter(TypedSerializable, abc.ABC):
    """
    A fitter: it finds the free values of a parameter space that fit the
    data of an objective, and works out their uncertainty.

    Each fitter reads each free element (see ParamSpace.free_elements)
    into its class of FitParam (see fit_param_class): e.g. initial
    values and bounds for optimizers, and priors for samplers. Some
    fitters take a default of their tuning of the elements (e.g. the
    sigma of CMA-ES), for the elements without their own
    (see FreeElement). After its run, the fitter evaluates each
    solution, and computes its covariance and Laplace posterior
    (see UncertaintyOptions), unless it is a sampler, whose samples give
    the errors.

    Optimizers of one number minimise its merit (see FitProblem.cost):
    the chi-square, or the AICp (see Objective.aicp), the merit of
    models whose solved values are regularised (e.g. Schwarzschild
    models). The AICp is not a likelihood: the solutions of its fits
    have no covariance (nor Laplace posterior).

    Parameters
    ----------
    seed : int
        The seed of the random numbers (of the fitter, if random, and of
        the Laplace samples).
    uncertainty : UncertaintyOptions or None
        How to work out the uncertainty of the solutions; None for the
        default (none of samplers and of merit 'aicp';
        see _fit_uncertainty).
    merit : {'chi2', 'aicp'}, optional
        What the fitter minimises: the chi-square (samplers and least
        squares, which take the likelihood or the residuals), or the
        AICp (optimizers that take it).

    Raises
    ------
    ValueError
        If the merit is unknown, or it is 'aicp' and the uncertainty
        options ask for a covariance.
    """

    # What it is and gives, and what it needs
    info: ClassVar[FitterInfo]

    # The titles of the options of every fitter; each adds its own
    config_titles = dict(
        seed='Random seed',
        uncertainty='Uncertainty',
        merit='Merit')

    def __init__(
            self,
            seed: int,
            uncertainty: UncertaintyOptions | None,
            merit: MeritChoice = 'chi2'
    ):
        check_options(Fitter.__init__, locals())
        if (merit == 'aicp' and uncertainty is not None
                and uncertainty.covariance()):
            raise ValueError(
                "the AICp is not a likelihood: the solutions of a fit of "
                "merit 'aicp' have no covariance; give uncertainty "
                "covariance false")
        self._seed = seed
        # None: each fit takes its default, see _fit_uncertainty
        self._uncertainty = uncertainty
        self._merit = merit

    def seed(self) -> int:
        """Return the seed of the random numbers."""
        return self._seed

    def merit(self) -> str:
        """Return what the fitter minimises (see FitProblem.cost)."""
        return self._merit

    def uncertainty(self) -> UncertaintyOptions | None:
        """
        Return the options of the uncertainty, if given; None if each
        fit takes its default (see fit).
        """
        return self._uncertainty

    def with_seed(self, seed: int) -> Self:
        """
        Return a copy of it with another seed of its random numbers
        (e.g. the refits of a bootstrap, each of its own;
        see run_bootstrap).
        """
        fitter = copy.copy(self)
        fitter._seed = seed
        return fitter

    def without_uncertainty(self) -> Self:
        """
        Return a copy of it that works out no uncertainty of its
        solutions (e.g. the refits of a bootstrap, whose spread is their
        uncertainty; see run_bootstrap).
        """
        fitter = copy.copy(self)
        fitter._uncertainty = _NO_UNCERTAINTY
        return fitter

    def dump_common(self) -> dict[str, Any]:
        """Return the options of all fitters, for dump."""
        info: dict[str, Any] = dict(seed=self._seed)
        if self._uncertainty is not None:
            info['uncertainty'] = self._uncertainty.dump()
        return info

    def fit_param_class(self) -> FitParamClass:
        """
        Return the class of the options of its free elements: that of
        its kind (see FitterInfo.fit_param_class).
        """
        return self.info.fit_param_class

    @abc.abstractmethod
    def libraries(self) -> tuple[str, ...]:
        """Return the libraries (distribution names) the fitter uses."""

    def load_fit_params(self, params: ParamSpace) -> dict[str, FitParam]:
        """
        Read the free elements into the options of the fitter
        (see FitParam.of), with its default tuning (see _tuning).

        Parameters
        ----------
        params : ParamSpace
            The parameters.

        Returns
        -------
        dict
            The options of each free element, in order.

        Raises
        ------
        InputError
            If the properties of elements are invalid for the fitter: of
            each, at its key (see raise_all).
        ValueError
            If the elements are fewer than it fits
            (see FitterInfo.min_free).
        """
        cls = self.fit_param_class()
        defaults = self._tuning()
        keys = params.free_keys()
        fit_params = {}
        # One for each key: the elements of a vector share theirs
        problems: dict[str, InputError] = {}
        for name, element in params.free_elements().items():
            try:
                with config_path(keys[name]):
                    fit_params[name] = cls.of(element, defaults)
            except InputError as e:
                problems.setdefault(keys[name], e)
        raise_all(
            list(problems.values()),
            "free elements that the fitter cannot take")
        if fit_params and len(fit_params) < self.info.min_free:
            raise ValueError(
                f"the fitter {self.type()!r} needs at least "
                f"{self.info.min_free} free elements; {len(fit_params)} "
                f"are free")
        return fit_params

    def _tuning(self) -> dict[str, Any]:
        """
        Return the default tuning of the free elements, by the name of
        the property (e.g. {'sigma': 5}; see FreeElement): none by
        default.
        """
        return {}

    def work(self, fit_params: Mapping[str, FitParam]) -> FitWork | None:
        """
        Return how many models a fit of free elements evaluates (without
        those of its uncertainty), as far as its options tell.

        Parameters
        ----------
        fit_params : Mapping of str to FitParam
            The options of each free element (see check).

        Returns
        -------
        FitWork or None
            Its work; None if its options do not tell (e.g. of nested
            sampling).
        """
        return None

    def fit(
            self,
            objective: Objective,
            params: ParamSpace,
            observers: Sequence[ProgressObserver] = (),
            control: StopControl | None = None,
            log: EvaluationLog | None = None,
            pool: WorkerPool | None = None
    ) -> FitResult:
        """
        Fit the data of an objective.

        A fit asked to stop (see StopControl) ends with what the fitter
        has: the best point so far (of an MCMC sampler, also its chain
        so far), and success false, without the covariance of its
        solutions (nor those of a fit asked to stop as it computes
        them). A fit with a log of its evaluations can resume from it
        (see EvaluationLog).

        Parameters
        ----------
        objective : Objective
            The objective.
        params : ParamSpace
            The parameters of its models.
        observers : Sequence of ProgressObserver, optional
            Who receives the progress of the fit as it runs
            (see FitProgress).
        control : StopControl, optional
            The control of the fit, to stop it.
        log : EvaluationLog, optional
            The log of the evaluations: a new one, or that of a fit to
            resume (with the same objective, parameters and fitter).
        pool : WorkerPool, optional
            Workers of copies of the objective (e.g. one per GPU) that
            evaluate the batches of points of the fitter at once
            (e.g. the members of a generation of CMA-ES, the walkers of
            emcee, or the steps of a Jacobian); the result is that of
            the fit without them, to the rounding of the devices.

        Returns
        -------
        FitResult
            The result.

        Raises
        ------
        ValueError
            If the fitter cannot fit the parameters (see check: e.g. too
            few free elements or walkers, or values of free elements
            outside the valid ranges of their parameters).
        ValueError
            If no parameter is free, the parameter space lacks
            parameters of the objective, or the pool is of another
            objective.
        EvaluationError
            If the parameters cannot be evaluated, or the model or a
            solve fails, at the start of a least-squares fitter, or
            anywhere for MINPACK ('lm', 'leastsq'); the other fitters,
            and least squares past their start, take such points as ones
            they cannot evaluate.
        RuntimeError
            If the fitter finds no point with a finite chi-square.
        Stopped
            If the fit was stopped before any point with a finite
            chi-square.
        """
        fit_params = self.check(params, objective.likelihoods())
        if not fit_params:
            raise ValueError("no parameter is free")
        if pool is not None and pool.size() > 1 and not self.info.batches:
            _log.warning(
                "the fitter %s evaluates one point at a time: %d of its %d "
                "workers will wait", self.type(), pool.size() - 1,
                pool.size())
        uncertainty = self._fit_uncertainty(objective.gives_residuals())
        problem = FitProblem(
            objective, params, [p.prior() for p in fit_params.values()],
            observers, control=control, log=log, pool=pool,
            merit=self._merit, work=self.work(fit_params))
        try:
            return self._fit(problem, params, fit_params, uncertainty)
        finally:
            problem.close()

    def check(
            self, params: ParamSpace, likelihoods: Likelihoods
    ) -> dict[str, FitParam]:
        """
        Check that it can fit the parameters of the observations of a
        group under their likelihoods, as far as their descriptions tell
        (without devices): the rules that a fit checks at its start
        (see fit), which the setup checks too when it describes and
        loads a fit (see gbkfit.setup).

        Parameters
        ----------
        params : ParamSpace
            The parameters.
        likelihoods : Likelihoods
            The likelihoods of the observations with data, which a fit
            compares with their models.

        Returns
        -------
        dict
            The options of each free element (see load_fit_params).

        Raises
        ------
        ValueError
            If the properties of an element or a joint prior are invalid
            for it (see load_fit_params and joint_prior_residuals), it
            needs residuals that an observation does not give
            (see Likelihood.gives_residuals), it may try values outside
            the valid ranges of the parameters, the solves need another
            merit (see Solve.merit), or its uncertainty asks for a
            covariance without residuals.
        """
        with config_path('params', 'properties'):
            fit_params = self.load_fit_params(params)
        with config_path('params'):
            joint_prior_residuals(params)
        # Of the observations with data: the others are not fitted
        without = [
            likelihoods.group().observation_label(i)
            for i, likelihood in likelihoods.items()
            if not likelihood.gives_residuals()]
        # Each rule at the options it is about, as describe and load
        # report it
        with config_path('fitter'):
            if 'residuals' in self.info.needs and without:
                raise ValueError(
                    f"the likelihood of observation {without[0]} is a "
                    f"function of the log-likelihood, which has no residuals "
                    f"(e.g. for least squares); give the residuals instead "
                    f"(form 'residuals'), or use another fitter")
        with config_path('params', 'properties'):
            _check_valid_ranges(params, fit_params)
        with config_path('fitter'):
            self._check_merit(params)
            self._fit_uncertainty(not without)
        return fit_params

    def _check_merit(self, params: ParamSpace) -> None:
        """
        Raise ValueError unless it minimises the merit that the solves
        of the parameters need (see Solve.merit), if any.
        """
        needs = {
            name: solve.merit() for name, solve in params.solves().items()
            if solve.merit() not in (None, self._merit)}
        if needs:
            raise ValueError(
                f"the solves of {sorted(needs)} need a fit that minimises "
                f"the {sorted(set(needs.values()))[0]} (the option merit of "
                f"optimizers and grids); this fit minimises the "
                f"{self._merit}")

    def _fit_uncertainty(self, gives_residuals: bool) -> UncertaintyOptions:
        """
        Return the options of the uncertainty of a fit of an objective
        that gives residuals or not: those given, or by default a
        covariance (and Laplace samples; see UncertaintyOptions) if the
        fitter gives no posterior (whose samples give the errors), the
        merit is the chi-square and the objective gives residuals (of
        which a covariance is made), else none. Raise ValueError if
        those given ask for a covariance of an objective without
        residuals (a user likelihood of the log-likelihood), before the
        fit rather than after it.
        """
        if self._uncertainty is None:
            return (
                UncertaintyOptions()
                if 'posterior' not in self.info.gives
                and self._merit == 'chi2' and gives_residuals
                else _NO_UNCERTAINTY)
        if self._uncertainty.covariance() and not gives_residuals:
            raise ValueError(
                "a likelihood that is a function of the log-likelihood has "
                "no residuals, of which the covariance is made; give "
                "uncertainty covariance false")
        return self._uncertainty

    def _fit(
            self,
            problem: FitProblem,
            params: ParamSpace,
            fit_params: dict[str, FitParam],
            uncertainty: UncertaintyOptions
    ) -> FitResult:
        """
        Run the fitter on a problem, and make its result (see fit).
        """
        rng = np.random.default_rng(self._seed)
        start = time.perf_counter()
        try:
            run = self._run(problem, list(fit_params.values()), rng)
        except Stopped:
            run = _stopped_run(problem)
        elapsed = time.perf_counter() - start
        bounds = Bounds.of(fit_params.values())
        diagnostics = dict(run.diagnostics)
        problem.set_stage('uncertainty')
        solutions = []
        uncertainty_nevals = 0
        problems = []
        for x in run.solutions:
            if run.samples is None:
                x = in_range(
                    problem, np.asarray(x, dtype=float), bounds.lower,
                    bounds.upper)
            solution, nevals, solution_problems = self._solution(
                problem, x, bounds, rng, uncertainty)
            solutions.append(solution)
            uncertainty_nevals += nevals
            problems += solution_problems
        diagnostics['uncertainty_nevals'] = uncertainty_nevals
        diagnostics['nan_nevals'] = problem.nan_nevals()
        diagnostics['failed_nevals'] = problem.failed_nevals()
        if (run.evidence is not None
                and (profiled := _profiled(problem.objective()))):
            note = (
                f"the evidence is not one: the likelihood takes the best "
                f"values of the solved elements of {profiled} (likelihood "
                f"'profiled'), not their integral (see Solve)")
            _log.warning(note)
            diagnostics['evidence_note'] = note
        for key, message in problems:
            diagnostics.setdefault(key, []).append(message)
        posterior = None
        if run.samples is not None:
            posterior = _posterior(
                problem, run.samples, run.weights,
                tuple(solutions[0].derived), run.unused)
        problem.finish()
        return FitResult(
            fitter=self.dump(),
            params=_dump_params(params),
            versions=_versions(self.libraries()),
            solutions=tuple(solutions),
            posterior=posterior,
            evidence=run.evidence,
            nevals=problem.nevals(),
            time=elapsed,
            success=run.success,
            message=run.message,
            diagnostics=diagnostics,
            units={
                name: gbkfit.units.format_unit(unit)
                for name in [*params.pdescs(), *params.derived()]
                if (unit := params.unit(name)) is not None},
            periods=params.periods(),
            beam_pixels=tuple(
                dataset.beam_pixels()
                for dataset in problem.objective().datasets()),
            warnings=fit_warnings(
                run.success, run.message, solutions[0], posterior,
                [fit_param.value() for fit_param in fit_params.values()],
                bounds.lower, bounds.upper),
            raw=run.raw)

    @abc.abstractmethod
    def _run(
            self,
            problem: FitProblem,
            fit_params: list[FitParam],
            rng: np.random.Generator
    ) -> FitRun:
        """
        Run the fitter.

        Parameters
        ----------
        problem : FitProblem
            The problem.
        fit_params : list of FitParam
            The options of each free element, in order (of the class of
            fit_param_class).
        rng : np.random.Generator
            The random number generator, from the seed (fitters whose
            library takes a seed draw it from rng).

        Returns
        -------
        FitRun
            What the run gives.
        """

    def _solution(
            self,
            problem: FitProblem,
            x: np.ndarray,
            bounds: Bounds,
            rng: np.random.Generator,
            uncertainty: UncertaintyOptions
    ) -> tuple[FitSolution, int, list[tuple[str, str]]]:
        """
        Evaluate a solution and its uncertainty (of the given options);
        return it, the number of model evaluations it took, and its
        problems, as the keys of the diagnostics of the result and the
        messages: why its uncertainty is missing ('uncertainty_errors':
        the parameters cannot be evaluated at a step of its Jacobian, or
        the fit was asked to stop), or its derived values
        ('derived_errors': an expression fails there).
        """
        objective = problem.objective()
        params = problem.params()
        x = np.asarray(x, dtype=float)
        evaluation = objective.evaluate(params.evaluate(x))
        statistics = objective.statistics(evaluation, problem.ndim())
        # With the values of the solved elements there
        values = params.evaluate(x, evaluation.solved)
        problems = []
        try:
            derived = problem.derived_elements(values)
        except ParamEvaluationError as e:
            derived = {}
            problems.append(('derived_errors', f"no derived values: {e}"))
        nevals = 1
        log_prior = (
            None if problem.priors() is None else problem.log_prior(x))
        cov = laplace = None
        options = uncertainty
        if options.covariance():
            try:
                cov, cov_nevals = covariance(
                    problem, x, bounds.lower, bounds.upper, bounds.scales,
                    options, statistics.reduced_chi2, tuple(derived))
                nevals += cov_nevals
            except EvaluationError as e:
                problems.append(('uncertainty_errors', f"no covariance: {e}"))
            except Stopped:
                problems.append((
                    'uncertainty_errors',
                    "no covariance: the fit was asked to stop"))
        if (cov is not None and cov.unconstrained
                and options.laplace_samples() > 0):
            problems.append((
                'uncertainty_errors',
                f"no Laplace samples: the data do not constrain "
                f"{list(cov.unconstrained)} (infinite errors)"))
        elif cov is not None and options.laplace_samples() > 0:
            laplace = laplace_posterior(
                problem, x, cov, options.laplace_samples(), rng,
                tuple(derived))
        return FitSolution(
            free=dict(zip(problem.names(), x.tolist())),
            values=values,
            elements=params.element_values(values),
            derived=derived,
            chi2=evaluation.merits.chi2,
            nresiduals=objective.nresiduals(),
            nfitted=statistics.nfitted,
            dof=statistics.dof,
            reduced_chi2=statistics.reduced_chi2,
            log_likelihood=evaluation.merits.log_likelihood,
            log_prior=log_prior,
            aic=statistics.aic,
            bic=statistics.bic,
            aicp=statistics.aicp,
            covariance=cov,
            laplace=laplace), nevals, problems


_NO_UNCERTAINTY = UncertaintyOptions(covariance=False, laplace_samples=0)


def _profiled(objective: Objective) -> list[str]:
    """
    Return the parameters whose solved elements the log-likelihood takes
    at their best values (likelihood 'profiled'; see Solve).
    """
    # Element names are 'name' or 'name[i]', see element_name
    return sorted({
        name.split('[')[0] for name, solve in objective.solves().items()
        if solve.likelihood() == 'profiled'})


def _stopped_run(problem: FitProblem) -> FitRun:
    """
    Return the run of a fitter that was asked to stop: the best point so
    far.

    Raises
    ------
    Stopped
        If it had no point with a finite chi-square.
    """
    best = problem.best()
    if best is None:
        raise Stopped(
            "the fit was stopped before any point with a finite chi-square")
    return FitRun(
        solutions=[best[0]], success=False,
        message='stopped before the fitter finished: the best point so far')


def _check_valid_ranges(
        params: ParamSpace, fit_params: dict[str, FitParam]
) -> None:
    """
    Raise InputError if the fitter may try values of free elements
    beyond the valid ranges of their parameters, where the models are
    not defined: of each such bound, at its option. An end that its
    range leaves out (e.g. 0 of a scale length) can be a bound: the fit
    evaluates no model there (see FitProblem).
    """
    ranges = params.free_valid_ranges()
    keys = params.free_keys()
    # One for each bound of a key: the elements of a vector share theirs
    problems: dict[tuple[str, str], InputError] = {}
    for name, fit_param in fit_params.items():
        if (valid := ranges.get(name)) is None:
            continue
        low, high = fit_param.minimum(), fit_param.maximum()
        for option, bound, beyond in (
                ('min', low, low < valid.min),
                ('max', high, high > valid.max)):
            if beyond:
                problems[keys[name], option] = InputError(
                    f"option '{option}' ({bound:g}) is outside the valid "
                    f"range {valid}", [keys[name], option])
    raise_all(list(problems.values()), "bounds outside the valid ranges")


class Bounds(NamedTuple):
    """The bounds and the typical scales of free values, as arrays."""
    lower: np.ndarray
    upper: np.ndarray
    scales: np.ndarray

    @classmethod
    def of(cls, params: Iterable[FitParam]) -> Self:
        """Return those of free elements."""
        params = list(params)
        return cls(
            np.array([p.minimum() for p in params]),
            np.array([p.maximum() for p in params]),
            np.array([p.scale() for p in params]))


def _posterior(
        problem: FitProblem,
        samples: np.ndarray,
        weights: np.ndarray | None,
        derived: Sequence[str],
        unused: np.ndarray | None = None
) -> Posterior:
    """
    Return the posterior of all elements and of the given elements of
    the derived values (see sample_values), from samples of the free,
    with NaN in the free elements a sample does not use (see FitRun).
    The samples of no weight and those where the parameters cannot be
    evaluated (which have no likelihood) are left out.
    """
    params = problem.params()
    names = tuple(params.kinds()) + tuple(derived)
    columns = np.array([names.index(name) for name in problem.names()])
    rows = []
    kept = []
    for i, x in enumerate(samples):
        if weights is not None and weights[i] == 0:
            continue
        try:
            row = sample_values(problem, x, derived)
        except ParamEvaluationError:
            continue
        if unused is not None:
            row[columns[unused[i]]] = np.nan
        rows.append(row)
        kept.append(i)
    return Posterior(
        names=names, samples=np.array(rows).reshape(-1, len(names)),
        weights=None if weights is None else weights[kept],
        approximate=False, periods=params.periods())


def _dump_params(params: ParamSpace) -> dict[str, Any] | None:
    """
    Return the configuration of the parameters, if it can be dumped.
    """
    try:
        return params.dump()
    except TypeError:
        return None


def _versions(libraries: tuple[str, ...]) -> dict[str, str]:
    """Return the versions of gbkfit, numpy, scipy and the libraries."""
    versions = {}
    for name in ('gbkfit', 'numpy', 'scipy', *libraries):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'unknown'
    return versions


fitter_parser = TypedParser(Fitter, family='fitter', family_title='Fitter')
