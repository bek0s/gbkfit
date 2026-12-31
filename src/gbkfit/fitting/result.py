"""
The result of a fit: what was run, the best fit and its uncertainty, the
other solutions, the posterior and the evidence (when the fitter gives
them), and the cost.
"""

import dataclasses
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import scipy.stats
from astropy.table import Table

from gbkfit.outputs import Run, RunWriter
from gbkfit.params import ParamValues


__all__ = [
    'Bootstrap',
    'Covariance',
    'Evidence',
    'FitResult',
    'FitSolution',
    'FitWarning',
    'Posterior',
    'periodic_quantiles',
    'weighted_quantiles'
]


# The percentiles of the summaries of samples: the median and a 68%
# interval
_PERCENTILES = (0.16, 0.5, 0.84)


def weighted_quantiles(
        samples: np.ndarray,
        q: npt.ArrayLike,
        weights: np.ndarray | None = None
) -> np.ndarray:
    """
    Return quantiles of weighted samples, along the first axis, of the
    values that are not NaN in each column (e.g. a row of a table that a
    sample does not use): those of the weighted CDF that puts the k-th
    of n sorted samples at the weight of the k - 1 before it, over that
    of the n - 1 first (as dynesty); with equal weights, those of
    np.quantile.

    Parameters
    ----------
    samples : np.ndarray
        The samples, one per row.
    q : ArrayLike
        The quantiles, in [0, 1].
    weights : np.ndarray, optional
        The weight of each sample (by default, equal).

    Returns
    -------
    np.ndarray
        The quantiles of each column: shape (len(q), ncolumns); nan for
        a column without values (e.g. of a table without rows: Laplace
        samples that all fell outside the bounds).

    References
    ----------
    Speagle, J. S. 2020, MNRAS, 493, 3132 (dynesty)
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    elif samples.ndim > 2:
        samples = samples.reshape(len(samples), -1)
    if weights is None:
        weights = np.ones(len(samples))
    result = np.full((len(q), samples.shape[1]), np.nan)
    for j in range(samples.shape[1]):
        kept = ~np.isnan(samples[:, j])
        if not np.any(kept):
            continue
        order = np.argsort(samples[kept, j])
        values = samples[kept, j][order]
        cdf = np.cumsum(weights[kept][order])[:-1]
        if len(cdf) == 0:
            result[:, j] = values[0]
            continue
        result[:, j] = np.interp(q, np.append(0, cdf / cdf[-1]), values)
    return result


def periodic_quantiles(
        samples: np.ndarray,
        q: npt.ArrayLike,
        period: float,
        weights: np.ndarray | None = None
) -> np.ndarray:
    """
    Return quantiles of weighted samples of one periodic value (e.g. an
    azimuth; see weighted_quantiles): of the samples unwrapped from the
    largest gap between them on the circle, so that a posterior across
    the ends of a period (e.g. near 0 and 360 degrees) is one interval,
    not one over the whole circle.

    Parameters
    ----------
    samples : np.ndarray
        The samples (1d), NaN where they have no value.
    q : ArrayLike
        The quantiles, in [0, 1].
    period : float
        The period of the value.
    weights : np.ndarray, optional
        The weight of each sample (by default, equal).

    Returns
    -------
    np.ndarray
        The quantiles: from the end of the largest gap on, so within a
        period of each other (they may leave the range of the samples by
        up to a period, e.g. 359 to 361).
    """
    samples = np.asarray(samples, dtype=float)
    values = samples[~np.isnan(samples)]
    if len(values) == 0:
        return np.full(len(np.atleast_1d(q)), np.nan)
    phases = np.sort(np.mod(values, period))
    gaps = np.diff(np.append(phases, phases[0] + period))
    start = phases[(np.argmax(gaps) + 1) % len(phases)]
    unwrapped = start + np.mod(samples - start, period)
    return weighted_quantiles(unwrapped, q, weights)[:, 0]


@dataclasses.dataclass(frozen=True)
class Covariance:
    """
    The covariance of the free elements at a solution, from the Jacobian
    of the residuals: (J^T J)^-1, by an SVD pseudo-inverse, for the
    noise of the beams of the data, which the pixels of each share
    (see uncertainty.covariance).

    Attributes
    ----------
    names : tuple of str
        The free elements, in order.
    matrix : np.ndarray
        The covariance matrix, in the directions that the data constrain
        (see rank).
    std : dict
        The standard error of each free element: infinite for those in
        the directions that the data do not constrain
        (see unconstrained).
    element_std : dict
        The standard error of every element (propagated to the tied
        elements; 0 for the fixed ones, infinite for those that change
        in the directions that the data do not constrain).
    derived_std : dict
        The standard error of each element of the derived values
        (see FitSolution.derived), propagated as those of the tied
        elements (the delta method; infinite as theirs); NaN where they
        cannot be evaluated at a step.
    rank : int
        The rank of the Jacobian. Below the number of free elements,
        some directions are not constrained (see unconstrained).
    unconstrained : tuple of str
        The free elements in the directions that the data do not
        constrain (more than a tenth of a unit vector of such a
        direction, in the free values scaled by the Jacobian): their
        errors are infinite.
    at_bounds : tuple of str
        The free elements at a bound (within their error, a
        finite-difference step and 1/1000 of the width of the bounds):
        their errors assume the bound is not there.
    scaled : bool
        Whether the matrix is scaled by the reduced chi-square.
    raw_std : dict
        The standard error of each free element if each pixel were
        independent and the errors of the data right: std, without its
        beams and its reduced chi-square (none, of a result of an older
        version, whose std are these).
    improvable : float
        The fraction of the chi-square that a linear (Gauss-Newton) step
        from the solution, off the bounds that hold it, would remove:
        about 0 at a minimum (NaN if not known, of a result of an older
        version).
    """
    names: tuple[str, ...]
    matrix: np.ndarray
    std: dict[str, float]
    element_std: dict[str, float]
    derived_std: dict[str, float]
    rank: int
    unconstrained: tuple[str, ...]
    at_bounds: tuple[str, ...]
    scaled: bool
    raw_std: dict[str, float] = dataclasses.field(default_factory=dict)
    improvable: float = math.nan

    @property
    def correlation(self) -> np.ndarray:
        """
        The correlation matrix (NaN for the free elements of infinite
        errors).
        """
        std = np.array([self.std[name] for name in self.names])
        with np.errstate(divide='ignore', invalid='ignore'):
            correlation = self.matrix / np.outer(std, std)
        correlation[~np.isfinite(std)] = np.nan
        correlation[:, ~np.isfinite(std)] = np.nan
        return correlation

    def table(self) -> Table:
        """
        Return the matrix as a table: a row of each free element, named
        in the column 'name', and a column of each.
        """
        return Table(
            [list(self.names), *self.matrix.T], names=['name', *self.names])


@dataclasses.dataclass(frozen=True)
class Posterior:
    """
    Samples of the posterior of all the elements of the parameters, and
    of the derived values.

    Attributes
    ----------
    names : tuple of str
        The elements (all of them: free, tied and fixed), in order, then
        those of the derived values (see FitSolution.derived), which are
        NaN in the samples where they cannot be evaluated.
    samples : np.ndarray
        The samples, one per row.
    weights : np.ndarray or None
        The weight of each sample (nested samplers), or None for equal
        weights.
    approximate : bool
        Whether it is the Gaussian (Laplace) approximation at a
        solution, from its covariance.
    periods : dict
        The period of each periodic element (e.g. 360 for an azimuth in
        degrees; see ParamSpace.period), by name.
    """
    names: tuple[str, ...]
    samples: np.ndarray
    weights: np.ndarray | None
    approximate: bool
    periods: dict[str, float] = dataclasses.field(default_factory=dict)

    def quantiles(self, q: Sequence[float]) -> dict[str, np.ndarray]:
        """
        Return quantiles of each element: of the periodic ones, on the
        circle (see periodic_quantiles).

        Parameters
        ----------
        q : Sequence of float
            The quantiles, in [0, 1].

        Returns
        -------
        dict
            The quantiles of each element.
        """
        return _quantiles(
            self.names, self.samples, q, self.periods, self.weights)

    def summary(self) -> dict[str, tuple[float, float, float]]:
        """
        Return the 16th, 50th and 84th percentiles of each element (the
        median and a 68% interval).
        """
        return _summary(self.quantiles(_PERCENTILES))

    def table(self) -> Table:
        """
        Return the samples as a table: a column of each element, and of
        the weights, if any ('weight').
        """
        table = _samples_table(self.names, self.samples)
        if self.weights is not None:
            table['weight'] = self.weights
        return table


@dataclasses.dataclass(frozen=True)
class Bootstrap:
    """
    The bootstrap of a solution (see run_bootstrap): the best fits of
    refits of data made of its model plus its residuals redrawn, which
    scatter as the best fit does over data with other noise of the same
    kind.

    Attributes
    ----------
    names : tuple of str
        The elements (all of them: free, tied and fixed), in order, then
        those of the derived values (see FitSolution.derived), which are
        NaN in the samples where they cannot be evaluated.
    samples : np.ndarray
        The best fit of each refit that found one, one per row.
    converged : np.ndarray
        Whether the fitter of each of those refits reports success
        (bool, one per row); those it does not (e.g. stopped by its
        budget of evaluations) are kept, see run_bootstrap.
    failures : tuple of str
        Why each of the other refits failed.
    options : dict
        The configuration of the bootstrap (see BootstrapOptions).
    periods : dict
        The period of each periodic element (see Posterior), by name.
    """
    names: tuple[str, ...]
    samples: np.ndarray
    converged: np.ndarray
    failures: tuple[str, ...]
    options: dict[str, Any]
    periods: dict[str, float] = dataclasses.field(default_factory=dict)

    def std(self) -> dict[str, float]:
        """
        Return the standard deviation of each element over the refits
        that have it (e.g. not a derived value that cannot be evaluated
        in one), NaN with fewer than two: of the periodic ones, the
        circular one (see scipy.stats.circstd; refits at 1 and 359
        degrees are 2 apart).
        """
        def std(name: str, values: np.ndarray) -> float:
            values = values[~np.isnan(values)]
            if len(values) < 2:
                return np.nan
            if name in self.periods:
                return float(scipy.stats.circstd(
                    values, high=self.periods[name], low=0))
            return float(np.std(values, ddof=1))
        return {
            name: std(name, self.samples[:, i])
            for i, name in enumerate(self.names)}

    def summary(self) -> dict[str, tuple[float, float, float]]:
        """
        Return the 16th, 50th and 84th percentiles of each element over
        the refits (the median and a 68% interval): of the periodic
        ones, on the circle (see periodic_quantiles).
        """
        return _summary(_quantiles(
            self.names, self.samples, _PERCENTILES, self.periods))

    def info(self) -> dict[str, Any]:
        """
        Return its summary, for result.json: the number of refits that
        found a best fit, of those whose fitter did not report success,
        and of those that failed, why those failed, and the standard
        deviation and the percentiles of each element (see std and
        summary).
        """
        return dict(
            nsamples=len(self.samples),
            nunconverged=int(np.count_nonzero(~self.converged)),
            nfailed=len(self.failures), failures=list(self.failures),
            std=self.std(), quantiles=self.summary(), options=self.options)

    def table(self) -> Table:
        """
        Return the samples as a table: a column of each element, and one
        of whether each refit converged.
        """
        table = _samples_table(self.names, self.samples)
        table['converged'] = self.converged
        return table


@dataclasses.dataclass(frozen=True)
class Evidence:
    """
    The Bayesian evidence (marginal likelihood) of nested samplers.

    Attributes
    ----------
    log_z : float
        Its logarithm (of the likelihood without its normalisation;
        see Objective.log_likelihood).
    log_z_error : float or None
        The error of log_z, if the sampler gives one.
    """
    log_z: float
    log_z_error: float | None


@dataclasses.dataclass(frozen=True)
class FitSolution:
    """
    A solution of a fit: the parameters, the goodness of fit and the
    uncertainty there.

    Attributes
    ----------
    free : dict
        The value of each free element.
    values : ParamValues
        The values of all parameters (to evaluate the models).
    elements : dict
        The value of every element.
    derived : dict
        The value of each element of each derived value
        (see ParamSpace.derived_elements); none if they cannot be
        evaluated there (see the diagnostics 'derived_errors' of
        FitResult).
    chi2 : float
        The chi-square.
    nresiduals : int
        The number of residuals that count (not masked).
    nfitted : float
        The number of fitted quantities (see FitStatistics).
    dof : float
        The degrees of freedom (see FitStatistics).
    reduced_chi2 : float
        The reduced chi-square of the data (see FitStatistics).
    log_likelihood : float
        The log-likelihood (-chi2 / 2, unless the objective has nuisance
        parameters; see Objective.log_likelihood).
    log_prior : float or None
        The log of the prior density, if the fit has priors.
    aic : float
        The Akaike information criterion (see FitStatistics).
    bic : float
        The Bayesian information criterion (see FitStatistics).
    aicp : float
        The AICp, with the free elements counted (see FitStatistics).
    covariance : Covariance or None
        The covariance, or None if disabled, if the parameters cannot be
        evaluated at a step of its Jacobian, or if the fit was asked to
        stop (see the diagnostics 'uncertainty_errors' of FitResult).
    laplace : Posterior or None
        The Gaussian approximation of the posterior from the covariance
        (approximate), or None if disabled, there is no covariance, or
        it has directions that the data do not constrain (see the
        diagnostics 'uncertainty_errors' of FitResult).
    """
    free: dict[str, float]
    values: ParamValues
    elements: dict[str, float]
    derived: dict[str, float]
    chi2: float
    nresiduals: int
    nfitted: float
    dof: float
    reduced_chi2: float
    log_likelihood: float
    log_prior: float | None
    aic: float
    bic: float
    aicp: float
    covariance: Covariance | None
    laplace: Posterior | None


class FitWarning(NamedTuple):
    """
    Something wrong with the result of a fit that ended: e.g. a fit that
    did not converge, or that stopped at a bound.

    Attributes
    ----------
    kind : str
        What it is: 'no_light' (no light of a model falls on its
        observation at the best solution), 'not_converged',
        'not_minimum', 'unconstrained' or 'limits' (see fit_warnings),
        'light_cut' (an option of a galaxy cuts its light at the best
        solution), or 'unsolved' (stars of a galaxy have no solution of
        the Jeans equations there).
    message : str
        What is wrong, in a line.
    elements : tuple of str
        The free elements that it is about, if of some.
    """
    kind: str
    message: str
    elements: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class FitResult:
    """
    The result of a fit.

    Attributes
    ----------
    fitter : dict
        The configuration of the fitter (with its seed).
    params : dict or None
        The configuration of the parameters (None if it cannot be
        dumped, e.g. a transforms function not defined in a file).
    versions : dict
        The versions of gbkfit, numpy, scipy and the libraries of the
        fitter.
    solutions : tuple of FitSolution
        The solutions, best first.
    posterior : Posterior or None
        The posterior samples of a sampler.
    evidence : Evidence or None
        The evidence of a nested sampler.
    nevals : int
        The number of model evaluations of the fitter.
    time : float
        The time of the fit, in seconds.
    success : bool
        Whether the fitter reports success.
    message : str
        The message of the fitter.
    diagnostics : dict
        Numbers that tell how well the fitter worked (e.g. the
        acceptance fraction of an MCMC sampler).
    bootstrap : Bootstrap or None
        The bootstrap of the best solution, if run (see run_bootstrap).
    units : dict
        The units of the values of the parameters and the derived values
        that have one, by name (astropy unit strings;
        see ParamSpace.unit).
    periods : dict
        The period of each periodic element (see ParamSpace.periods), by
        name.
    beam_pixels : tuple of (float or None)
        Of the data of each observation with data, how many pixels a
        beam covers, if the fit counts them as independent
        (see Dataset.beam_pixels): the errors of the posterior are then
        about its square root too small. Those of the covariance count
        it, and the bootstrap in blocks has no such bias
        (see BootstrapBlocks).
    warnings : tuple of FitWarning
        What is wrong with it, though the fit ended, the worst first.
    raw : object
        The result object of the fitter's library, for experts (not
        dumped).
    """
    fitter: dict[str, Any]
    params: dict[str, Any] | None
    versions: dict[str, str]
    solutions: tuple[FitSolution, ...]
    posterior: Posterior | None
    evidence: Evidence | None
    nevals: int
    time: float
    success: bool
    message: str
    diagnostics: dict[str, Any]
    bootstrap: Bootstrap | None = None
    units: dict[str, str] = dataclasses.field(default_factory=dict)
    periods: dict[str, float] = dataclasses.field(default_factory=dict)
    beam_pixels: tuple[float | None, ...] = ()
    warnings: tuple[FitWarning, ...] = ()
    raw: object = dataclasses.field(default=None, repr=False)

    @classmethod
    def read(cls, run: Run, folder: str = 'fit') -> FitResult:
        """
        Read a result from the products of a run (see write).

        The numbers that are not finite, which result.json gives as
        null, are NaN, but the standard errors of the covariance (std
        and element_std), which are infinite. The result object of the
        fitter's library (raw) is not read.

        Parameters
        ----------
        run : Run
            The run (see gbkfit.outputs.open).
        folder : str, optional
            The folder of the products in the run.

        Returns
        -------
        FitResult
            The result.

        Raises
        ------
        LookupError
            If the run has no result in the folder.
        """
        info = _read(run, f'{folder}/result.json')
        if info is None:
            raise LookupError(
                f"run {run.path} has no fit result in {folder!r}")
        periods = info['periods']
        posterior = _read(run, f'{folder}/posterior.ecsv')
        bootstrap = _read(run, f'{folder}/bootstrap.ecsv')
        return cls(
            fitter=info['fitter'],
            params=info['params'],
            versions=info['versions'],
            solutions=tuple(
                _read_solution(run, f'{folder}/solutions/{i}', x, periods)
                for i, x in enumerate(info['solutions'])),
            posterior=None if posterior is None
            else _read_posterior(posterior, False, periods),
            evidence=None if info['evidence'] is None
            else Evidence(**info['evidence']),
            nevals=info['nevals'],
            time=info['time'],
            success=info['success'],
            message=info['message'],
            diagnostics=info['diagnostics'],
            bootstrap=None if bootstrap is None
            else _read_bootstrap(bootstrap, info['bootstrap'], periods),
            units=info['units'],
            periods=periods,
            # (not in the results of versions before them)
            beam_pixels=tuple(info.get('beam_pixels', ())),
            warnings=tuple(
                FitWarning(x['kind'], x['message'], tuple(x['elements']))
                for x in info.get('warnings', ())))

    def best(self) -> FitSolution:
        """Return the best solution."""
        return self.solutions[0]

    def summary(self) -> str:
        """
        Return a summary for humans: the best fit and its errors (of the
        covariance, the samples and the bootstrap, those there are), of
        the free elements and the derived values, and its warnings.
        """
        best = self.best()
        lines = [
            f"fitter: {self.fitter.get('type')}; success: {self.success} "
            f"({self.message})",
            f"model evaluations: {self.nevals}; time: {self.time:.1f} s",
            f"chi2: {best.chi2:.6g}; dof: {best.dof:.6g}; reduced chi2: "
            f"{best.reduced_chi2:.6g}; AICp: {best.aicp:.6g}"]
        if self.evidence is not None:
            lines.append(f"log Z: {self.evidence.log_z:.6g}")
        # The percentiles of the samples there are
        columns, labels = [], []
        for label, samples in (
                ('posterior', self.posterior),
                ('laplace', None if self.posterior else best.laplace),
                ('bootstrap', self.bootstrap)):
            if samples is not None:
                columns.append(samples.summary())
                labels.append(label)
        std = (
            best.covariance.element_std | best.covariance.derived_std
            if best.covariance else None)
        lines.append(
            f"{'name':<16} {'best':>12} "
            + ('' if std is None else f"{'std':>12} ")
            + ' '.join(f"{label + ' 16/50/84':>38}" for label in labels)
            + "  unit")
        for name, value in (_free_elements(best) | best.derived).items():
            q_texts = [
                f"{q[0]:>12.6g} {q[1]:>12.6g} {q[2]:>12.6g}"
                if (q := column.get(name)) is not None else ' ' * 38
                for column in columns]
            lines.append((
                f"{name:<16} {value:>12.6g} "
                + ('' if std is None
                   else f"{std.get(name, math.nan):>12.6g} ")
                + ' '.join(q_texts) + '  ' + self._unit(name)).rstrip())
        lines += [f"warning: {x.message}" for x in self.warnings]
        if pixels := max((n for n in self.beam_pixels if n), default=None):
            lines.append(
                f"the errors std count a beam of {pixels:.3g} pixels"
                if self.posterior is None else
                f"the errors of the posterior count each pixel as "
                f"independent, but a beam covers {pixels:.3g}: about "
                f"{math.sqrt(pixels):.2g} times too small")
        return '\n'.join(lines)

    def _unit(self, name: str) -> str:
        """
        Return the unit of an element or a derived value by name
        (e.g. 'vpt_vt[3]'), or '' if it has none.
        """
        return self.units.get(name.split('[', 1)[0], '')

    def info(self) -> dict[str, Any]:
        """
        Return its summary (without the arrays): what was run, the
        units and the periods, the warnings, the solutions, the
        summaries of the posterior and of the bootstrap, and the
        evidence.
        """
        return dict(
            fitter=self.fitter, params=self.params, units=self.units,
            periods=self.periods, beam_pixels=list(self.beam_pixels),
            versions=self.versions,
            nevals=self.nevals, time=self.time, success=self.success,
            message=self.message,
            warnings=[
                dict(x._asdict(), elements=list(x.elements))
                for x in self.warnings],
            diagnostics=self.diagnostics,
            evidence=None if self.evidence is None
            else dataclasses.asdict(self.evidence),
            posterior=None if self.posterior is None
            else self.posterior.summary(),
            solutions=[_solution_summary(s) for s in self.solutions],
            bootstrap=None if self.bootstrap is None
            else self.bootstrap.info())

    def write(self, run: RunWriter, folder: str = 'fit') -> None:
        """
        Write the result as products of a run (see gbkfit.outputs), in a
        folder: its summary (result.json, kind 'fit_result'; see info),
        the covariance matrix and the Laplace samples of each solution i
        (solutions/<i>/covariance.ecsv and laplace.ecsv, kinds
        'covariance' and 'laplace', id 'solution'), the posterior
        samples, with their weights if any (posterior.ecsv,
        'posterior'), and the samples of the bootstrap, if run
        (bootstrap.ecsv, 'bootstrap'). The tables have a column of each
        element (see Posterior.table, Covariance.table and
        Bootstrap.table); those of samples have its unit, if any
        (see units).

        Parameters
        ----------
        run : RunWriter
            The run.
        folder : str, optional
            The folder of the products in the run.
        """
        run.write(f'{folder}/result.json', 'fit_result', self.info())
        for i, solution in enumerate(self.solutions):
            if solution.covariance is not None:
                run.write(
                    f'{folder}/solutions/{i}/covariance.ecsv', 'covariance',
                    solution.covariance.table(), solution=str(i))
            if solution.laplace is not None:
                run.write(
                    f'{folder}/solutions/{i}/laplace.ecsv', 'laplace',
                    self._with_units(solution.laplace.table()),
                    solution=str(i))
        if self.posterior is not None:
            run.write(
                f'{folder}/posterior.ecsv', 'posterior',
                self._with_units(self.posterior.table()))
        if self.bootstrap is not None:
            run.write(
                f'{folder}/bootstrap.ecsv', 'bootstrap',
                self._with_units(self.bootstrap.table()))

    def _with_units(self, table: Table) -> Table:
        """Return a table of samples with the units of its columns."""
        for name in table.colnames:
            if unit := self._unit(name):
                table[name].unit = unit
        return table


def _quantiles(
        names: Sequence[str],
        samples: np.ndarray,
        q: Sequence[float],
        periods: dict[str, float],
        weights: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """
    Return quantiles of each element of samples (one per row, a column
    of each name): of the periodic ones, on the circle
    (see periodic_quantiles).
    """
    values = weighted_quantiles(samples, q, weights)
    return {
        name: values[:, i] if name not in periods
        else periodic_quantiles(samples[:, i], q, periods[name], weights)
        for i, name in enumerate(names)}


def _summary(
        quantiles: dict[str, np.ndarray]
) -> dict[str, tuple[float, float, float]]:
    """Return the quantiles of each element (see _PERCENTILES)."""
    return {
        name: (float(v[0]), float(v[1]), float(v[2]))
        for name, v in quantiles.items()}


def _samples_table(names: Sequence[str], samples: np.ndarray) -> Table:
    """
    Return samples (one per row) as a table, a column of each name.
    """
    return Table(list(np.asarray(samples).T), names=list(names))


def _free_elements(solution: FitSolution) -> dict[str, float]:
    """
    Return the values of the free elements of a solution, decoded (those
    of parameters with modes are coded in its free values), as the
    posterior, the Laplace samples and the bootstrap give them.
    """
    return {name: solution.elements[name] for name in solution.free}


def _solution_summary(solution: FitSolution) -> dict[str, Any]:
    """Return the summary of a solution (without its arrays)."""
    info: dict[str, Any] = dict(
        free=solution.free, elements=solution.elements,
        derived=solution.derived, chi2=solution.chi2,
        nresiduals=solution.nresiduals, nfitted=solution.nfitted,
        dof=solution.dof,
        reduced_chi2=solution.reduced_chi2,
        log_likelihood=solution.log_likelihood,
        log_prior=solution.log_prior, aic=solution.aic, bic=solution.bic,
        aicp=solution.aicp)
    if (cov := solution.covariance) is not None:
        info['covariance'] = dict(
            names=list(cov.names), std=cov.std, element_std=cov.element_std,
            derived_std=cov.derived_std, rank=cov.rank,
            unconstrained=list(cov.unconstrained),
            at_bounds=list(cov.at_bounds), scaled=cov.scaled,
            raw_std=cov.raw_std, improvable=cov.improvable)
    if solution.laplace is not None:
        info['laplace'] = solution.laplace.summary()
    return info


def _read(run: Run, path: str) -> Any:
    """Return the product of a run at a path, or None if it has none."""
    found = [product for product in run.products() if product.path == path]
    return run.read(found[0]) if found else None


def _number(x: float | None, missing: float = math.nan) -> float:
    """Return a number of result.json: null (not finite) as missing."""
    return missing if x is None else x


def _numbers(
        x: dict[str, float | None], missing: float = math.nan
) -> dict[str, float]:
    """Return the numbers of a dict of result.json (see _number)."""
    return {name: _number(value, missing) for name, value in x.items()}


def _read_solution(
        run: Run,
        folder: str,
        info: dict[str, Any],
        periods: dict[str, float]
) -> FitSolution:
    """
    Return a solution of a result, of its summary in result.json and the
    tables of its folder.
    """
    elements = _numbers(info['elements'])
    laplace = _read(run, f'{folder}/laplace.ecsv')
    return FitSolution(
        free=_numbers(info['free']),
        values=_values(elements),
        elements=elements,
        derived=_numbers(info['derived']),
        chi2=_number(info['chi2']),
        nresiduals=info['nresiduals'],
        nfitted=info['nfitted'],
        dof=info['dof'],
        reduced_chi2=_number(info['reduced_chi2']),
        log_likelihood=_number(info['log_likelihood']),
        log_prior=info['log_prior'],
        aic=_number(info['aic']),
        bic=_number(info['bic']),
        aicp=_number(info['aicp']),
        covariance=None if 'covariance' not in info else _read_covariance(
            _read(run, f'{folder}/covariance.ecsv'), info['covariance']),
        laplace=None if laplace is None
        else _read_posterior(laplace, True, periods))


def _values(elements: dict[str, float]) -> ParamValues:
    """
    Return the values of the parameters of the values of their elements,
    by element name (e.g. 'a', 'v[3]'; see ParamSpace.element_values).
    """
    values: dict[str, Any] = {}
    for element, value in elements.items():
        name, _, index = element.partition('[')
        if index:
            values.setdefault(name, {})[int(index.rstrip(']'))] = value
        else:
            values[name] = value
    return {
        name: np.array([value[i] for i in range(len(value))])
        if isinstance(value, dict) else value
        for name, value in values.items()}


def _read_covariance(table: Table, info: dict[str, Any]) -> Covariance:
    """
    Return a covariance of its table (see Covariance.table) and its
    summary in result.json.
    """
    names = tuple(info['names'])
    return Covariance(
        names=names,
        matrix=np.column_stack([np.asarray(table[n]) for n in names]),
        std=_numbers(info['std'], math.inf),
        element_std=_numbers(info['element_std'], math.inf),
        derived_std=_numbers(info['derived_std']),
        rank=info['rank'],
        unconstrained=tuple(info['unconstrained']),
        at_bounds=tuple(info['at_bounds']),
        scaled=info['scaled'],
        # (not in the results of versions before them)
        raw_std=_numbers(info.get('raw_std', {}), math.inf),
        improvable=_number(info.get('improvable')))


def _samples(table: Table, *others: str) -> tuple[tuple[str, ...], np.ndarray]:
    """
    Return the names and the samples of a table of samples
    (see _samples_table), without its other columns.
    """
    names = tuple(name for name in table.colnames if name not in others)
    return names, np.column_stack([np.asarray(table[n]) for n in names])


def _read_posterior(
        table: Table, approximate: bool, periods: dict[str, float]
) -> Posterior:
    """Return a posterior of its table (see Posterior.table)."""
    names, samples = _samples(table, 'weight')
    weights = (
        np.asarray(table['weight']) if 'weight' in table.colnames else None)
    return Posterior(names, samples, weights, approximate, periods)


def _read_bootstrap(
        table: Table, info: dict[str, Any], periods: dict[str, float]
) -> Bootstrap:
    """
    Return a bootstrap of its table (see Bootstrap.table) and its
    summary in result.json.
    """
    names, samples = _samples(table, 'converged')
    return Bootstrap(
        names, samples, np.asarray(table['converged'], bool),
        tuple(info['failures']), info['options'], periods)
