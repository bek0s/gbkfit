"""
The uncertainty of a solution of any fitter: the covariance from the
Jacobian of the residuals, and the Gaussian (Laplace) approximation of
the posterior from it.
"""

from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from annotated_types import Ge

from gbkfit.config import Serializable, check_options
from gbkfit.fitting.problem import FitProblem
from gbkfit.fitting.result import Covariance, Posterior
from gbkfit.objective import Objective
from gbkfit.params import (
    EvaluationError, ModelEvaluationError, ParamEvaluationError, ParamKind,
    ParamValues)


__all__ = [
    'UncertaintyOptions',
    'covariance',
    'finite_difference_steps',
    'jacobian',
    'laplace_posterior',
    'sample_values'
]


class UncertaintyOptions(Serializable):
    """
    How fitters work out the uncertainty of their solutions.

    Parameters
    ----------
    covariance : bool, optional
        Whether to compute the covariance at each solution (2 model
        evaluations per free element).
    scale : bool, optional
        Whether to scale the covariance by the reduced chi-square (when
        the errors of the data are not trusted): the chi-square over the
        degrees of freedom, of the independent residuals
        (see FitSolution.dof), so that correlated noise of its stated
        errors leaves the covariance as it is.
    laplace_samples : int, optional
        The number of samples of the Gaussian (Laplace) approximation of
        the posterior at each solution (0 for none).
    rcond : float, optional
        Singular values of the Jacobian (with normalised columns) below
        rcond times the largest one count as 0: the data do not
        constrain those directions, which are listed instead of given
        errors of numerical noise. By default, 10 times the precision of
        the models to the power 2/3, the relative error of the central
        differences (2.4e-4 for float32 models, 4e-10 for float64).

    Raises
    ------
    ValueError
        If a number is negative.
    """

    config_titles = dict(
        covariance='Covariance',
        scale='Scale by the chi-square',
        laplace_samples='Laplace samples',
        rcond='Cut of singular values')

    def dump(self) -> dict[str, Any]:
        return dict(
            covariance=self._covariance, scale=self._scale,
            laplace_samples=self._laplace_samples, rcond=self._rcond)

    def __init__(
            self,
            covariance: bool = True,
            scale: bool = False,
            laplace_samples: Annotated[int, Ge(0)] = 1000,
            rcond: Annotated[float, Ge(0)] | None = None
    ):
        check_options(UncertaintyOptions.__init__, locals())
        self._covariance = covariance
        self._scale = scale
        self._laplace_samples = laplace_samples
        self._rcond = rcond

    def covariance(self) -> bool:
        """Return whether to compute the covariance."""
        return self._covariance

    def scale(self) -> bool:
        """
        Return whether to scale the covariance by the reduced chi2.
        """
        return self._scale

    def laplace_samples(self) -> int:
        """Return the number of samples of the Laplace posterior."""
        return self._laplace_samples

    def rcond(self) -> float | None:
        """
        Return the cutoff of the singular values of the Jacobian (None
        for the default, from the precision of the models).
        """
        return self._rcond


def finite_difference_steps(
        x: np.ndarray,
        scales: np.ndarray,
        relative: float | np.ndarray
) -> np.ndarray:
    """
    Return the steps of finite differences for each free element: a
    relative step times the larger of |x| and the typical scale of the
    value (see FitParam.scale), so that values at or near 0 get a step
    of their scale.

    The best relative steps are the square root of the precision of the
    models for forward differences, and its cube root for central ones
    (see FitProblem.precision).

    Parameters
    ----------
    x : np.ndarray
        The free values.
    scales : np.ndarray
        The typical scale of each.
    relative : float or np.ndarray
        The relative step: one for all, or of each.

    Returns
    -------
    np.ndarray
        The steps.

    References
    ----------
    Press, W. H., et al. 2007, Numerical Recipes, 3rd ed., sec. 5.7
    """
    return relative * np.maximum(np.abs(x), scales)


def jacobian(
        func_batch: Callable[[np.ndarray], Sequence[np.ndarray]],
        x: np.ndarray,
        steps: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        scheme: Literal['central', 'forward'] = 'central',
        f0: np.ndarray | None = None
) -> np.ndarray:
    """
    Return the Jacobian of a function by finite differences: central or
    forward, and one-sided where a step would cross a bound, or where
    the function cannot take a point of the difference (its values are
    not finite: see FitProblem.residuals_batch): then on the other side.
    The function is evaluated at all the steps at once (in one batch).

    Parameters
    ----------
    func_batch : Callable
        The function at several points (one per row), giving a vector
        for each.
    x : np.ndarray
        Where.
    steps : np.ndarray
        The step of each variable.
    lower, upper : np.ndarray
        The bounds of the variables.
    scheme : {'central', 'forward'}, optional
        The differences (central: 2 evaluations per variable; forward:
        1, plus func(x) if f0 is not given).
    f0 : np.ndarray, optional
        func(x), if known.

    Returns
    -------
    np.ndarray
        The Jacobian: one row per value of the function, one column per
        variable (a new array).

    Raises
    ------
    ModelEvaluationError
        If the function cannot take the points of a variable on either
        side of x.
    """
    # Each column is (f(a) - f(b)) / d: the two points a and b of its
    # difference (None for x itself, whose value is f0), and d
    differences = []
    for i, h in enumerate(steps):
        room_up = upper[i] - x[i]
        room_down = x[i] - lower[i]
        if h > room_up and h > room_down:
            # The bounds are narrower than the step: step to the bound
            # with more room
            h = max(room_up, room_down)
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        can_up = h <= room_up
        if scheme == 'central' and can_up and h <= room_down:
            differences.append((up, down, 2 * h))
        elif can_up:
            differences.append((up, None, h))
        else:
            differences.append((None, down, h))
    points = [p for a, b, _ in differences for p in (a, b) if p is not None]
    needs_f0 = f0 is None and any(
        a is None or b is None for a, b, _ in differences)
    values = iter(func_batch(np.array(([x] if needs_f0 else []) + points)))
    if needs_f0:
        f0 = next(values)
    columns, sides = [], []
    for a, b, d in differences:
        fa = f0 if a is None else next(values)
        fb = f0 if b is None else next(values)
        # Of a point the function cannot take, not finite (inf - inf):
        # taken on the other side below
        with np.errstate(invalid='ignore'):
            columns.append((fa - fb) / d)
        sides.append((fa, fb))
    bad = [i for i, column in enumerate(columns)
           if not np.all(np.isfinite(column))]
    if bad:
        _other_sides(
            func_batch, x, lower, upper, f0, differences, sides, columns, bad)
    return np.stack(columns, axis=1)


def _other_sides(
        func_batch: Callable[[np.ndarray], Sequence[np.ndarray]],
        x: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        f0: np.ndarray | None,
        differences: list[tuple[np.ndarray | None, np.ndarray | None, float]],
        sides: list[tuple[np.ndarray, np.ndarray]],
        columns: list[np.ndarray],
        bad: list[int]
) -> None:
    """
    Replace the columns of a Jacobian (see jacobian) that are not finite
    by the one-sided difference on the side of x whose point the
    function takes: of the central difference, its other point; of a
    one-sided one, the point on the other side, if within the bounds.

    Raises
    ------
    ModelEvaluationError
        If the function takes the points on neither side.
    """
    def failure(i: int) -> ModelEvaluationError:
        return ModelEvaluationError(
            f"the Jacobian cannot be evaluated: the function cannot be "
            f"evaluated on either side of the free values {x.tolist()} "
            f"along the free value {i}")
    # Each column becomes sign (f(point) - f0) / h, f(point) known or
    # evaluated (None)
    plans = []
    for i in bad:
        a, b, d = differences[i]
        fa, fb = sides[i]
        if a is not None and b is not None:
            if np.all(np.isfinite(fa)):
                plans.append((i, None, 1, d / 2, fa))
            elif np.all(np.isfinite(fb)):
                plans.append((i, None, -1, d / 2, fb))
            else:
                raise failure(i)
            continue
        point, sign = x.copy(), 1 if a is None else -1
        point[i] += sign * d
        if not lower[i] <= point[i] <= upper[i]:
            raise failure(i)
        plans.append((i, point, sign, d, None))
    points = [point for _, point, _, _, f in plans if f is None]
    values = (
        iter(func_batch(np.array(([x] if f0 is None else []) + points)))
        if f0 is None or points else iter(()))
    if f0 is None:
        f0 = next(values)
    for i, _, sign, h, f in plans:
        f = next(values) if f is None else f
        column = sign * (f - f0) / h
        if not np.all(np.isfinite(column)):
            raise failure(i)
        columns[i] = column


def sample_values(
        problem: FitProblem,
        x: np.ndarray,
        derived: Sequence[str] = ()
) -> np.ndarray:
    """
    Return the values of a sample of the posterior of a problem at the
    given free values: those of every element
    (see ParamSpace.element_values), then those of the given elements of
    the derived values (see FitProblem.derived_elements), NaN where they
    cannot be evaluated. The solved elements are NaN: the objective
    solves them at each point, or integrates them out (see Objective),
    and the samples do not keep them.

    Parameters
    ----------
    problem : FitProblem
        The problem.
    x : ndarray
        The free values.
    derived : Sequence of str, optional
        The elements of the derived values.

    Returns
    -------
    ndarray
        The values of the sample.

    Raises
    ------
    ParamEvaluationError
        If the parameters cannot be evaluated there.
    """
    params = problem.params()
    values = params.evaluate(x)
    elements = [
        np.nan if kind is ParamKind.SOLVED else value
        for value, kind in zip(
            params.element_values(values).values(), params.kinds().values())]
    if not derived:
        return np.array(elements)
    try:
        derived_values = problem.derived_elements(values)
    except ParamEvaluationError:
        derived_values = {}
    return np.array(
        elements + [derived_values.get(name, np.nan) for name in derived])


def covariance(
        problem: FitProblem,
        x: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        scales: np.ndarray,
        options: UncertaintyOptions,
        reduced_chi2: float,
        derived: Sequence[str] = ()
) -> tuple[Covariance, int]:
    """
    Return the covariance of a solution, from the Jacobian of the
    weighted residuals and of those of the priors that have them
    (see FitProblem.prior_residuals): (J^T J)^-1, by an SVD
    pseudo-inverse of J with its columns normalised (so that the cutoff
    of the singular values does not depend on the units); and the number
    of model evaluations it took.

    The errors are propagated to all elements, and to the given elements
    of the derived values, through their Jacobian (the delta method; no
    models but those of the derived values). Elements at a bound are
    listed: the covariance ignores the bound. If options.scale() is set,
    the covariance is scaled by the reduced chi-square, when that is
    defined (more residuals than free elements).

    The errors of a fitted noise (its scale and jitter, nuisances;
    see LikelihoodGauss) are approximate: J^T J of its noise residual is
    not the information of the noise, and makes them larger. The errors
    of the other elements do not depend on them.

    Parameters
    ----------
    problem : FitProblem
        The problem (its counter of evaluations is not used).
    x : np.ndarray
        The free values of the solution.
    lower, upper : np.ndarray
        The bounds of the free values.
    scales : np.ndarray
        The typical scales of the free values (see FitParam.scale).
    options : UncertaintyOptions
        The options.
    reduced_chi2 : float
        The reduced chi-square of the solution (to scale the
        covariance).
    derived : Sequence of str, optional
        The elements of the derived values (see FitSolution.derived).

    Returns
    -------
    Covariance
        The covariance.
    int
        The number of model evaluations.

    Raises
    ------
    EvaluationError
        If the parameters, the model, a solve or the priors on several
        parameters fail on both sides of the solution along a free
        value (see jacobian).
    Stopped
        If the fit was asked to stop (see FitProblem.map_objective).

    References
    ----------
    Press, W. H., et al. 2007, Numerical Recipes, 3rd ed. (the
        covariance of nonlinear least squares, by SVD)
    """
    params = problem.params()
    nevals = 0
    size: int | None = None

    # With those of the priors: the covariance of the posterior.
    # Infinities where a step fails: jacobian takes the other side there
    def residuals(points: np.ndarray) -> list[np.ndarray]:
        nonlocal nevals, size
        nevals += len(points)
        batch = _residuals_or_failures(problem, points)
        if size is None:
            size = next((
                r.size for r in batch if not isinstance(r, EvaluationError)),
                None)
        if size is None:
            raise batch[0]
        return [
            np.full(size, np.inf) if isinstance(r, EvaluationError) else r
            for r in batch]

    steps = finite_difference_steps(
        x, scales, problem.precision() ** (1 / 3))
    jac = jacobian(residuals, x, steps, lower, upper)
    norms = np.linalg.norm(jac, axis=0)
    norms[norms == 0] = 1
    _, s, vt = np.linalg.svd(jac / norms, full_matrices=False)
    rcond = options.rcond()
    if rcond is None:
        rcond = 10 * problem.precision() ** (2 / 3)
    keep = s > rcond * s[0]
    vt_kept = vt[keep] / s[keep, None]
    matrix = (vt_kept.T @ vt_kept) / np.outer(norms, norms)
    scaled = options.scale() and np.isfinite(reduced_chi2)
    if scaled:
        matrix *= reduced_chi2
    # The values along the directions the data do not constrain, of the
    # free values scaled by norms, are not constrained: infinite errors
    std = np.where(
        _along(np.diag(1 / norms), vt[~keep]), np.inf,
        np.sqrt(np.diag(matrix)))
    names = problem.names()
    unconstrained = tuple(
        name for name, error in zip(names, std) if not np.isfinite(error))
    # The errors of all elements and of the derived values: J_e cov
    # J_e^T, with J_e the Jacobian of their values by the free values
    # (of those that have a value at the solution: the solved elements,
    # and derived values that cannot be evaluated there, are NaN in the
    # samples, and have NaN errors)
    element_names = list(params.element_values(params.evaluate(x)))
    valued = np.isfinite(sample_values(problem, x, derived))

    def element_values(points: np.ndarray) -> list[np.ndarray]:
        rows = []
        for point in points:
            try:
                rows.append(sample_values(problem, point, derived)[valued])
            except ParamEvaluationError:
                rows.append(np.full(np.count_nonzero(valued), np.inf))
        return rows

    jac_elements = jacobian(element_values, x, steps, lower, upper)
    element_std = np.full(valued.size, np.nan)
    element_std[valued] = np.where(
        _along(jac_elements / norms, vt[~keep]), np.inf,
        np.sqrt(np.maximum(np.einsum(
            'ij,jk,ik->i', jac_elements, matrix, jac_elements), 0)))
    element_std = element_std.tolist()
    nelements = len(element_names)
    return Covariance(
        names=names,
        matrix=matrix,
        std=dict(zip(names, std.tolist())),
        element_std=dict(zip(element_names, element_std[:nelements])),
        derived_std=dict(zip(derived, element_std[nelements:])),
        rank=int(keep.sum()),
        unconstrained=unconstrained,
        at_bounds=tuple(
            name for name, xi, lo, hi, h in zip(names, x, lower, upper, steps)
            if xi - lo < h or hi - xi < h),
        scaled=bool(scaled)), nevals


def _residuals_or_failures(
        problem: FitProblem, points: np.ndarray
) -> list[np.ndarray | EvaluationError]:
    """
    Return the residuals at each point (one per row), with those of the
    priors that have them (see FitProblem.prior_residuals), or the
    failure of the parameters, the model, a solve or the priors on
    several parameters there; on the pool of the problem, if any. The
    problem does not count them.
    """
    params = problem.params()
    values: list[ParamValues | EvaluationError] = []
    for point in points:
        try:
            values.append(params.evaluate(point))
        except ParamEvaluationError as e:
            values.append(e)
    evaluated = problem.map_objective(_residuals, [
        value for value in values if not isinstance(value, EvaluationError)])
    batch: list[np.ndarray | EvaluationError] = []
    for point, value in zip(points, values):
        result = (
            value if isinstance(value, EvaluationError) else next(evaluated))
        if not isinstance(result, EvaluationError):
            try:
                result = np.concatenate(
                    [result, problem.prior_residuals(point)])
            except ParamEvaluationError as e:
                result = e
        batch.append(result)
    return batch


def _residuals(
        objective: Objective, values: ParamValues
) -> np.ndarray | ModelEvaluationError:
    """
    Return the residuals that count of an objective at the values of
    the parameters (see Objective.residuals), or the failure of its
    model or a solve there, which a point of a batch must not raise for
    the others.
    """
    try:
        return objective.residuals(values, counted_only=True)
    except ModelEvaluationError as e:
        return e


def _along(gradients: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """
    Return which of the gradients (rows) have more than a tenth of their
    length along one of the directions (rows of unit vectors): which
    values they are of change along them.
    """
    length = np.linalg.norm(gradients, axis=1)
    along = np.abs(gradients @ directions.T).max(axis=1, initial=0)
    return along > 0.1 * length


def laplace_posterior(
        problem: FitProblem,
        x: np.ndarray,
        cov: Covariance,
        nsamples: int,
        rng: np.random.Generator,
        derived: Sequence[str] = ()
) -> Posterior:
    """
    Return samples of the Gaussian (Laplace) approximation of the
    posterior at a solution: a normal distribution with its covariance,
    mapped to all elements and the given elements of the derived values
    (see sample_values). Samples where the parameters cannot be
    evaluated (e.g. outside their valid range) are left out.

    Parameters
    ----------
    problem : FitProblem
        The problem.
    x : np.ndarray
        The free values of the solution.
    cov : Covariance
        Its covariance.
    nsamples : int
        The number of samples to draw.
    rng : np.random.Generator
        The random number generator.
    derived : Sequence of str, optional
        The elements of the derived values (see FitSolution.derived).

    Returns
    -------
    Posterior
        The samples (approximate).

    References
    ----------
    MacKay, D. J. C. 2003, Information Theory, Inference, and Learning
        Algorithms (Laplace's method)
    """
    params = problem.params()
    free = rng.multivariate_normal(
        x, cov.matrix, size=nsamples, method='eigh')
    rows = []
    for point in free:
        try:
            rows.append(sample_values(problem, point, derived))
        except ParamEvaluationError:
            pass
    names = tuple(params.kinds()) + tuple(derived)
    return Posterior(
        names=names, samples=np.array(rows).reshape(-1, len(names)),
        weights=None, approximate=True, periods=params.periods())
