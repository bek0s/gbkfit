"""
The uncertainty of a solution of any fitter: the covariance from the
Jacobian of the residuals, and the Gaussian (Laplace) approximation of
the posterior from it.
"""

from collections.abc import Callable, Iterable, Sequence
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
        Whether to scale the covariance by the reduced chi-square, for
        what the errors of the data leave out (by default; as the
        least squares of scipy.optimize.curve_fit and lmfit do): the
        chi-square over the degrees of freedom, of the independent
        residuals (see FitSolution.dof), so that correlated noise of its
        stated errors leaves the covariance as it is.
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
        covariance='Parameter errors',
        scale='Scale errors by reduced chi-square',
        laplace_samples='Laplace samples',
        rcond='Cut of singular values')

    def dump(self) -> dict[str, Any]:
        return dict(
            covariance=self._covariance, scale=self._scale,
            laplace_samples=self._laplace_samples, rcond=self._rcond)

    def __init__(
            self,
            covariance: bool = True,
            scale: bool = True,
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
    # The difference of each variable is that of a point above x and one
    # below it, at these distances from it (0 for x itself)
    differences = [
        _difference(step, room_up, room_down, scheme == 'central')
        for step, room_up, room_down in zip(steps, upper - x, x - lower)]
    # The function at the points of the differences, by the variable and
    # its change; at x itself, None
    values: dict[tuple[int, float] | None, np.ndarray] = (
        {} if f0 is None else {None: f0})

    def ends(i: int) -> list[tuple[int, float] | None]:
        above, below = differences[i]
        return [(i, above) if above else None, (i, -below) if below else None]

    def evaluate(variables: Iterable[int]) -> None:
        points = dict.fromkeys(end for i in variables for end in ends(i))
        new = [point for point in points if point not in values]
        if new:
            values.update(zip(new, func_batch(np.array(
                [x if point is None else _changed(x, *point)
                 for point in new]))))

    def column(i: int) -> np.ndarray:
        above, below = ends(i)
        # Not finite (inf - inf), of a point the function cannot take
        with np.errstate(invalid='ignore'):
            return (values[above] - values[below]) / sum(differences[i])

    evaluate(range(len(x)))
    columns = [column(i) for i in range(len(x))]
    bad = [i for i, found in enumerate(columns)
           if not np.all(np.isfinite(found))]
    # Those are taken on the side of x whose point the function takes:
    # of a central difference, known; of a one-sided one, the other
    for i in bad:
        above, below = differences[i]
        if above and below:
            takes_above = np.all(np.isfinite(values[i, above]))
            differences[i] = (above, 0.0) if takes_above else (0.0, below)
        else:
            differences[i] = below, above
            if below > upper[i] - x[i] or above > x[i] - lower[i]:
                raise _no_side(x, i)
    evaluate(bad)
    for i in bad:
        columns[i] = column(i)
        if not np.all(np.isfinite(columns[i])):
            raise _no_side(x, i)
    return np.stack(columns, axis=1)


def _difference(
        step: float, room_up: float, room_down: float, central: bool
) -> tuple[float, float]:
    """
    Return how far above and below x the two points of the difference of
    a variable are (see jacobian), of a step within its bounds, room_up
    above x and room_down below: both a step away if central, else one
    of them (above, if it can be) and x itself (0).
    """
    if step > room_up and step > room_down:
        # The bounds are narrower than the step: step to the bound with
        # more room
        step = max(room_up, room_down)
    if central and step <= room_up and step <= room_down:
        return step, step
    return (step, 0.0) if step <= room_up else (0.0, step)


def _changed(x: np.ndarray, i: int, change: float) -> np.ndarray:
    """Return a copy of x with its value i changed by change."""
    point = x.copy()
    point[i] += change
    return point


def _no_side(x: np.ndarray, i: int) -> ModelEvaluationError:
    """Return the error of a function that takes no point near x."""
    return ModelEvaluationError(
        f"the Jacobian cannot be evaluated: the function cannot be "
        f"evaluated on either side of the free values {x.tolist()} "
        f"along the free value {i}")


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

    The noise of the pixels of a beam is one, but the fit counts each as
    independent (see Dataset.beam_pixels): the covariance is that of its
    estimate under such noise, (J^T J)^-1 J^T N J (J^T J)^-1, of the N
    pixels of a beam that each residual is of. For data of one beam, it
    is N times (J^T J)^-1: the errors, sqrt(N) times those of
    independent pixels, which are given too (Covariance.raw_std).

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
    here, = residuals(x[None])
    jac = jacobian(residuals, x, steps, lower, upper)
    norms = np.linalg.norm(jac, axis=0)
    norms[norms == 0] = 1
    _, s, vt = np.linalg.svd(jac / norms, full_matrices=False)
    rcond = options.rcond()
    if rcond is None:
        rcond = 10 * problem.precision() ** (2 / 3)
    keep = s > rcond * s[0]
    vt_kept = vt[keep] / s[keep, None]
    matrix = vt_kept.T @ vt_kept
    raw_std = np.sqrt(np.diag(matrix)) / norms
    pixels = _beam_pixels(problem.objective(), len(jac))
    if np.any(pixels > 1):
        weighted = jac * np.sqrt(pixels)[:, None] / norms
        matrix = matrix @ (weighted.T @ weighted) @ matrix
    matrix /= np.outer(norms, norms)
    scaled = options.scale() and np.isfinite(reduced_chi2)
    if scaled:
        matrix *= reduced_chi2
    # The values along the directions the data do not constrain, of the
    # free values scaled by norms, are not constrained: infinite errors
    free = _along(np.diag(1 / norms), vt[~keep])
    std = np.where(free, np.inf, np.sqrt(np.diag(matrix)))
    raw_std[free] = np.inf
    names = problem.names()
    improvable = _improvable(
        jac.T @ here / norms, (vt.T * s ** 2) @ vt, rcond ** 2,
        x - lower <= steps, upper - x <= steps)
    # At a bound: nearer to it than its error, but not merely as a step
    # is long, or its error large, for the width of its bounds
    near = np.minimum(np.minimum(steps, std), (upper - lower) / 1000)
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
            name for name, xi, lo, hi, d in zip(names, x, lower, upper, near)
            if xi - lo <= d or hi - xi <= d),
        scaled=bool(scaled),
        raw_std=dict(zip(names, raw_std.tolist())),
        improvable=improvable / max(
            float(here @ here), np.finfo(float).tiny)), nevals


def _beam_pixels(objective: Objective, size: int) -> np.ndarray:
    """
    Return how many pixels the beam of each residual that counts covers,
    of a vector of residuals of a size: of its data, if the fit counts
    them as independent (see Dataset.beam_pixels); 1 for the others, and
    for those of priors, which are after them.
    """
    pixels = np.ones(size)
    start = 0
    for dataset, count in zip(
            objective.datasets(), objective.observation_nresiduals()):
        pixels[start:start + count] = max(dataset.beam_pixels() or 1, 1)
        start += count
    return pixels


def _improvable(
        gradient: np.ndarray,
        gram: np.ndarray,
        rcond: float,
        at_lower: np.ndarray,
        at_upper: np.ndarray
) -> float:
    """
    Return how much a sum of squares falls in a Gauss-Newton step from a
    point, g^T (J^T J)^-1 g, of the gradient g = J^T r (of half the sum)
    and the matrix J^T J (gram) there, whose eigenvalues below rcond
    times the largest count as 0; without the variables at a bound
    (at_lower, at_upper) that it holds. It is the estimated distance to
    the minimum (EDM) of MINUIT, for least squares.

    References
    ----------
    James, F., & Roos, M. 1975, Comput. Phys. Commun., 10, 343
    """
    held = (at_lower & (gradient > 0)) | (at_upper & (gradient < 0))
    free = np.flatnonzero(~held)
    if free.size == 0:
        return 0.0
    inverse = np.linalg.pinv(
        gram[np.ix_(free, free)], rcond=rcond, hermitian=True)
    return float(gradient[free] @ inverse @ gradient[free])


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
