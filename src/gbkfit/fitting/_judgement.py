"""
What is wrong with the result of a fit that ended: what its fitter, its
solution and its errors tell of it (see fit_warnings).
"""

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .result import FitSolution, FitWarning, Posterior


# A solution is not at a minimum where a linear step from it would
# remove more than this fraction of its chi-square (see
# Covariance.improvable). Most fits that end well leave less than 1e-3
# of it; those of maps of velocities, not smooth in their parameters, up
# to 0.1
_IMPROVABLE = 0.3

# The free elements at their starts, to the rounding of their values
_UNMOVED = 1e-9

# The most elements that a warning names
_NAMED = 4


def fit_warnings(
        success: bool,
        message: str,
        solution: FitSolution,
        posterior: Posterior | None,
        starts: Sequence[float | None],
        lower: np.ndarray,
        upper: np.ndarray
) -> tuple[FitWarning, ...]:
    """
    Return what is wrong with a fit that ended, the worst first.

    Parameters
    ----------
    success : bool
        Whether the fitter reports success.
    message : str
        The message of the fitter.
    solution : FitSolution
        The best solution.
    posterior : Posterior or None
        The posterior samples, of a sampler.
    starts : Sequence of (float or None)
        The value that each free element started from (None of a fitter
        that takes none).
    lower, upper : np.ndarray
        The bounds of the free elements.

    Returns
    -------
    tuple of FitWarning
        The warnings: that it did not converge ('not_converged'), or
        that it stopped before a minimum ('not_minimum'); and the free
        elements that the data do not constrain ('unconstrained': of an
        infinite error, or one larger than the width of their bounds)
        and those at a bound ('limits').
    """
    warnings = []
    if not success:
        warnings.append(FitWarning(
            'not_converged', f"it did not converge: {message}"))
    names = tuple(solution.free)
    values = np.array(list(solution.free.values()), dtype=float)
    cov = solution.covariance
    if cov is not None and cov.improvable > _IMPROVABLE:
        moved = not all(
            start is not None and math.isclose(
                value, start, rel_tol=_UNMOVED, abs_tol=0)
            for value, start in zip(values, starts))
        warnings.append(FitWarning(
            'not_minimum',
            ('it stopped before a minimum' if moved
             else 'no value moved from its start')
            + f": the chi-square can still fall by about "
              f"{100 * cov.improvable:.0f}%"))
    if cov is not None:
        errors = np.array([cov.std[name] for name in names])
        loose = [
            name for name, error, width in zip(names, errors, upper - lower)
            if error > width or math.isinf(error)]
        bound = cov.at_bounds
    else:
        loose = []
        bound = () if posterior is None \
            else _samples_at_bounds(posterior, names, lower, upper)
    if loose:
        warnings.append(FitWarning(
            'unconstrained',
            f"the data do not constrain {_listed(loose)}", tuple(loose)))
    if bound:
        ends = {
            name: 'min' if value - low <= high - value else 'max'
            for name, value, low, high in zip(names, values, lower, upper)}
        warnings.append(FitWarning(
            'limits',
            "at a limit: " + _listed(
                [f"{name} ({ends[name]})" for name in bound]),
            tuple(bound)))
    return tuple(warnings)


def _samples_at_bounds(
        posterior: Posterior,
        names: Iterable[str],
        lower: np.ndarray,
        upper: np.ndarray
) -> tuple[str, ...]:
    """
    Return the free elements of a posterior at a bound: whose median is
    nearer to it than its error and 1/1000 of the width of the bounds
    (as those of a covariance, see Covariance.at_bounds).
    """
    summary: Mapping[str, tuple[float, float, float]] = posterior.summary()
    found = []
    for name, low, high in zip(names, lower, upper):
        below, median, above = summary[name]
        near = min(max(median - below, above - median), (high - low) / 1000)
        if median - low <= near or high - median <= near:
            found.append(name)
    return tuple(found)


def _listed(texts: Sequence[str]) -> str:
    """Return the first of some texts in a line, and how many more."""
    rest = len(texts) - _NAMED
    line = ', '.join(texts[:_NAMED])
    return f"{line} and {rest} more" if rest > 0 else line
