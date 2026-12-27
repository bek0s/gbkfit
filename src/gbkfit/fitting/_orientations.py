"""
The orientations of the components at the solution of a fit, in the
range they are read in (see in_range).
"""

from collections.abc import Iterator

import numpy as np

from gbkfit.params import EvaluationError
from .problem import FitProblem


# The largest change of a chi-square of the same model: of the rounding
# of its evaluations, as a fraction of it; or one that no data tell
_ROUNDING = 1e-6
_ALIKE = 1e-2


def in_range(
        problem: FitProblem,
        x: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray
) -> np.ndarray:
    """
    Return the free values of a solution with the inclinations of its
    components from 0 to 180 degrees. A fit without bounds can end
    beyond them (e.g. at -111.5), where a component is that of another
    inclination i: of i + 360 n, and of -i with its position angle
    turned by 180 degrees; and of 180 - i too, if nothing tells its near
    side from its far one (e.g. of a thin disk, but for spiral arms or
    dust), which is then the one below 90. The solution stays as it is
    if its inclinations are in the range, or if there is no other within
    the bounds of the same chi-square (e.g. of a position angle that is
    not free).

    Parameters
    ----------
    problem : FitProblem
        The problem (its counter of evaluations is not used).
    x : np.ndarray
        The free values of the solution.
    lower, upper : np.ndarray
        The bounds of the free values.

    Returns
    -------
    np.ndarray
        The free values.
    """
    candidates = list(_candidates(problem, x))
    if not candidates:
        return x
    chi2 = _chi2(problem, x)
    for other in candidates:
        if np.all((lower <= other) & (other <= upper)) and abs(
                _chi2(problem, other) - chi2) <= _ROUNDING * chi2 + _ALIKE:
            return other
    return x


def _candidates(problem: FitProblem, x: np.ndarray) -> Iterator[np.ndarray]:
    """
    Generate the free values of the solutions that can be the same as
    one with inclinations out of their range (see in_range), those
    preferred first; none if they are all in it.
    """
    group = problem.objective().group_plan().group()
    values = problem.evaluate(x)
    # The free values of a parameter, by its elements: 'incl', 'incl[2]'
    free: dict[str, list[int]] = {}
    for index, element in enumerate(problem.names()):
        free.setdefault(element.split('[', 1)[0], []).append(index)
    seen, mirrored = x.copy(), x.copy()
    for galaxy, mapping in zip(group.galaxies(), group.mappings()):
        for index in range(len(galaxy.components())):
            frame = galaxy.component_frame_params(index, mapping)
            if frame.incl is None:
                continue
            # Its rings all turn alike, by the middle one: they are
            # linear between them
            incl = float(np.median(values[frame.incl]))
            if 0 <= incl <= 180:
                continue
            incls = free.get(frame.incl, [])
            wrapped = x[incls] - 360 * np.floor((incl + 180) / 360)
            flips = (incl + 180) % 360 < 180
            if flips:
                wrapped = -wrapped
            if flips and frame.posa is not None:
                posas = free.get(frame.posa, [])
                turned = float(np.median(values[frame.posa])) + 180
                seen[posas] = mirrored[posas] = (
                    x[posas] + 180 - 360 * np.floor(turned / 360))
            seen[incls] = mirrored[incls] = wrapped
            if (np.median(wrapped) if incls else 0) > 90:
                mirrored[incls] = 180 - wrapped
    if not np.array_equal(mirrored, seen):
        yield mirrored
    if not np.array_equal(seen, x):
        yield seen


def _chi2(problem: FitProblem, x: np.ndarray) -> float:
    """
    Return the chi-square of the data and of the priors at free values,
    infinite where they cannot be evaluated.
    """
    try:
        merits = problem.objective().evaluate(problem.evaluate(x)).merits
        return merits.chi2 + problem.prior_chi2(x)
    except EvaluationError:
        return np.inf
