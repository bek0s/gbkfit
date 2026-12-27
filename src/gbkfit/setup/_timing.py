"""
The time that a setup takes to evaluate its models (see model_seconds),
at new values of its parameters each time, as a fit does.
"""

import itertools
import time

import numpy as np

from gbkfit.params import ParamSpace, ParamValues, ValidRange
from ._setup import Setup


__all__ = [
    'model_seconds',
    'nearby_points'
]


# The most evaluations that model_seconds times
_NTIMES = 10


def nearby_points(params: ParamSpace) -> tuple[ParamValues, ParamValues]:
    """
    Return the values of the parameters at two points: the free elements
    at the next floating-point numbers from their reference values
    (see ParamSpace.free_reference; toward the inside of their valid
    ranges), and at the reference values.

    Evaluations that alternate between them time those of a fit: every
    stage that reads a free element is evaluated again, to the same
    models, and those that read none are not; at the values of the last
    evaluation, the plan would give the models it keeps
    (see GroupPlan.model_d).

    Parameters
    ----------
    params : ParamSpace
        The parameters.

    Returns
    -------
    ParamValues, ParamValues
        The values at the two points.
    """
    start = params.free_reference()
    ranges = params.free_valid_ranges()
    moved = {
        name: _next_value(value, ranges.get(name))
        for name, value in start.items()}
    return params.evaluate(moved), params.evaluate(start)


def model_seconds(setup: Setup, most: float = 1.0) -> float:
    """
    Return the time of an evaluation of the objective of a setup (the
    models of all its observations, compared with their data), as a fit
    evaluates it: the median of a few, after a first one that warms the
    driver up.

    Parameters
    ----------
    setup : Setup
        The setup, of data.
    most : float, optional
        The time after which no more are evaluated (s): at least one is
        timed.

    Returns
    -------
    float
        The time (s).

    Raises
    ------
    ValueError
        If the setup has no data, or no parameter is free.
    """
    objective = setup.objective()
    if objective is None:
        raise ValueError("no observation has data")
    if not setup.params().free_properties():
        raise ValueError("no parameter is free")
    points = itertools.cycle(nearby_points(setup.params()))
    objective.chi2(next(points))
    times: list[float] = []
    while not times or (sum(times) < most and len(times) < _NTIMES):
        start = time.perf_counter()
        objective.chi2(next(points))
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def _next_value(value: float, valid: ValidRange | None) -> float:
    """
    Return the next floating-point number after a value, upward unless
    that is outside its valid range (if any; e.g. an inclination of 90
    degrees), then downward.
    """
    up = float(np.nextafter(value, np.inf))
    if valid is None or valid.contains(up):
        return up
    return float(np.nextafter(value, -np.inf))
