"""
The parameters that a fit can solve from the data instead of fitting
them, and how: the solve of each that the page starts from.
"""

from collections.abc import Mapping
from typing import Any, cast

import gbkfit.objective
from gbkfit.model import Additive, Orbits
from gbkfit.objective import Likelihoods
from gbkfit.observation import FluxScale, ObservationGroup
from gbkfit.params import SolveGauss, solve_parser
from gbkfit_server.model import Options


__all__ = [
    'FLUX_SCALE_SOLVE',
    'flux_scales',
    'suggested_solves'
]


# How a fit solves a flux scale. The prior is the one that the library
# recommends for flux scales (see ObservationSky).
FLUX_SCALE_SOLVE = SolveGauss(mean=1, std=0.5, min=0)
# How a fit solves the weights of orbits, as the library recommends
# (see gbkfit.objective.check_solves)
_ORBITS_SOLVE = SolveGauss(mean=1, std=1, min=0, likelihood='profiled')
# The width of the prior of a brightness, in its start value. The data
# then decide the brightness, even if the start value is far off. If no
# start value says what is wide, the prior is flat.
_WIDE = 1000
_FLAT = 1e30


def flux_scales(group: ObservationGroup) -> set[str]:
    """Return the names of the flux scales of the observations."""
    return {
        scale[0] for observation in group.observations()
        if (scale := observation.flux_scale()) is not None}


def suggested_solves(
        group: ObservationGroup, likelihoods: Likelihoods | None,
        properties: Mapping[str, Any]
) -> dict[str, Options]:
    """
    Return the property `solve` to start from of each parameter that a
    fit can solve from the data (see gbkfit.objective.solvable), by
    name. While the setup has no data, they are those of a setup whose
    observations all have data.

    The prior of a brightness or a sky background is wide around its
    start value, or flat if that is 0 or not known.

    Parameters
    ----------
    group : ObservationGroup
        The observations, galaxies and lenses of the setup.
    likelihoods : Likelihoods, optional
        Its likelihoods, with its data.
    properties : Mapping
        The properties of its parameters, by key, as it gives them.
    """
    if likelihoods is None or not likelihoods.compared():
        likelihoods = Likelihoods(group, mocked=True)
    of_observations = {
        name for observation in group.observations()
        for name in observation.pdescs()}
    solves = {}
    for name, form in gbkfit.objective.solvable(group, likelihoods).items():
        if isinstance(form, FluxScale):
            solves[name] = _dumped(FLUX_SCALE_SOLVE)
        elif isinstance(form, Orbits):
            solves[name] = _dumped(_ORBITS_SOLVE)
        elif isinstance(form, Additive):
            solves[name] = _wide_solve(
                _start_values(properties, name), name not in of_observations)
    return solves


def _dumped(solve: SolveGauss) -> Options:
    return dict(cast(Options, solve_parser.dump(solve)))


def _wide_solve(values: list[float], is_light: bool) -> Options:
    """
    Return the solve of a brightness, or of a sky background, which can
    be negative, of the given start values. The library solves several
    of them together only if they are 'profiled'.
    """
    solve: dict[str, Any] = dict(type='gauss', mean=0.0, std=_FLAT)
    if widest := max(map(abs, values), default=0):
        solve.update(
            mean=float(f'{sum(values) / len(values):.4g}'),
            std=float(f'{_WIDE * widest:.3g}'))
    if is_light and min(values, default=0) >= 0:
        solve.update(min=0.0)
    return solve | dict(likelihood='profiled')


def _start_values(properties: Mapping[str, Any], name: str) -> list[float]:
    """
    Return the start values of the elements of a parameter; none if
    something else than numbers gives some of them, e.g. an expression.
    """
    values: list[float] = []
    for key, given in properties.items():
        if key.split('[', 1)[0].strip() != name:
            continue
        if isinstance(given, Mapping):
            given = given.get('*value', given.get('value'))
        for element in given if isinstance(given, list) else [given]:
            value = element.get('value') \
                if isinstance(element, Mapping) else element
            if not isinstance(value, (int, float)):
                return []
            values.append(float(value))
    return values
