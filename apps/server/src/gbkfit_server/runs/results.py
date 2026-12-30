"""
The results of fits: the values of the best solution, each with one
error, and the statistics of the solution.
"""

import json
import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import gbkfit.outputs
from gbkfit.params import (
    FreeElement,
    ParamDesc,
    ParamScalarDesc,
    ParamVectorDesc,
    Solved,
    Tied,
    Transformed,
    element_name,
    element_names,
    parse_properties,
)
from gbkfit.params.keys import parse_key
from gbkfit_server.describe.estimates import (
    Estimate,
    EstimateKind,
    FitError,
    covariance_error,
    estimate_of,
)
from gbkfit_server.describe.fitted_parameters import FittedParameter
from gbkfit_server.errors import MISTAKES
from gbkfit_server.model import Model, OptionPath, Unit, finite

from .models import FitWarning


__all__ = [
    'Bootstrap',
    'Evidence',
    'FitResult',
    'FitStatistics',
    'FittedElement',
    'Limits',
    'ResultValue',
    'fit_result_of',
    'fitted_elements',
    'read_result',
    'warnings_of'
]


# From how many pixels in a beam on the errors get a warning, if the fit
# counted these pixels as independent
_LEAST_BEAM = 2


class Limits(Model):
    """
    The limits of a free element in a fit. A limit is null if there is
    none on that side.
    """
    min: float | None
    max: float | None


class FittedElement(Model):
    """
    An element of a parameter of a fit, and what sets the value of the
    element. A parameter with one value is one element; a parameter of a
    disk with rings has one element for each ring.
    """
    name: str
    """The name of the element, e.g. 'disk_vpt_vt[3]'."""
    parameter: str
    """The name of the parameter, e.g. 'disk_vpt_vt'."""
    title: str | None
    """The title of the parameter; null for a derived value."""
    item: str
    """
    The name of the galaxy, the lens or the observation that has the
    parameter; empty if it has no name.
    """
    owner: OptionPath
    """
    The path of the option of the recipe that brings the parameter, e.g.
    of a component; empty if no option does, e.g. for a derived value.
    """
    state: Literal['free', 'fixed', 'tied', 'solved', 'derived']
    tie: str | None
    """
    The expression that gives the value of a tied element. null for
    other elements, and for elements that a transform function of the
    recipe sets.
    """
    unit: Unit
    definition: Literal['relativistic'] | None
    """
    The convention of a velocity along the line of sight; null for any
    other quantity.
    """
    period: float | None
    """
    The period of a value that repeats, e.g. 360 for an angle in
    degrees; null if the value does not repeat.
    """
    radius: float | None
    """
    The radius of the ring of the element, in arcsec; null if the
    element belongs to no ring.
    """
    start: float | None
    """
    The value at which the fit started; null if the element is not free,
    or if the fitter has no start value.
    """
    limits: Limits | None
    """
    The limits of the element; null if it is not free. If the parameter
    has a mode (e.g. an offset), the limits do not apply to the value
    itself, and both sides are null.
    """


class ResultValue(FittedElement):
    """An element or a derived value of a result, with its error."""
    value: float | None
    """
    The value to quote: that of the best solution, or the median of the
    posterior (see `estimate`). null if it is not finite.
    """
    estimate: EstimateKind
    best_fit: float | None
    """The value in the best solution, also if `value` is a median."""
    error: FitError | None
    """
    The error of `value`; null if it is not known, or if the element is
    fixed, tied or solved.
    """
    is_constrained: bool
    """
    Whether the data constrain the value. If not, the value has no
    error.
    """
    at_limit: Literal['min', 'max'] | None
    """The limit at which the fit ended; null if at neither."""
    is_unmoved: bool
    """
    Whether the value is still the start value, though the fit changed
    other values.
    """


class FitStatistics(Model):
    """
    The statistics of the best solution. A statistic is null if it is
    not defined.
    """
    chi2: float | None
    npoints: int
    """The number of data points."""
    nfitted: float
    """The number of fitted quantities."""
    dof: float
    """The degrees of freedom."""
    reduced_chi2: float | None
    log_likelihood: float | None
    log_prior: float | None
    aic: float | None
    bic: float | None
    aicp: float | None


class Evidence(Model):
    """
    The evidence that a nested sampler finds, as its natural logarithm.
    """
    log_z: float
    log_z_error: float | None
    """null if the fitter gives no error."""


class Bootstrap(Model):
    """The numbers of refits of a bootstrap."""
    nsamples: int
    """The refits that found a solution."""
    nfailed: int
    """The refits that did not."""


class FitResult(Model):
    """The result of a fit."""
    values: tuple[ResultValue, ...]
    """
    The elements in the order of the library, then the derived values.
    """
    statistics: FitStatistics
    warnings: tuple[FitWarning, ...]
    """The warnings about the result, the worst first."""
    has_converged: bool
    message: str
    """The message of the fitter as it ended."""
    nevals: int
    """The number of evaluations of the model."""
    elapsed: float
    """The time that the fit took, in seconds."""
    beam_pixels: float | None
    """
    The number of pixels in the widest beam, if the fit counted these
    pixels as independent; else null. The errors of the fit are then too
    small by about the square root of this number.
    """
    evidence: Evidence | None
    """null if the fitter is not a nested sampler."""
    bootstrap: Bootstrap | None
    """null if the fit had no bootstrap."""


def read_result(run: gbkfit.outputs.Run) -> dict[str, Any] | None:
    """
    Return the result of a run as the library writes it. Return None if
    the run has no result, or if the result has no solution.

    Raises
    ------
    OSError, ValueError
        If the result cannot be read.
    """
    if not run.products('fit_result'):
        return None
    filename = run.filename(run.product('fit_result'))
    text = Path(filename).read_text(encoding='utf-8')
    try:
        result = json.loads(text)
    except ValueError as e:
        raise ValueError(f"its result cannot be read: {e}") from e
    return result if result['solutions'] else None


def warnings_of(result: Mapping[str, Any]) -> tuple[FitWarning, ...]:
    """
    Return the warnings about a result, the worst first. The last one is
    about errors that are too small, because the fit counted the pixels
    of a beam as independent (see FitError).
    """
    pixels = _beam_pixels(result)
    if pixels is None or pixels < _LEAST_BEAM or all(
            error is None or error.counts_beam
            for _, _, error in _estimates_of(result).values()):
        return _warnings_of_fit(result)
    return *_warnings_of_fit(result), FitWarning(
        kind='small_errors', elements=(),
        message=f"its errors are about {math.sqrt(pixels):.2g} times too "
                f"small: they count each pixel as independent, but a beam "
                f"covers {pixels:.0f} (those of a bootstrap are not)")


def _beam_pixels(result: Mapping[str, Any]) -> float | None:
    """Return the pixels in the widest beam (see FitResult)."""
    return max(
        (n for n in result.get('beam_pixels', ()) if n is not None),
        default=None)


def _warnings_of_fit(result: Mapping[str, Any]) -> tuple[FitWarning, ...]:
    """
    Return the warnings that the library wrote in a result. The result
    of an older version has none: they are then made from its covariance
    and from the word of the fitter on its convergence.
    """
    if 'warnings' in result:
        return tuple(
            FitWarning(
                kind=x['kind'], message=x['message'],
                elements=tuple(x['elements']))
            for x in result['warnings'])
    covariance = result['solutions'][0].get('covariance') or {}
    found = [] if result['success'] else [FitWarning(
        kind='not_converged', elements=(),
        message=f"it did not converge: {result['message']}")]
    for kind, key, message in (
            ('unconstrained', 'unconstrained', "the data do not constrain "),
            ('limits', 'at_bounds', "at a limit: ")):
        if elements := covariance.get(key):
            found.append(FitWarning(
                kind=kind, elements=tuple(elements),
                message=message + ', '.join(elements)))
    return tuple(found)


class _Setting(NamedTuple):
    """What sets an element (see the fields of FittedElement)."""
    state: Literal['free', 'fixed', 'tied', 'solved']
    tie: str | None = None
    start: float | None = None
    limits: Limits | None = None


def fitted_elements(
        params: Mapping[str, Any], parameters: Mapping[str, FittedParameter],
        has_start: bool
) -> tuple[FittedElement, ...]:
    """
    Return the elements of the parameters of a recipe.

    Parameters
    ----------
    params : Mapping
        The section `params` of the recipe.
    parameters : Mapping
        What the library says of each parameter, by name.
    has_start : bool
        Whether the fitter starts at the values of the parameters. A
        sampler does not.
    """
    names = [
        name if size is None else element_name(name, index)
        for name, parameter in parameters.items()
        for size in (parameter.size,)
        for index in range(size or 1)]
    settings = _settings_of(params, names)
    return tuple(
        FittedElement(**_facts_of(
            name, settings[name], parameters, has_start))
        for name in names)


def fit_result_of(
        result: Mapping[str, Any], params: Mapping[str, Any],
        parameters: Mapping[str, FittedParameter], has_start: bool
) -> FitResult:
    """
    Return the result of a fit.

    Parameters
    ----------
    result : Mapping
        The result as the library writes it (see read_result).
    params : Mapping
        The section `params` of the recipe.
    parameters : Mapping
        What the library says of each parameter, by name. An element of
        a parameter that is missing here gets no title and no radius.
    has_start : bool
        Whether the fitter starts at the values of the parameters.
    """
    best, evidence = result['solutions'][0], result['evidence']
    bootstrap = result['bootstrap']
    return FitResult(
        values=_values_of(result, params, parameters, has_start),
        statistics=FitStatistics(
            npoints=best['nresiduals'], nfitted=best['nfitted'],
            dof=best['dof'],
            **{name: finite(best[name]) for name in (
                'chi2', 'reduced_chi2', 'log_likelihood', 'log_prior', 'aic',
                'bic', 'aicp')}),
        warnings=warnings_of(result), has_converged=result['success'],
        message=result['message'], nevals=result['nevals'],
        elapsed=result['time'], beam_pixels=_beam_pixels(result),
        evidence=None if evidence is None else Evidence(**evidence),
        bootstrap=None if bootstrap is None else Bootstrap(
            nsamples=bootstrap['nsamples'], nfailed=bootstrap['nfailed']))


def _values_of(
        result: Mapping[str, Any], params: Mapping[str, Any],
        parameters: Mapping[str, FittedParameter], has_start: bool
) -> tuple[ResultValue, ...]:
    """Return the values of the best solution (see fit_result_of)."""
    best = result['solutions'][0]
    covariance = best.get('covariance') or {}
    units, periods = result['units'], result['periods']
    settings = _settings_of(result['params'] or params, best['elements'])
    limited = {
        name for warning in warnings_of(result) if warning.kind == 'limits'
        for name in warning.elements}
    unmoved = _unmoved_of(best['free'], settings)
    estimates = _estimates_of(result)
    values = []
    for name, value in best['elements'].items():
        setting = settings[name]
        estimate = estimates.get(
            name, Estimate(finite(value), 'best_fit', None))
        facts = _facts_of(name, setting, parameters, has_start)
        parameter = facts['parameter']
        values.append(ResultValue(**facts | dict(
            unit=units.get(parameter, facts['unit']),
            period=periods.get(name),
            value=estimate.value, estimate=estimate.kind,
            best_fit=finite(value), error=estimate.error,
            is_constrained=estimate.error is not None
            or name not in covariance.get('unconstrained', ()),
            at_limit=_nearest_limit(setting.limits, best['free'][name])
            if name in limited else None,
            is_unmoved=has_start and name in unmoved)))
    for name, value in best['derived'].items():
        estimate = estimates[name]
        parameter = _parameter_of(name)
        values.append(ResultValue(
            name=name, parameter=parameter, title=None, item='', owner=(),
            state='derived', tie=None, unit=units.get(parameter),
            definition=None, period=None, radius=None, start=None,
            limits=None, value=estimate.value, estimate=estimate.kind,
            best_fit=finite(value), error=estimate.error,
            is_constrained=True, at_limit=None, is_unmoved=False))
    return tuple(values)


def _estimates_of(result: Mapping[str, Any]) -> dict[str, Estimate]:
    """
    Return the value and the error of each free element and of each
    derived value of a result, by name.
    """
    best = result['solutions'][0]
    free = {
        name: value for name, value in best['elements'].items()
        if name in best['free']}
    return {
        name: _estimate_of(result, name, value)
        for name, value in (free | best['derived']).items()}


def _estimate_of(
        result: Mapping[str, Any], name: str, value: float | None
) -> Estimate:
    """
    Return the value to quote, and the error, of a free element or of a
    derived value.

    Parameters
    ----------
    result : Mapping
        The result.
    name : str
        The name of the element or of the derived value.
    value : float or None
        The value in the best solution.
    """
    best = result['solutions'][0]
    covariance = best.get('covariance') or {}
    errors = covariance.get('std', {}) if name in best['free'] \
        else covariance.get('derived_std', {})
    # Without `raw_std`, the result is of an older version, whose errors
    # count each pixel as independent
    unscaled = covariance.get('raw_std', {})
    return estimate_of(
        value,
        None if result['bootstrap'] is None
        else result['bootstrap']['std'].get(name),
        None if result['posterior'] is None
        else result['posterior'].get(name),
        covariance_error(
            errors.get(name), unscaled.get(name), 'raw_std' in covariance,
            covariance.get('scaled', False)))


def _unmoved_of(
        free: Mapping[str, float], settings: Mapping[str, _Setting]
) -> set[str]:
    """
    Return the names of the free elements that are still at their start
    values, within rounding: a step of the fitter in such an element
    does not change the model. Return no name if all elements are still
    at their starts, as the fit then moved nothing.
    """
    unmoved = {
        name for name, value in free.items()
        if (start := settings[name].start) is not None
        and abs(value - start) <= 1e-9 * abs(start)}
    return unmoved if len(unmoved) < len(free) else set()


def _nearest_limit(
        limits: Limits | None, value: float) -> Literal['min', 'max']:
    """Return which limit is nearer to a value."""
    def distance(limit: float | None) -> float:
        return math.inf if limit is None else abs(value - limit)
    return 'min' if limits is None \
        or distance(limits.min) <= distance(limits.max) else 'max'


def _facts_of(
        name: str, setting: _Setting,
        parameters: Mapping[str, FittedParameter], has_start: bool
) -> dict[str, Any]:
    """Return the fields of a FittedElement, by name."""
    parameter = _parameter_of(name)
    facts = parameters.get(parameter, FittedParameter())
    index = 0 if name == parameter else int(name[len(parameter) + 1:-1])
    return dict(
        name=name, parameter=parameter, title=facts.title, item=facts.item,
        owner=facts.owner, state=setting.state, tie=setting.tie,
        unit=facts.unit, period=facts.period,
        definition='relativistic' if facts.is_sky_velocity else None,
        radius=None if facts.radii is None else facts.radii[index],
        start=setting.start if has_start else None, limits=setting.limits)


def _settings_of(
        params: Mapping[str, Any], names: Collection[str]
) -> dict[str, _Setting]:
    """
    Return what sets each of some elements, by name. An element that the
    section `params` of the recipe does not mention is fixed.
    """
    settings = dict.fromkeys(names, _Setting('fixed'))
    descs = _descs_of(names)
    try:
        elements, _ = parse_properties(params.get('properties') or {}, descs)
    except MISTAKES:
        return settings
    # In a parameter with a mode, the start and the limits do not apply
    # to the values themselves
    coded = params.get('modes') or {}
    for key, element in elements.items():
        if (own := parse_key(key, descs)) is None:
            continue
        its_names = element_names(own.name, own.indices)
        each = element if isinstance(element, list) \
            else [element] * len(its_names)
        settings.update(
            (name, _setting_of(one, own.name in coded))
            for name, one in zip(its_names, each, strict=True))
    return settings


def _setting_of(element: Any, is_coded: bool) -> _Setting:
    """
    Return what sets an element, from the element as the library read
    it.
    """
    match element:
        case FreeElement() if is_coded:
            return _Setting('free', limits=Limits(min=None, max=None))
        case FreeElement():
            given = element.dump()
            return _Setting(
                'free', start=given.get('value'),
                limits=Limits(min=given.get('min'), max=given.get('max')))
        case Tied(expr=expression):
            return _Setting('tied', tie=expression)
        case Transformed():
            return _Setting('tied')
        case Solved():
            return _Setting('solved')
    return _Setting('fixed')


def _descs_of(names: Iterable[str]) -> dict[str, ParamDesc]:
    """
    Return descriptions of the parameters that some elements belong to.
    The descriptions have only the sizes of the parameters. This is
    enough to read the properties of a recipe, also if the recipe can no
    longer be set up.
    """
    sizes = Counter(_parameter_of(name) for name in names)
    scalars = set(names)
    return {
        name: ParamScalarDesc() if name in scalars else ParamVectorDesc(size)
        for name, size in sizes.items()}


def _parameter_of(element: str) -> str:
    """Return the name of the parameter of an element."""
    return element.partition('[')[0]
