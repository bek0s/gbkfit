"""
The results of the fits: each value of the best solution, with the one
error that it is quoted by, and how good the solution is.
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


# The fewest pixels of a beam that make errors that do not count it too
# small
_LEAST_BEAM = 2


class Limits(Model):
    """The limits that a value was fitted in; null: none on a side."""
    min: float | None
    max: float | None


class FittedElement(Model):
    """An element of a parameter of a fit, and what sets it."""
    name: str
    """E.g. 'disk_vpt_vt[3]'."""
    parameter: str
    """E.g. 'disk_vpt_vt'."""
    title: str | None
    """null: a derived value has none."""
    item: str
    """
    The galaxy, the lens or the observation it is of, by its name; empty
    if that has none.
    """
    owner: OptionPath
    """The option of the recipe that makes it; empty if none does."""
    state: Literal['free', 'fixed', 'tied', 'solved', 'derived']
    tie: str | None
    """The expression that ties it to others; null: none does."""
    unit: Unit
    definition: Literal['relativistic'] | None
    """null: it is not a velocity along the line of sight."""
    period: float | None
    """What its values repeat after; null: they do not."""
    radius: float | None
    """That of its ring, arcsec; null: it is of none."""
    start: float | None
    """
    Where its fit started; null: it is not free, or its fitter has no
    start.
    """
    limits: Limits | None
    """null: it is not free. Those of an offset are not of its value."""


class ResultValue(FittedElement):
    """A value of a result, with the one error it is quoted by."""
    value: float | None
    """null: it is not finite."""
    estimate: EstimateKind
    best_fit: float | None
    """The value in the best solution, which a median is not."""
    error: FitError | None
    """null: none is known, or it is fixed, tied or solved."""
    is_constrained: bool
    """
    false: the data say nothing of it, alone or with others, and it has
    no error.
    """
    at_limit: Literal['min', 'max'] | None
    """The limit that its fit ended at; null: neither."""
    is_unmoved: bool
    """Whether its fit left it at its start, though others moved."""


class FitStatistics(Model):
    """How good the best solution is; null: not defined."""
    chi2: float | None
    npoints: int
    nfitted: float
    """The number of quantities that were fitted."""
    dof: float
    reduced_chi2: float | None
    log_likelihood: float | None
    log_prior: float | None
    aic: float | None
    bic: float | None
    aicp: float | None


class Evidence(Model):
    """What a nested sampler finds, by its natural logarithm."""
    log_z: float
    log_z_error: float | None
    """null: its fitter gives none."""


class Bootstrap(Model):
    """The refits of a bootstrap."""
    nsamples: int
    """Those that found a solution."""
    nfailed: int


class FitResult(Model):
    """The result of a fit."""
    values: tuple[ResultValue, ...]
    """As the library orders them, then those derived of them."""
    statistics: FitStatistics
    warnings: tuple[FitWarning, ...]
    """The worst first."""
    has_converged: bool
    message: str
    """That of the fitter."""
    nevals: int
    elapsed: float
    beam_pixels: float | None
    """
    The pixels that the widest beam of the data covers, of those that
    the fit counts as independent; null: none does.
    """
    evidence: Evidence | None
    """null: it is not of a nested sampler."""
    bootstrap: Bootstrap | None
    """null: it has none."""


def read_result(run: gbkfit.outputs.Run) -> dict[str, Any] | None:
    """
    Read the result of a run as the library writes it; None if it has
    none, or one without a solution.

    Raises
    ------
    OSError, ValueError
        If it cannot be read.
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
    Return what is wrong with a result, and last, with its errors: that
    some count each pixel as independent (see FitError), though a beam
    covers several.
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
    """Return the pixels of the widest beam (see FitResult)."""
    return max(
        (n for n in result.get('beam_pixels', ()) if n is not None),
        default=None)


def _warnings_of_fit(result: Mapping[str, Any]) -> tuple[FitWarning, ...]:
    """
    Return what the library says is wrong with a result; of one of an
    older version, what it kept of it.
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
    """What sets an element: see FittedElement."""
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
        Its section of parameters.
    parameters : Mapping
        What the library says of them, by name.
    has_start : bool
        Whether its fitter starts at their values: a sampler does not.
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
        As the library writes it (see read_result).
    params : Mapping
        The section of parameters of its recipe.
    parameters : Mapping
        What the library says of them, by name; without it, a value has
        no title and no ring.
    has_start : bool
        Whether its fitter starts at their values (see fitted_elements).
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
    Return the value and the error of each free element of a result, and
    of each derived value, by name.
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
    Return the value and the error of a free element, or of a derived
    value, of its value in the best solution.
    """
    best = result['solutions'][0]
    covariance = best.get('covariance') or {}
    errors = covariance.get('std', {}) if name in best['free'] \
        else covariance.get('derived_std', {})
    # Those of an older version count each pixel as independent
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
    Return the free elements that stayed at their starts, to their
    rounding: the model does not change with them, by a step of the
    fitter. None if all did: the fit did not go anywhere.
    """
    unmoved = {
        name for name, value in free.items()
        if (start := settings[name].start) is not None
        and abs(value - start) <= 1e-9 * abs(start)}
    return unmoved if len(unmoved) < len(free) else set()


def _nearest_limit(
        limits: Limits | None, value: float) -> Literal['min', 'max']:
    """Return the limit that a value is nearer to."""
    def distance(limit: float | None) -> float:
        return math.inf if limit is None else abs(value - limit)
    return 'min' if limits is None \
        or distance(limits.min) <= distance(limits.max) else 'max'


def _facts_of(
        name: str, setting: _Setting,
        parameters: Mapping[str, FittedParameter], has_start: bool
) -> dict[str, Any]:
    """Return what is said of an element (see FittedElement)."""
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
    Return what sets each of the elements of these names, by the section
    of parameters of a recipe: a number, if it does not say it.
    """
    settings = dict.fromkeys(names, _Setting('fixed'))
    descs = _descs_of(names)
    try:
        elements, _ = parse_properties(params.get('properties') or {}, descs)
    except MISTAKES:
        return settings
    # Those of a parameter with a mode are not of its values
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
    """Return what sets an element, of its element in the library."""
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
    Return descriptions of the parameters of elements, of no more than
    their sizes, to read the properties of a recipe with: also of one
    that can no longer be set up.
    """
    sizes = Counter(_parameter_of(name) for name in names)
    scalars = set(names)
    return {
        name: ParamScalarDesc() if name in scalars else ParamVectorDesc(size)
        for name, size in sizes.items()}


def _parameter_of(element: str) -> str:
    """Return the parameter of an element, by their names."""
    return element.partition('[')[0]
