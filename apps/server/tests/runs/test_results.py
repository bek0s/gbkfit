"""
The value and the error that are quoted for each quantity of a fit.
"""

import dataclasses
import pathlib

import numpy as np
import pytest

import gbkfit.outputs
from gbkfit.fitting import Bootstrap, FitResult, Posterior
from gbkfit_server.runs.results import (
    Limits,
    fit_result_of,
    read_result,
    warnings_of,
)

from fit_results import fit_result


# The fit of a disk has two free parameters, one tied to another, and
# one fixed
PROPERTIES = dict(
    posa=dict(value=10, min=0, max=360), size=dict(value=1, min=0),
    height='size / 5', xpos=3)
BEST = dict(posa=0.4, size=4.0, height=0.8, xpos=3.0)
STD = dict(posa=2.0, size=0.5)
FIT = fit_result(PROPERTIES, BEST, STD, dict(posa=360.0))


@pytest.fixture
def folder(tmp_path):
    """The folder of a run."""
    return tmp_path / 'run'


def written(folder, **changes):
    """
    Write the result of a fit with the library. Return it as the library
    reads it, and as the server gives it.
    """
    with gbkfit.outputs.create(str(folder), 'fit') as writer:
        dataclasses.replace(FIT, **changes).write(writer)
    run = gbkfit.outputs.open(str(folder))
    return FitResult.read(run), fit_result_of(
        read_result(run), {}, {}, has_start='posterior' not in changes)


def of(solution=None, **changes):
    """
    Return the values of the fit by name. `changes` are changes of the
    result, and `solution` has changes of its best solution.
    """
    given = FIT.info()
    best = given['solutions'][0] | (solution or {})
    return {
        value.name: value for value in fit_result_of(
            given | changes | dict(solutions=[best]), {}, {},
            has_start='posterior' not in changes).values}


def test_a_least_squares_fit_is_quoted_by_its_covariance(folder):
    theirs, result = written(folder)
    best, posa = theirs.best(), result.values[0]
    assert (posa.value, posa.estimate, posa.best_fit) == (
        best.elements['posa'], 'best_fit', 0.4)
    assert (posa.error.kind, posa.error.below, posa.error.above) == (
        'covariance', *[best.covariance.std['posa']] * 2)
    assert posa.error.counts_beam and posa.error.is_scaled
    assert posa.error.unscaled == best.covariance.raw_std['posa']


def test_a_sampler_is_quoted_by_the_median_and_68_percent(folder):
    # The samples have weights. The angles lie on both sides of north,
    # up to 3 degrees apart.
    samples = np.array([
        [359, 4.0, 0.8, 3], [1, 4.5, 0.9, 3], [0, 5.0, 1.0, 3],
        [358, 9.0, 1.8, 3]])
    theirs, result = written(folder, posterior=Posterior(
        tuple(BEST), samples, np.array([1, 1, 2, 0.1]), False,
        dict(posa=360.0)))
    summary = theirs.posterior.summary()
    for value in result.values[:2]:
        low, median, high = summary[value.name]
        assert (value.value, value.estimate) == (median, 'median')
        assert (value.error.below, value.error.above) == (
            median - low, high - median)
        assert value.error.kind == 'posterior'
        assert not value.error.counts_beam and value.start is None
    posa = result.values[0]
    assert posa.best_fit == 0.4 and posa.period == 360
    assert 0 < posa.error.below + posa.error.above < 3
    # A parameter that is not free has the value of the best solution
    assert (result.values[2].value, result.values[2].error) == (0.8, None)


def test_a_bootstrap_is_quoted_by_its_spread_about_the_best_fit(folder):
    samples = np.array([
        [359, 4.0, 0.8, 3], [1, 4.5, 0.9, 3], [0, 5.0, 1.0, 3]])
    posterior = Posterior(
        tuple(BEST), samples, None, False, dict(posa=360.0))
    theirs, result = written(folder, posterior=posterior, bootstrap=Bootstrap(
        tuple(BEST), samples, np.ones(3, bool), ('no light',), {},
        dict(posa=360.0)))
    for value in result.values[:2]:
        spread = theirs.bootstrap.std()[value.name]
        assert (value.value, value.estimate) == (
            theirs.best().elements[value.name], 'best_fit')
        assert (value.error.kind, value.error.below) == ('bootstrap', spread)
    assert result.values[0].error.below == pytest.approx(0.82, abs=0.2)
    assert (result.bootstrap.nsamples, result.bootstrap.nfailed) == (3, 1)


def test_four_values_without_the_same_error_say_why():
    # One is not constrained, one is at its limit, one is tied and one
    # is fixed
    values = of(
        warnings=[
            dict(kind='unconstrained', message='', elements=['posa']),
            dict(kind='limits', message='', elements=['size'])],
        solution=dict(
            elements=BEST | dict(size=0.0), free=dict(posa=0.4, size=0.0),
            covariance=dict(
                std=dict(posa=None, size=0.5), raw_std={},
                unconstrained=['posa'], scaled=True)))
    said = {
        name: (value.state, value.error is None, value.is_constrained,
               value.at_limit, value.tie) for name, value in values.items()}
    assert said == dict(
        posa=('free', True, False, None, None),
        size=('free', False, True, 'min', None),
        height=('tied', True, True, None, 'size / 5'),
        xpos=('fixed', True, True, None, None))
    # The range has only a lower limit
    assert values['size'].limits == Limits(min=0, max=None)
    assert values['xpos'].limits is None and values['xpos'].start is None


def test_the_error_of_independent_pixels_is_told_if_it_is_another():
    def unscaled(**raw):
        values = of(dict(covariance=dict(std=STD, scaled=False, **raw)))
        return [values[name].error.unscaled for name in STD]

    assert unscaled(raw_std=dict(posa=0.1, size=0.49)) == [0.1, None]
    assert unscaled() == [None, None]


def test_a_value_that_did_not_move_is_still_at_its_start():
    def unmoved(**starts):
        values = of(params=dict(properties={
            name: dict(value=start) for name, start in starts.items()}))
        return [name for name in STD if values[name].is_unmoved]

    assert unmoved(posa=0.4, size=1) == ['posa']
    # A value near its start has moved. If no value has moved at all, no
    # single one is marked.
    assert unmoved(posa=0.4001, size=1) == []
    assert unmoved(posa=0.4, size=4) == []


def test_the_elements_of_a_vector_have_each_their_setting():
    free = {f'v[{i}]': 80.0 + i for i in range(4)}
    values = of(
        params=dict(properties={
            'v[0]': 80, 'v[1:3]': {'*value': [70, 75], 'min': 0},
            'v[3]': dict(value=9, prior=dict(type='gauss', mean=1, std=1))}),
        solution=dict(
            elements=free, free={k: free[k] for k in list(free)[1:]},
            covariance=None))
    assert [value.state for value in values.values()] == [
        'fixed', 'free', 'free', 'free']
    assert [value.start for value in values.values()] == [None, 70, 75, 9]
    assert [value.parameter for value in values.values()] == ['v'] * 4


def test_an_offset_has_no_limits_of_its_value():
    # The fit varies the offsets from the first element, and a value is
    # the sum
    values = of(
        params=dict(
            properties=dict(v=dict(value=1, min=-5, max=5)),
            modes=dict(v=dict(type='offsets', origin=0))),
        solution=dict(
            elements={'v[0]': 80.0, 'v[1]': 83.0},
            free={'v[0]': 80.0, 'v[1]': 3.0}, covariance=dict(
                std={'v[0]': 1, 'v[1]': 0.5},
                element_std={'v[0]': 1, 'v[1]': 1.1}, scaled=False)))
    assert values['v[1]'].value == 83
    assert values['v[1]'].limits == Limits(min=None, max=None)
    assert (values['v[1]'].start, values['v[1]'].is_unmoved) == (None, False)


def test_a_result_of_an_older_version_says_what_it_kept():
    result = FIT.info()
    del result['warnings'], result['beam_pixels']
    result |= dict(success=False, message='too many evaluations')
    result['solutions'][0]['covariance'] = dict(
        std=STD, unconstrained=['posa'], at_bounds=['size'])
    assert [
        (warning.kind, warning.message) for warning in warnings_of(result)
    ] == [
        ('not_converged', "it did not converge: too many evaluations"),
        ('unconstrained', "the data do not constrain posa"),
        ('limits', "at a limit: size")]
    given = fit_result_of(result, {}, {}, has_start=True)
    assert given.values[1].at_limit == 'min'
    # The errors treat every pixel as independent
    assert not given.values[1].error.counts_beam
    assert given.beam_pixels is None


def test_the_errors_of_a_posterior_are_too_small_with_a_beam(folder):
    # A posterior treats every pixel as independent. A covariance and a
    # bootstrap take the beam into account.
    samples = np.array([
        [359, 4.0, 0.8, 3], [1, 4.5, 0.9, 3], [0, 5.0, 1.0, 3]])
    sampled = Posterior(tuple(BEST), samples, None, False, dict(posa=360.0))

    def warned(**changes):
        _, result = written(folder / str(len(changes)), **changes)
        return [warning.message for warning in result.warnings]
    assert warned() == []
    assert warned(posterior=sampled) == [
        "its errors are about 2 times too small: they count each pixel as "
        "independent, but a beam covers 4 (those of a bootstrap are not)"]
    assert warned(posterior=sampled, bootstrap=Bootstrap(
        tuple(BEST), samples, np.ones(3, bool), (), {},
        dict(posa=360.0))) == []


def test_the_errors_of_an_older_covariance_are_too_small_with_a_beam():
    # This version already stored the size of the beam, but did not use
    # it for the errors
    def warned(result):
        said = fit_result_of(result, {}, {}, has_start=True).warnings
        assert said == warnings_of(result)
        return [warning.kind for warning in said]
    result = FIT.info()
    assert warned(result) == []
    del result['solutions'][0]['covariance']['raw_std']
    assert warned(result) == ['small_errors']
    # Without errors there is no warning about them
    result['solutions'][0]['covariance'] = None
    assert warned(result) == []


def test_a_result_that_cannot_be_read_says_so(folder):
    written(folder)
    run = gbkfit.outputs.open(str(folder))
    pathlib.Path(folder, 'fit/result.json').write_text(
        '{"fitter"', encoding='utf-8')
    with pytest.raises(ValueError, match='its result cannot be read'):
        read_result(run)
