"""
Tests for what every fitter says of itself: its configuration, what it
gives and needs, and how long it is.
"""

import inspect

import pytest

from gbkfit.config import InputErrors, error_message
from gbkfit.driver import DriverHost
from gbkfit.fitting import FitterInfo, fitter_parser
from gbkfit.fitting.fitters.grid import FitterGrid
from gbkfit.params import (
    FreeElement, ParamScalarDesc, ParamSpace, ParamVectorDesc)
from support.fits import (
    TRUE, bounded_properties, mock_objective, prior_properties)


def test_fitter_configs_round_trip():
    # The fitters whose libraries are installed
    for type_ in fitter_parser.registered_classes():
        info = dict(type=type_)
        if type_ == 'multistart':
            info['local'] = dict(type='scipy.least_squares')
        dumped = fitter_parser.dump(fitter_parser.load(info))
        assert fitter_parser.dump(fitter_parser.load(dumped)) == dumped


def test_fitters_say_what_they_are_give_and_need():
    # Asked of their classes; the properties they read are those of
    # free elements, and their fits check what they need
    known = set(inspect.signature(FreeElement).parameters)
    for cls in fitter_parser.registered_classes().values():
        assert isinstance(cls.info, FitterInfo)
        if cls.info.fit_param_class is not None:
            assert set(cls.info.fit_param_class.properties) <= known
    evidence = sorted(
        type_ for type_, cls in fitter_parser.registered_classes().items()
        if 'evidence' in cls.info.gives)
    assert evidence == [
        'dnest4', 'dynesty.dynamic', 'dynesty.static', 'nautilus',
        'ultranest']
    objective = mock_objective(DriverHost())
    one_free = ParamSpace.from_properties(
        objective.pdescs(), bounded_properties() | dict(
            xpos=0, ypos=0, posa=40, incl=55, rpt_a=1))
    with pytest.raises(ValueError, match="at least 2 free elements"):
        fitter_parser.load(dict(type='nautilus')).load_fit_params(one_free)


def test_fitters_of_a_fixed_length_say_how_far_they_are():
    # A grid in points, emcee in steps: their ends reported, then the
    # uncertainty without them
    objective = mock_objective(DriverHost())
    properties = TRUE | dict(
        posa=dict(min=36, max=44, n=3), incl=dict(min=50, max=60, n=4))
    params = ParamSpace.from_properties(objective.pdescs(), properties)
    reports = []
    FitterGrid(batch=5).fit(objective, params, [reports.append])
    assert (12, 12, 'points') in [(r.done, r.total, r.unit) for r in reports]
    assert all(r.done is None for r in reports if r.stage == 'uncertainty')
    pytest.importorskip('emcee')
    params = ParamSpace.from_properties(
        objective.pdescs(), prior_properties())
    reports = []
    fitter_parser.load(dict(type='emcee', nwalkers=16, nsteps=30)).fit(
        objective, params, [reports.append])
    assert (30, 30, 'steps') in [(r.done, r.total, r.unit) for r in reports]


@pytest.mark.parametrize('config, models', [
    # The model at new values, and one or two for each derivative
    (dict(type='scipy.least_squares'), 7),
    (dict(type='scipy.least_squares', jac='3-point'), 13),
    (dict(type='lmfit.least_squares'), 7),
    # One of each walker
    (dict(type='emcee', nwalkers=40), 40),
    (dict(type='dynesty.static'), None)])
def test_fitters_say_how_many_models_a_step_evaluates(config, models):
    assert fitter_parser.load(config).step_models(6) == models


def test_each_free_element_that_a_fitter_cannot_take_is_a_problem():
    # At its key and the option it lacks; the elements of a vector once
    pdescs = dict(
        a=ParamScalarDesc(), b=ParamScalarDesc(min=0), c=ParamVectorDesc(3))
    params = ParamSpace.from_properties(pdescs, dict(
        a=dict(value=1, min=0, max=2), b=dict(value=1), c=dict(value=1)))
    with pytest.raises(InputErrors) as error:
        fitter_parser.load(dict(type='grid', n=3)).load_fit_params(params)
    message = "a grid needs option '{}'"
    assert error_message(error.value) == '; '.join([
        f"b.max: {message.format('max')}", f"c.min: {message.format('min')}",
        f"c.max: {message.format('max')}"])
