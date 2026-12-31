"""
Tests of the sky background of images (see ObservationPixelBrightness):
constant or a plane; fixed, free, or solved by the objective.
"""

import numpy as np
import pytest
from astropy import units as u

from gbkfit.config import InputError
from gbkfit.dataset import Data, DatasetPixelBrightness
from gbkfit.instrument import ImageInstrument, PSFGauss
from gbkfit.model import galaxy_parser
from gbkfit.objective import Likelihoods, Objective, solvable
from gbkfit.observation import (
    NoisePoisson, ObservationGroup, ObservationPixelBrightness, draw_mocks,
    observation_parser)
from gbkfit.params import ParamSpace


SIZE = (24, 20)
STEP = 0.5
GALAXY = dict(components=dict(
    type='continuum_spheroid', profile=dict(type='sersic'),
    shape=dict(type='flattened'), rmax=30))
PARAMS = dict(xpos=0.3, ypos=-0.2, posa=30, incl=60, q=0.7, ie=2, re=1.5, n=2)
SKY = dict(obs_background=0.4, obs_background_dx=0.02, obs_background_dy=-0.05)
FLAT = dict(type='gauss', mean=0, std=100)


def group_plan(driver, dataset=None, **options):
    """The plan of an image of a bulge, of the observation 'obs'."""
    options = dict(
        name='obs', instrument=ImageInstrument(psf=PSFGauss(0.6))) | options
    observation = (
        ObservationPixelBrightness(SIZE, STEP, **options) if dataset is None
        else ObservationPixelBrightness.from_data(dataset, **options))
    return ObservationGroup(
        [galaxy_parser.load(GALAXY)], [observation]).plan(driver)


def image(plan, **values):
    """The model image of a plan, at PARAMS and the given values."""
    params = ParamSpace.from_properties(
        plan.group().pdescs(), PARAMS | values)
    return plan.model_h(params.evaluate())[0]['brightness'].data


def plane():
    """The background of the parameters SKY."""
    x, y = (STEP * (np.arange(n) - (n - 1) / 2) for n in SIZE)
    level, dx, dy = SKY.values()
    return level + dx * x + dy * y[:, None]


@pytest.mark.parametrize('options', [
    dict(), dict(median_size=3), dict(flux_scale='one'),
    dict(oversampling=(2, 2), rpix=(-100, 40), rota=30)])
def test_the_background_is_added_to_the_image(driver, options):
    # As the image records it: neither the PSF nor the flux scale
    # changes it, and its level is that at the centre of the image,
    # wherever the reference pixel is
    values = dict(obs_flux_scale=3) if 'flux_scale' in options else {}
    dark = image(group_plan(driver, **options), **values)
    constant = image(
        group_plan(driver, background='constant', **options),
        obs_background=-0.4, **values)
    np.testing.assert_allclose(constant, dark - 0.4, atol=1e-6)
    tilted = image(
        group_plan(driver, background='plane', **options), **SKY, **values)
    np.testing.assert_allclose(tilted, dark + plane(), atol=1e-6)


def test_the_background_and_the_light_are_solved_together(driver):
    # Data of a bulge on a plane: the solved values are those it was
    # made of, at an evaluation of other ones
    truth = image(group_plan(driver, background='plane'), **SKY)
    dataset = DatasetPixelBrightness(
        Data(truth, error=np.full_like(truth, 1e-3)), step=STEP)
    plan = group_plan(driver, dataset, background='plane')
    likelihoods = Likelihoods(plan.group(), [dataset])
    solve = dict(solve=FLAT)
    params = ParamSpace.from_properties(
        plan.group().pdescs(), PARAMS | dict(ie=solve) | dict.fromkeys(
            SKY, solve))
    found = Objective(plan, likelihoods, params.solves()).evaluate(
        params.evaluate())
    assert found.solved == pytest.approx(dict(ie=2) | SKY, abs=1e-4)


def test_a_flux_scale_is_not_solved_with_a_background(driver):
    # The model is then not the flux scale times that of a scale of 1
    truth = image(group_plan(driver))
    dataset = DatasetPixelBrightness(
        Data(truth, error=np.full_like(truth, 1e-3)), step=STEP)
    group = group_plan(
        driver, dataset, background='constant', flux_scale='one').group()
    answer = solvable(group, Likelihoods(group, [dataset]))['obs_flux_scale']
    assert 'the model has a sky background' in answer


def test_the_background_has_noise(driver):
    # The photons of the sky are counted as those of the galaxy
    plan = group_plan(
        driver, background='constant', noise=NoisePoisson(gain=100))
    params = ParamSpace.from_properties(
        plan.group().pdescs(), PARAMS | dict(obs_background=50))
    ((mock,),) = draw_mocks(plan, params.evaluate(), seed=1)
    model = image(plan, obs_background=50)
    np.testing.assert_allclose(
        mock['brightness'].error(), np.sqrt(model / 100), rtol=1e-5)
    assert np.std(mock['brightness'].data() - model) \
        == pytest.approx(np.sqrt(model.mean() / 100), rel=0.1)


def test_the_parameters_of_the_background(driver):
    # In the unit of the data, and of the name of the observation
    dataset = DatasetPixelBrightness(
        Data(np.ones(SIZE[::-1]), unit='mJy/arcsec2'), step=STEP)
    observation = group_plan(driver, dataset, background='plane') \
        .group().observations()[0]
    units = {name: u.Unit(desc.unit()) for name, desc
             in observation.pdescs().items()}
    level = u.mJy / u.arcsec ** 2
    assert units == dict(zip(
        SKY, [level, level / u.arcsec, level / u.arcsec]))
    assert observation.background_params() == tuple(SKY)
    assert ObservationPixelBrightness(SIZE).background_params() == ()
    with pytest.raises(InputError, match='needs a name'):
        ObservationPixelBrightness(SIZE, background='constant')
    info = ObservationPixelBrightness(
        SIZE, background='plane', name='obs').dump()
    assert info['background'] == 'plane'
    assert observation_parser.load(info).dump() == info
