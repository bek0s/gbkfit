"""
Tests for the pixel weights of the data of observations: functions of
the azimuth of each pixel in the plane of a disk.
"""

import numpy as np
import pytest

import gbkfit.params
from gbkfit.dataset import Data, DatasetPixelSpectra
from gbkfit.driver import DriverHost
from gbkfit.grid import SpectralAxis, make_grid
from gbkfit.model import Extras, galaxy_parser
from gbkfit.objective import Likelihoods, Objective
from gbkfit.observation import (
    ObservationGroup, ObservationPixelSpectra, WeightAzimuthPower,
    WeightAzimuthRange, Weights)
from gbkfit.observation.sky.weights import WeightsPlan
from support.models import config_group_plan


def test_weight_functions():
    theta = np.radians([0, 45, 80, 90, 100, 180, 270])
    np.testing.assert_allclose(
        WeightAzimuthPower(2).weight(theta), np.cos(theta) ** 2, atol=1e-15)
    np.testing.assert_allclose(
        WeightAzimuthPower(1, axis='major').weight(theta),
        np.abs(np.sin(theta)), atol=1e-15)
    # No weight within 20 degrees of the minor axis, on either side
    np.testing.assert_array_equal(
        WeightAzimuthRange(20).weight(theta), [1, 1, 0, 0, 0, 1, 0])


def config(driver, observable, weights, component=None):
    """
    A configuration of a spectral cube of a thin disk 'gas' of a flat
    rotation curve, with the given weights.
    """
    gas = component or dict(
        type='line_thin_disk', name='gas', rnodes=list(range(0, 12)),
        rptraits=dict(type='gauss'),
        vptraits=dict(type='uniform', direction='tan'),
        dptraits=dict(type='uniform'))
    return dict(
        driver=dict(type=driver.type()),
        galaxies=[dict(components=[gas])],
        observations=[(observable or {}) | dict(pixel_weights=weights)])


PROPERTIES = dict(
    gas_vsys=0, gas_xpos=1, gas_ypos=-2, gas_posa=30, gas_incl=60,
    gas_rpt_a=1, gas_rpt_s=4, gas_vpt_vt=100, gas_dpt_a=20)


def test_weights_follow_the_plane_of_the_disk(driver):
    # Weights |cos(theta)| of the azimuth in the plane of the disk:
    # those of the line-of-sight velocity of a flat rotation curve,
    # v sin(incl) |cos(theta)|, as the disk kernels make it
    plan = config_group_plan(config(
        driver,
        dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            spectral=dict(size=21, step=20, convention='relativistic')),
        dict(component='gas', traits=dict(type='azimuth_power', power=1))))
    params = gbkfit.params.ParamSpace.from_properties(
        plan.group().pdescs(), PROPERTIES).evaluate()
    extra = Extras()
    weights = plan.model_h(params, extra)[0]['spectra'].weights
    velocity = extra.get('vdata', component='gas').data
    disk = np.isfinite(velocity)
    assert disk.sum() > 100
    np.testing.assert_allclose(
        weights[0][disk],
        np.abs(velocity[disk]) / (100 * np.sin(np.radians(60))),
        atol=1e-5)
    # The same in every channel
    np.testing.assert_array_equal(weights, weights[:1].repeat(21, axis=0))


def test_the_weights_of_a_slit_are_those_of_its_row(driver):
    # The slit along the central row of the cube
    spectral = dict(size=21, step=20, convention='relativistic')
    weights = dict(
        component='gas', traits=dict(type='azimuth_power', power=1))
    cube, slit = (
        config_group_plan(config(driver, observable, weights))
        for observable in (
            dict(type='pixel_spectra', size=[24, 25], step=[1, 1],
                 spectral=spectral),
            dict(type='slit_spectra', size=[24], step=[1], slit_pa=-90,
                 spectral=spectral)))
    params = gbkfit.params.ParamSpace.from_properties(
        cube.group().pdescs(), PROPERTIES).evaluate()
    expected, actual = (
        plan.model_h(params)[0]['spectra'].weights for plan in (cube, slit))
    assert expected[:, 12, :].min() < 0.1 and expected[:, 12, :].max() > 0.9
    np.testing.assert_allclose(
        np.broadcast_to(actual, (21, 24)),
        np.broadcast_to(expected[:, 12, :], (21, 24)), atol=1e-5)


def test_weights_are_worked_out_again_only_as_the_disk_turns(
        driver, monkeypatch):
    # Not for each evaluation: only when the values of the parameters of
    # the plane of the disk change; and smoothed with the model, they
    # are the same at each evaluation
    calls = []
    weight = Weights.weight

    def counted(self, *args):
        calls.append(args)
        return weight(self, *args)
    monkeypatch.setattr(Weights, 'weight', counted)
    info = config(
        driver,
        dict(
            type='pixel_spectra', size=[24, 24], step=[1, 1],
            smooth_weights=True,
            spectral=dict(size=21, step=20, convention='relativistic')),
        dict(component='gas', traits=dict(type='azimuth_power', power=1)))
    info['observations'][0]['instrument'] = dict(
        psf=dict(type='gauss', sigma=1.5))
    plan = config_group_plan(info)
    weights = []
    for changed in (dict(), dict(gas_rpt_s=5), dict(gas_posa=50)):
        params = gbkfit.params.ParamSpace.from_properties(
            plan.group().pdescs(), PROPERTIES | changed).evaluate()
        weights.append(plan.model_h(params)[0]['spectra'].weights)
    assert len(calls) == 2
    np.testing.assert_array_equal(weights[1], weights[0])
    assert not np.allclose(weights[2], weights[0])


def test_a_warp_across_north_is_weighted_at_the_mean_direction():
    # Of nodes at 350 to 20 degrees: in the plane of a flat disk at
    # their circular mean, about 5 (it was at their arithmetic mean, 95,
    # which swaps the major and the minor axis)
    driver = DriverHost()
    plan = WeightsPlan(
        Weights('gas', WeightAzimuthPower(2)),
        dict(xpos='x', ypos='y', posa='pa', incl='i'),
        make_grid((16, 16), 1), driver, np.dtype(np.float64))

    def weights(posa):
        wcube = driver.mem_alloc_d((1, 16, 16), np.float64)
        plan.evaluate(dict(x=0.5, y=-1.0, pa=posa, i=60.0), wcube)
        return wcube.copy()
    nodes = np.array([350.0, 0, 10, 20])
    mean = np.degrees(np.arctan2(
        np.sin(np.radians(nodes)).sum(), np.cos(np.radians(nodes)).sum()))
    assert mean == pytest.approx(5, abs=0.1)
    np.testing.assert_allclose(weights(nodes), weights(mean), atol=1e-12)
    assert not np.allclose(weights(nodes), weights(95.0), atol=0.1)


@pytest.mark.parametrize('incl', [40, 70])
def test_weights_are_normalised_over_the_values_compared(driver, incl):
    # Data one error below the model, half of them masked: each residual
    # is 1 before the weights, so the chi-square is the sum of the
    # squares of the weights over the unmasked values, which the
    # comparison makes their number at any inclination (unnormalised, it
    # would fall as the disk turns its pixels towards the minor axis)
    values = PROPERTIES | dict(gas_incl=incl)
    gas = config(driver, None, None)['galaxies']
    size, step = (24, 24, 21), (1, 1, 20)

    def plan(data, mask):
        dataset = DatasetPixelSpectra(
            Data(data, error=np.ones_like(data), mask=mask), step=step[:2],
            spectral=SpectralAxis(step=step[2], convention='relativistic'))
        plan_ = ObservationGroup(
            galaxy_parser.load(gas), [ObservationPixelSpectra.from_data(
                dataset,
                pixel_weights=Weights('gas', WeightAzimuthPower(2)))]
        ).plan(driver)
        return plan_, dataset
    blank, _ = plan(np.zeros(size[::-1]), None)
    params = gbkfit.params.ParamSpace.from_properties(
        blank.group().pdescs(), values)
    model = blank.model_h(params.evaluate())[0]['spectra'].data
    mask = np.random.default_rng(1).random(model.shape) < 0.5
    masked, dataset = plan(model - 1, mask)
    objective = Objective(masked, Likelihoods(masked.group(), [dataset]))
    assert objective.chi2(params.evaluate()) \
        == pytest.approx(np.count_nonzero(mask), rel=1e-4)


@pytest.mark.parametrize('observable, component, message', [
    (dict(
        type='pixel_moments', size=[24, 24], method='gauss_fit',
        spectral=dict(convention='relativistic')), None,
     "gauss_fit does not support pixel_weights"),
    (dict(
        type='pixel_spectra', size=[24, 24],
        spectral=dict(size=21, convention='relativistic')),
     dict(type='line_point', name='gas', kinematics=dict(type='gauss')),
     "pixel weights need the plane of a disk")])
def test_weights_are_checked(driver, observable, component, message):
    weights = dict(
        component='gas', traits=dict(type='azimuth_range', half_width=20))
    with pytest.raises(ValueError, match=message):
        config_group_plan(config(driver, observable, weights, component))
