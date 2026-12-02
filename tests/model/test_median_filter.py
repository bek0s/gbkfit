"""
Tests of the median filter of observations (option median_size): the
model is smoothed on the sky as the data were.
"""

import numpy as np
import pytest
import scipy.ndimage

from gbkfit.grid import SpectralAxis
from gbkfit.model import Extras, galaxy_parser
from gbkfit.observation import (
    ObservationGroup, ObservationPixelBrightness, ObservationPixelMoments,
    ObservationPixelSpectra, observation_parser)
from gbkfit.params import ParamSpace


def disk(role):
    """
    A thin exponential disk of the given role (line or continuum),
    rotating if it emits lines.
    """
    kinematics = dict(
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    return galaxy_parser.load(dict(components=[dict(
        type=f'{role}_thin_disk', loose=False, tilted=False,
        rnodes=list(range(0, 12)), rptraits=dict(type='exponential'))
        | (kinematics if role == 'line' else {})]))


PARAMS = dict(
    xpos=0.3, ypos=-0.6, posa=30, incl=60, rpt_a=1, rpt_s=3, vsys=0,
    vpt_rt=2, vpt_vt=150, dpt_a=20)


def model(driver, observation, galaxy, item, out_extra=None):
    """The model data of an item of an observation of a galaxy."""
    group = ObservationGroup(galaxy, observation)
    params = ParamSpace.from_properties(group.pdescs(), {
        key: value for key, value in PARAMS.items()
        if key in group.pdescs()}).evaluate()
    return group.plan(driver).model_h(params, out_extra)[0][item].data


def zero_padded_median(data, size):
    """
    The median filter on the sky, channel by channel, with zero beyond.
    """
    return scipy.ndimage.median_filter(
        data, size=(1,) * (data.ndim - 2) + (size, size), mode='constant',
        cval=0.0)


def test_images_and_cubes_are_filtered_on_the_sky(driver):
    image = model(
        driver, ObservationPixelBrightness(size=(24, 20), median_size=3),
        disk('continuum'), 'brightness')
    plain = model(
        driver, ObservationPixelBrightness(size=(24, 20)), disk('continuum'),
        'brightness')
    np.testing.assert_array_equal(image, zero_padded_median(plain, 3))
    cube = model(
        driver, ObservationPixelSpectra(
            size=(24, 20), step=(1, 1),
            spectral=SpectralAxis(size=41, step=10, convention='relativistic'),
            median_size=5), disk('line'), 'spectra')
    plain = model(
        driver, ObservationPixelSpectra(
            size=(24, 20), step=(1, 1),
            spectral=SpectralAxis(
                size=41, step=10, convention='relativistic')),
        disk('line'), 'spectra')
    np.testing.assert_array_equal(cube, zero_padded_median(plain, 5))


def test_moment_maps_are_of_the_filtered_spectra(driver):
    # (the cube of the spectra, an extra output, is that of the filter)
    filtered, plain = Extras(), Extras()
    model(driver, ObservationPixelMoments(
        size=(24, 20), orders=(0, 1), median_size=3,
        spectral=SpectralAxis(convention='relativistic')),
        disk('line'), 'moment1', filtered)
    model(driver, ObservationPixelMoments(
        size=(24, 20), orders=(0, 1),
        spectral=SpectralAxis(convention='relativistic')), disk('line'),
        'moment1', plain)
    np.testing.assert_array_equal(
        filtered.get('dcube_lo').data,
        zero_padded_median(plain.get('dcube_lo').data, 3))


def test_a_median_filter_is_not_linear_and_its_noise_is_drawn(driver):
    # A median does not add (solved amplitudes of the light assume
    # models that do), and the noise of mock data goes through it: their
    # errors are the scatter of draws, about 0.41 of the noise for 3 x 3
    # pixels (not the noise itself, 2.4 times too large)
    from gbkfit.observation import MockOptions, NoiseGauss, draw_mocks
    assert ObservationPixelBrightness(size=(8, 8)).linear_in_light()
    assert not ObservationPixelBrightness(
        size=(8, 8), median_size=3).linear_in_light()
    assert not ObservationPixelSpectra(
        size=(8, 8), spectral=SpectralAxis(size=5, convention='relativistic'),
        median_size=3).linear_in_light()
    group = ObservationGroup(disk('continuum'), ObservationPixelBrightness(
        size=(24, 20), median_size=3, noise=NoiseGauss(rms=1.0)))
    params = ParamSpace.from_properties(group.pdescs(), {
        key: value for key, value in PARAMS.items()
        if key in group.pdescs()}).evaluate()
    [[mock]] = draw_mocks(
        group.plan(driver), params, MockOptions(nsamples=50, seed=1))
    error = np.nanmedian(mock['brightness'].error())
    assert error == pytest.approx(0.41, abs=0.08)


def test_the_median_size_is_an_odd_number_of_at_least_3():
    observation = ObservationPixelSpectra(
        size=(8, 8), spectral=SpectralAxis(size=5, convention='relativistic'),
        median_size=3)
    assert observation_parser.load(observation.dump()).dump() \
        == observation.dump()
    for size, error, message in (
            (1, ValueError, "at least 3"),
            (4, ValueError, "odd number of pixels"),
            (2.0, TypeError, "of type int")):
        with pytest.raises(error, match=message):
            ObservationPixelBrightness(size=(8, 8), median_size=size)
