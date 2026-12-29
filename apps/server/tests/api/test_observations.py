"""The routes that describe observations, and the parts they share."""

import numpy as np
import pytest


def test_an_observation_is_described_alone_without_data(client):
    # With the pieces it names, of the project: its problems at the
    # paths of its own options; it has no dataset, and gives its own
    # sampling
    def problems(observation):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=observation)).json()['problems']
    assert problems(dict(type='pixel_brightness', size=[4, 5])) == []
    # Each at its option: here that of the channels, of a grid of its
    # own pixels
    [problem] = problems(dict(type='pixel_spectra', size=[4, 5]))
    assert problem['severity'] == 'error' and problem['path'] == ['spectral']
    assert problem['message'].startswith("needed without data")
    [problem] = problems(dict(
        type='pixel_brightness', size=[4, 5], dataset='map'))
    assert problem['severity'] == 'error' and 'dataset' in problem['message']
    assert problems(dict(
        type='pixel_brightness', size=[4, 5],
        instrument=dict(psf='nosuch'))) == [dict(
            severity='error', path=['instrument', 'psf'],
            message="the project has no piece 'nosuch' of psfs "
                    "(psfs/nosuch.yaml or .json)")]


def test_an_observation_without_a_sampling_takes_that_of_the_data(client):
    def described(observation):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=observation)).json()
    # Neither pixels nor channels, on purpose: no problem
    cube = described(dict(type='pixel_spectra'))
    assert cube['problems'] == []
    assert set(cube['from_data']) == {
        'size', 'step', 'rpix', 'rval', 'rota', 'spectral'}
    # Its own problems stay
    [problem] = described(dict(
        type='pixel_spectra', instrument=dict(psf=dict(
            type='gauss', sigma=-1))))['problems']
    assert problem['path'] == ['instrument', 'psf', 'sigma']
    # One with a sampling of its own takes nothing from the data
    assert described(dict(
        type='pixel_brightness', size=[4, 5]))['from_data'] == []
    # A piece by name
    assert described('image') == dict(
        problems=[], from_data=[], missing_values=False)


def test_an_observation_says_if_its_model_can_have_missing_values(client):
    def missing(**options):
        return client.post('/api/v1/observations/describe', json=dict(
            project='study', observation=options)).json()['missing_values']
    # The velocity of a pixel without light; with or without pixels
    maps = dict(
        type='pixel_moments', orders=[1],
        spectral=dict(step=10, convention='radio'))
    assert missing(**maps) is True
    assert missing(**maps, size=[8, 8]) is True
    assert missing(type='pixel_spectra') is False
    # Unknown, of one that cannot be made
    assert missing(type='pixel_moments', orders=[1]) is None


def test_a_part_of_observations_is_described(client):
    def describe(family, part):
        return client.post('/api/v1/observations/parts/describe', json=dict(
            project='study', family=family, part=part)).json()
    assert describe('psf', dict(type='gauss', sigma=1.5)) == dict(
        problems=[], widths=None)
    assert describe('noise', dict(type='gauss', rms=0.01))['problems'] == []
    [problem] = describe('psf', dict(type='gauss', sigma=-2))['problems']
    assert (problem['severity'], problem['path']) == ('error', ['sigma'])
    assert problem['message'].startswith('must be greater than 0')
    # An LSF with the units of its widths, which tell what it needs to
    # be drawn (a rest, of Angstrom; the width of the channels, of the
    # Hanning smoothing's channels); none of one with an error
    assert describe('lsf', dict(type='gauss', sigma='15 km/s')) == dict(
        problems=[], widths=[dict(unit='km s-1', kind='velocity')])
    lsf = dict(type='convolution', lsfs=[
        dict(type='gauss', fwhm='2 Angstrom'), dict(type='hanning')])
    assert describe('lsf', lsf)['widths'] == [
        dict(unit='Angstrom', kind='wavelength'),
        dict(unit='pix', kind='pixels')]
    assert describe('lsf', dict(type='gauss', sigma='2 arcsec'))[
        'widths'] is None


def test_a_slit_and_regions_are_placed_on_the_sky(client):
    def sampling(**observation):
        return client.post('/api/v1/observations/sampling', json=dict(
            project='study', observation=dict(
                spectral=dict(size=10, step=10, convention='radio'),
                **observation))).json()

    # Its middle, 4 arcsec along it from its reference pixel, to the
    # north west (x to the west, y to the north)
    slit = sampling(
        type='slit_spectra', size=[20], step=[2], rpix=[7.5], slit_pa=-45,
        slit_width=3)
    assert slit['field'] is None and slit['regions'] is None
    assert slit['slit'] == dict(
        centre=pytest.approx([8 ** 0.5, 8 ** 0.5]), length=40, width=3,
        angle=-45)
    # A circle within the whole field, on a map finer than its pixels
    regions = sampling(
        type='region_spectra', size=[5, 3], regions=dict(
            type='apertures', apertures=[
                dict(type='field'),
                dict(type='circle', x=-1, y=0, radius=1.2)]))
    assert regions['slit'] is None and regions['nregions'] == 2
    assert regions['field']['pixels'] == [5, 3]
    assert regions['regions']['pixels'] == [255, 153]
    region = np.reshape(regions['regions']['region'], (153, 255))
    assert set(np.unique(region)) == {0, 1}
    # (a pixel of the observation is 51 pixels of the map)
    assert np.sum(region == 1) / 51 ** 2 == pytest.approx(
        np.pi * 1.2 ** 2, rel=0.01)
    y, x = np.argwhere(region == 1).mean(axis=0)
    assert (x, y) == pytest.approx((1.5 * 51 - 0.5, 1.5 * 51 - 0.5))


def test_the_sampling_of_an_observation_that_cannot_be_made(client):
    # None known: no size, which an image without data needs
    assert client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=dict(type='pixel_brightness'))
    ).json() == dict(
        field=None, channels=None, slit=None, regions=None, nregions=None)
    # An image has no channels
    sampling = client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=dict(
            type='pixel_brightness', size=[16, 12]))).json()
    assert sampling['channels'] is None
    assert sampling['field']['centre'] == pytest.approx([0, 0])
