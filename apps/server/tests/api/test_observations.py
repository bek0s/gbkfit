"""The routes that describe observations, and draw their regions."""

import pathlib

import numpy as np
import pytest

from answers import described, read_arrays, rendered
from builders import write_data


def test_an_observation_is_described_alone_without_data(client):
    # With the pieces it names, of the project: its problems at the
    # paths of its own options; it has no dataset, and gives its own
    # sampling
    def problems(observation):
        return described(client, 'observation', observation)['problems']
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
    # Neither pixels nor channels, on purpose: no problem
    cube = described(client, 'observation', dict(type='pixel_spectra'))
    assert cube['problems'] == []
    assert set(cube['from_data']) == {
        'size', 'step', 'rpix', 'rval', 'rota', 'spectral'}
    # Its own problems stay
    [problem] = described(client, 'observation', dict(
        type='pixel_spectra', instrument=dict(psf=dict(
            type='gauss', sigma=-1))))['problems']
    assert problem['path'] == ['instrument', 'psf', 'sigma']
    # One with a sampling of its own takes nothing from the data
    assert described(client, 'observation', dict(
        type='pixel_brightness', size=[4, 5]))['from_data'] == []
    # A piece by name
    image = described(client, 'observation', 'image')
    assert image['problems'] == image['from_data'] == []
    assert image['can_miss_values'] is False


def test_an_observation_samples_as_a_dataset_given_does(client, root):
    # One that takes its sampling from data; one with its own keeps it
    write_data(root)

    def pixels(dataset, **options):
        field = described(
            client, 'observation', dict(type='pixel_brightness') | options,
            dataset=dataset)['sampling']['field']
        return field and (field['nx'], field['ny'])
    assert pixels(None) is None
    assert pixels('map') == (6, 5)
    assert pixels('map', size=[16, 12]) == (16, 12)


def test_an_observation_is_described_with_its_psf_and_its_lsf(client, root):
    # Named, or in place; the width of the LSF at the rest and on the
    # channels of the observation
    pathlib.Path(root, 'study/psfs').mkdir(exist_ok=True)
    pathlib.Path(root, 'study/psfs/round.yaml').write_text(
        'type: gauss\nfwhm: 3\n', encoding='utf-8')
    cube = dict(
        type='pixel_spectra', size=[4, 5],
        spectral=dict(
            size=10, step=20, rval=0, convention='optical',
            rest='6562.8 Angstrom'),
        instrument=dict(psf='round', lsf=dict(type='gauss', fwhm='2 pix')))
    info = described(client, 'observation', cube)
    assert info['problems'] == []
    assert info['psf']['width']['fwhm_major'] == pytest.approx(3, rel=0.01)
    assert info['lsf']['fwhm']['value'] == pytest.approx(40, rel=1e-3)
    cube['instrument'] = dict(psf='none', lsf=dict(
        type='gauss', fwhm='2 Angstrom'))
    info = described(client, 'observation', cube)
    assert info['psf'] is None
    assert info['lsf']['fwhm']['value'] == pytest.approx(
        299792.458 * 2 / 6562.8, rel=1e-3)
    assert described(client, 'observation', dict(
        type='pixel_brightness', size=[4, 5]))['lsf'] is None


def test_an_observation_says_if_its_model_can_have_missing_values(client):
    def missing(**options):
        return described(client, 'observation', options)['can_miss_values']
    # The velocity of a pixel without light; with or without pixels
    maps = dict(
        type='pixel_moments', orders=[1],
        spectral=dict(step=10, convention='radio'))
    assert missing(**maps) is True
    assert missing(**maps, size=[8, 8]) is True
    assert missing(type='pixel_spectra') is False
    # Unknown, of one that cannot be made
    assert missing(type='pixel_moments', orders=[1]) is None


def test_a_slit_and_regions_are_placed_on_the_sky(client):
    channels = dict(spectral=dict(size=10, step=10, convention='radio'))
    # Its middle, 4 arcsec along it from its reference pixel, to the
    # north west (x to the west, y to the north)
    slit = described(client, 'observation', channels | dict(
        type='slit_spectra', size=[20], step=[2], rpix=[7.5], slit_pa=-45,
        slit_width=3))['sampling']
    assert slit['field'] is None and slit['nregions'] is None
    assert slit['slit'] == dict(
        centre=pytest.approx([8 ** 0.5, 8 ** 0.5]), length=40, width=3,
        position_angle=-45)
    # A circle within the whole field, on a map finer than its pixels
    apertures = channels | dict(
        type='region_spectra', size=[5, 3], regions=dict(
            type='apertures', apertures=[
                dict(type='field'),
                dict(type='circle', x=-1, y=0, radius=1.2)]))
    sampling = described(client, 'observation', apertures)['sampling']
    assert sampling['slit'] is None and sampling['nregions'] == 2
    assert (sampling['field']['nx'], sampling['field']['ny']) == (5, 3)
    header, arrays = read_arrays(rendered(client, 'regions', apertures))
    region = arrays['regions']
    assert header['nregions'] == 2 and region.shape == (153, 255)
    assert set(np.unique(region)) == {0, 1}
    # (a pixel of the observation is 51 pixels of the map)
    assert np.sum(region == 1) / 51 ** 2 == pytest.approx(
        np.pi * 1.2 ** 2, rel=0.01)
    y, x = np.argwhere(region == 1).mean(axis=0)
    assert (x, y) == pytest.approx((1.5 * 51 - 0.5, 1.5 * 51 - 0.5))
    # An image has none to draw
    response = rendered(client, 'regions', dict(
        type='pixel_brightness', size=[4, 5]))
    assert response.status_code == 422


def test_the_sampling_of_an_observation_that_cannot_be_made(client):
    # None known: no size, which an image without data needs
    assert described(client, 'observation', dict(
        type='pixel_brightness'))['sampling'] == dict(
            field=None, channels=None, slit=None, nregions=None)
    # An image has no channels
    sampling = described(client, 'observation', dict(
        type='pixel_brightness', size=[16, 12]))['sampling']
    assert sampling['channels'] is None
    assert sampling['field']['centre'] == pytest.approx([0, 0])
