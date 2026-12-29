"""The route that evaluates a galaxy through an observation."""

import copy

import numpy as np
import pytest

from gbkfit_server.processes import frames

from builders import RENDERED, write_data


def test_a_galaxy_is_observed_by_an_observation_of_its_project(client):
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(rpt_s=2),
        observation='image')).json()
    assert info['type'] == 'pixel_brightness'
    [array] = info['arrays']
    assert (array['kind'], array['item'], array['shape']) \
        == ('model', 'brightness', [16, 12, 1])
    # Its pixels on the sky: of 1 arcsec, measured from the middle
    assert array['step'] == [1, 1] and array['rpix'] == [7.5, 5.5]
    # Its map, as a channel of a cube, has the light of the disk
    header, data = frames.decode(client.get(
        f"/api/v1/views/channel/{array['path']}",
        params=dict(hdu=0, channel=0)).content)
    assert frames.arrays(header, data)[0].max() > 0
    assert info['notes'] == []
    # Out of its field: noted, by the name of the observation
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(xpos=500),
        observation='image')).json()
    assert info['notes'] == [
        "no light of the model falls on 'image' · check xpos and ypos"]
    # An observation it cannot be, or one not there, is refused
    assert client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, observation='none')
    ).status_code in (404, 422)


def test_a_galaxy_is_observed_with_the_noise_of_its_observation(client):
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    image = client.get('/api/v1/pieces/study/observations/image.yaml').json()

    def observed(**options):
        info = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=galaxy, properties=dict(rpt_s=2),
            observation=image | options, noise=True)).json()
        return {array['kind']: frames.arrays(*frames.decode(client.get(
            f"/api/v1/views/channel/{array['path']}",
            params=dict(hdu=0, channel=0)).content))[0]
            for array in info['arrays']}

    noise = dict(type='gauss', rms=0.01)
    arrays = observed(noise=noise)
    difference = arrays['mock'] - arrays['model']
    assert np.std(difference) == pytest.approx(0.01, rel=0.2)
    # The same draw each time, so that a picture changes with its edits
    np.testing.assert_array_equal(observed(noise=noise)['mock'], arrays['mock'])
    # Without one, there is nothing to draw
    assert set(observed()) == {'model'}


def test_a_galaxy_is_observed_in_regions(client):
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    circles = [dict(type='circle', x=x, y=0, radius=2) for x in (-3, 0, 3)]
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vpt_vt=100),
        observation=dict(
            type='region_moments', size=[16, 12], step=[1, 1], orders=[0],
            regions=dict(type='apertures', apertures=circles),
            spectral=dict(size=41, step=10, convention='optical'),
            noise=dict(type='gauss', rms=1e-6)),
        noise=True)).json()
    # A value of each region, with the noise and without it
    assert [(array['kind'], array['item'], array['shape'])
            for array in info['arrays']] == [
        ('model', 'moment0', [3, 1, 1]), ('mock', 'moment0', [3, 1, 1])]
    west, middle, east = frames.arrays(*frames.decode(client.get(
        f"/api/v1/views/channel/{info['arrays'][0]['path']}",
        params=dict(hdu=0, channel=0)).content))[0].ravel()
    assert middle > west > 0 and middle > east > 0


def test_a_galaxy_is_observed_through_options_and_placed(client):
    # An observation of options, as it is edited, not saved: a cube
    # whose reference pixel is off the image, so that its field is away
    # from the origin of the model
    cube = dict(
        type='pixel_spectra', size=[20, 10], step=2, rpix=[-10, 30],
        spectral=dict(size=30, step=10, rval=300, convention='radio'))
    sampling = client.post('/api/v1/observations/sampling', json=dict(
        project='study', observation=cube)).json()
    # The field: its centre where its middle pixel is, x from the
    # reference pixel: (9.5 + 10) * 2, y: (4.5 - 30) * 2
    assert sampling['field']['centre'] == pytest.approx([39, -51])
    assert sampling['field']['size'] == pytest.approx([40, 20])
    assert sampling['channels'] == dict(
        first=pytest.approx(155), last=pytest.approx(445), step=10, size=30)
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    placed = dict(gas_xpos=39, gas_ypos=-51, gas_vsys=300, gas_vpt_vt=100)
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=placed,
        observation=cube)).json()
    assert info['type'] == 'pixel_spectra'
    placement = info['placement']
    assert placement['centre'] == pytest.approx([39, -51])
    assert placement['velocity'] == pytest.approx(300, abs=1)
    assert placement['in_field'] and placement['in_channels']
    # At the origin and at 30 km/s, out of both
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=30),
        observation=cube)).json()
    assert info['placement']['in_field'] is False
    assert info['placement']['in_channels'] is False
    # At the origin, shifted into the field, as dragged in a picture
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=300),
        observation=cube, shift=[39, -51])).json()
    assert info['placement']['centre'] == pytest.approx([39, -51])
    assert info['placement']['in_field'] is True
    # Its systemic velocity, relativistic, as the radio velocities of
    # the channels measure it: c (1 - 1 / D), D its Doppler factor
    cube['spectral']['rval'] = 4900
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, properties=dict(gas_vsys=5000),
        observation=cube)).json()
    light, beta = 299792.458, 5000 / 299792.458
    assert info['placement']['velocity'] == pytest.approx(
        light * (1 - ((1 - beta) / (1 + beta)) ** 0.5))
    assert info['placement']['vsys'] == 'gas_vsys'
    assert info['placement']['in_channels'] is True


def test_an_observation_gives_its_psf_and_its_rotation(client):
    # The full widths at half maximum of its PSF, and the angle of the
    # major one
    stars = dict(components=RENDERED['components'][1:])
    beam = dict(type='gauss', bmaj=6, bmin=3, bpa=30)
    for instrument, axes in (
            (dict(psf=beam), pytest.approx([6, 3, 30], rel=0.01)),
            ({}, None)):
        response = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=stars, observation=dict(
                type='pixel_brightness', size=[16, 16], step=2, rota=20,
                instrument=instrument)))
        assert response.status_code == 200, response.text
        assert response.json()['psf'] == axes
        assert response.json()['rota'] == 20


def test_moment_maps_have_the_units_of_their_items(client, root):
    # That of the intensity map as its data give it: they are integrated
    # over the velocities already
    write_data(root)
    info = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=RENDERED,
        observation=dict(type='pixel_moments', spectral=dict(
            size=40, step=20, convention='radio')),
        dataset=dict(
            type='pixel_moments',
            moment0=dict(data='data/map.fits', unit='Jy km / s', error=0.1),
            moment1=dict(data='data/map.fits', unit='km/s', error=1)),
        properties=dict(gas_vpt_vt=200))).json()
    units = {
        x['item']: x['unit'] for x in info['arrays'] if x['kind'] == 'model'}
    assert units == dict(moment0='Jy km / s', moment1='km/s')


def test_an_observation_with_offsets_is_drawn_without_them(client):
    # They place it among the others of a fit: alone, its frame places
    # the galaxy
    cube = dict(
        type='pixel_spectra', size=[20, 10], step=2,
        spectral=dict(size=30, step=20, convention='radio'))
    spectra = []
    for more in ({}, dict(offsets=dict(position=True, velocity=True))):
        response = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=RENDERED, observation=cube | more,
            properties=dict(gas_vpt_vt=200)))
        assert response.status_code == 200, response.text
        spectra.append(client.get(
            f"/api/v1/views/spectrum/{response.json()['arrays'][0]['path']}",
            params=dict(hdu=0)).json()['values'])
    assert max(spectra[0]) > 0
    assert spectra[0] == spectra[1]


def test_the_moments_of_a_cube_of_two_lines_are_about_one(client):
    # [NII] 6583 is 942 km/s from Halpha: about either, the velocity in
    # the middle is the systemic one
    galaxy = dict(copy.deepcopy(RENDERED), redshift=0)
    gas = galaxy['components'][0]
    gas['lines'] = ['halpha', 'nii6583']
    cube = dict(
        type='pixel_spectra', size=[9, 9], step=2, spectral=dict(
            size=100, step=20, rval=400, rest='6564.61 Angstrom',
            convention='optical'))
    ids = dict(project='study', galaxy=galaxy, observation=cube)
    response = client.post('/api/v1/views/observed', json=dict(
        ids, properties=dict(gas_vsys=30)))
    assert response.status_code == 200, response.text
    info = response.json()
    assert info['lines'] == ['halpha', 'nii6583']

    def velocity(**about):
        response = client.get(
            f"/api/v1/views/moments/{info['arrays'][0]['path']}",
            params=dict(hdu=0, snr=0, **about))
        assert response.status_code == 200, response.text
        return frames.arrays(*frames.decode(response.content))[1][4, 4]

    for line in info['lines']:
        assert velocity(line=line) == pytest.approx(30, abs=10)
    assert velocity() > 200
    response = client.get(
        f"/api/v1/views/moments/{info['arrays'][0]['path']}",
        params=dict(hdu=0, line='oiii5007'))
    assert response.status_code == 422
    # Two near each other are one
    gas['lines'] = ['halpha', 'oii3726', 'oii3729']
    cube['spectral'] |= dict(rest='3727.09 Angstrom')
    assert client.post('/api/v1/views/observed', json=ids).json()[
        'lines'] == ['oii3726 + oii3729']


@pytest.mark.parametrize('posa, middle, ends', [
    # The first ring of a fit of NGC 3198, of next to no light, is 11
    # deg off the others: the cut along it missed the galaxy
    ([203.9, 214.7, 217.5], 214.7, [203.9, 217.5]),
    ([359, 1, 3], 361, [359, 363]),
    ([40, 40, 40], 40, None)])
def test_a_warp_is_cut_along_the_middle_of_its_rings(
        client, posa, middle, ends):
    disk = dict(
        RENDERED['components'][0], rnodes=[0, 5, 10], loose=True, tilted=True)
    info = client.post('/api/v1/views/galaxy-cube', json=dict(
        project='study', galaxy=dict(components=[disk]), size=32,
        properties=dict(gas_posa=posa, gas_incl=[50] * 3))).json()
    placement = info['placement']
    assert placement['posa'] == pytest.approx(middle)
    assert placement['posa_range'] == (ends and pytest.approx(ends))


def test_a_galaxy_is_observed_paired_with_a_dataset(client, root):
    # A dataset of the project by name, or in place: the data win,
    # their grid replacing that of the observation, and they come with
    # the model
    write_data(root)
    galaxy = client.get('/api/v1/pieces/study/galaxies/disk.yaml').json()
    for dataset in ('map', dict(
            type='pixel_brightness', data='data/map.fits', error=0.1)):
        info = client.post('/api/v1/views/observed', json=dict(
            project='study', galaxy=galaxy, observation='image',
            dataset=dataset)).json()
        kinds = {array['kind']: array['shape'] for array in info['arrays']}
        assert kinds['model'] == kinds['data'] == [6, 5, 1]
    # Data of another kind are refused
    response = client.post('/api/v1/views/observed', json=dict(
        project='study', galaxy=galaxy, observation='image',
        dataset=dict(
            type='pixel_moments', moment0=dict(data='data/map.fits'))))
    assert response.status_code == 422
    assert 'needs pixel brightness' in response.json()['detail']
