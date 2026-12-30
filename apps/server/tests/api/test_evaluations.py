"""The routes that evaluate galaxies, setups and runs."""

import asyncio
import copy
import io
import os
import pathlib

import astropy.units
import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

import gbkfit.outputs
import gbkfit_server.evaluation.subjects
from gbkfit.config import FORMAT_VERSION
from gbkfit_server.evaluation.evaluations import EvaluationRequest

import pieces
from answers import evaluated, viewed
from builders import (
    RENDERED,
    write_cube,
    write_data,
    write_pair,
    write_run_of,
)


yaml = ruamel.yaml.YAML(typ='safe')

# A disk of gas, and an observation of it as a cube
GAS = dict(components=[
    {k: v for k, v in RENDERED['components'][0].items() if k != 'name'}])
CUBE = dict(
    type='pixel_spectra', size=[20, 10], step=2,
    spectral=dict(size=30, step=20, convention='radio'))


def through(observation, galaxy=RENDERED, **options):
    """Return the subject of a galaxy seen through an observation."""
    return dict(
        kind='galaxy-through', project='study', content=galaxy,
        observation=observation) | options


def setup_of(content, **options):
    """Return the subject of a setup with some content."""
    return dict(
        kind='setup', project='study', setup='disk',
        content=content) | options


@pytest.fixture
def disk(root):
    """Return the options of the setup of the project."""
    path = pathlib.Path(root, 'study/setups/disk.yaml')
    return yaml.load(path.read_text(encoding='utf-8'))


# A view of the total spectrum of a model
TOTAL = dict(view='spectra', kinds=['model'], region=dict(kind='field'))


def total(evaluation):
    """
    Return the values and the velocities of the view TOTAL. It must be
    the first view.
    """
    view = evaluation['views'][0]
    return np.array(view['spectra'][0]['values']), np.array(
        view['spectral_axis']['values'])


def kinds_of(evaluation):
    """Return the kinds of arrays of the only item of an evaluation."""
    [item] = evaluation['items']
    return list(item['kinds'])


def test_a_galaxy_is_seen_by_an_observation_of_its_project(client):
    # The galaxy and the observation are given by name
    info, arrays = evaluated(
        client, through('image', 'disk', values=dict(rpt_s=2)),
        dict(view='planes', kinds=['model']))
    assert info['observation_type'] == 'pixel_brightness'
    assert info['items'] == [dict(
        name='brightness', unit=None, axes=['y', 'x'], shape=[12, 16],
        kinds=['model'])]
    # The pixels are 1 arcsec wide, and the reference pixel is in the
    # middle
    assert info['sky'] == dict(
        reference_pixel=[7.5, 5.5], pixel_scale=[1, 1], rotation=0)
    assert arrays['0/model'].max() > 0
    assert info['problems'] == []
    assert info['statistics'] is None
    # A galaxy outside the field gives a warning with the name of the
    # observation
    info, _ = evaluated(
        client, through('image', 'disk', values=dict(xpos=500)))
    assert info['problems'] == [dict(
        severity='warning', path=[], message=(
            "no light of the model falls on 'image' · check xpos and "
            "ypos"))]


@pytest.mark.parametrize('of', [
    dict(kind='galaxy', project='study', content='gas'),
    through(CUBE, 'gas')])
def test_a_galaxy_by_its_name_is_seen_at_the_values_it_is_saved_with(
        client, of):
    def placement():
        return evaluated(client, of)[0]['placement']
    pieces.create(client, 'galaxies', 'gas', GAS, dict(vsys=213, posa=226))
    seen = placement()
    assert seen['systemic_velocity'] == pytest.approx(213, abs=0.1)
    assert seen['position_angle'] == 226
    # The values follow the saved piece
    pieces.write(client, 'galaxies', 'gas', GAS, dict(vsys=113, posa=226))
    assert placement()['systemic_velocity'] == pytest.approx(113, abs=0.1)


def test_what_cannot_be_evaluated_is_refused(client, disk):
    def status(of):
        return client.post(
            '/api/v1/evaluations', json=dict(of=of)).status_code
    assert status(through('none', 'disk')) == 404
    assert status(through('image', 'none')) == 404
    assert status(through('image', 'disk', project='none')) == 404
    assert status(setup_of(disk, observation_index=1)) == 422
    assert status(setup_of(None, setup='none')) == 404
    assert status(dict(kind='run', run_id='study/runs/disk/1')) == 404


def test_a_galaxy_is_seen_with_the_noise_of_its_observation(client, root):
    image = yaml.load(pathlib.Path(
        root, 'study/observations/image.yaml').read_text(encoding='utf-8'))

    def seen(**options):
        info, arrays = evaluated(
            client, through(
                image | options, 'disk', values=dict(rpt_s=2),
                with_mock=True),
            dict(view='planes', kinds=['model', 'mock']))
        return {
            plane['kind']: arrays[plane['array']]
            for plane in info['views'][0]['planes']}
    noise = dict(type='gauss', rms=0.01)
    arrays = seen(noise=noise)
    assert np.std(arrays['mock'] - arrays['model']) == pytest.approx(
        0.01, rel=0.2)
    # The noise is the same each time, so that a picture changes only
    # when the user edits something
    np.testing.assert_array_equal(
        seen(noise=noise, name='other')['mock'], arrays['mock'])
    # Without noise there is no mock data
    assert set(seen()) == {'model'}


def test_a_galaxy_is_seen_in_regions(client):
    circles = [dict(type='circle', x=x, y=0, radius=2) for x in (-3, 0, 3)]
    info, arrays = evaluated(client, through(
        dict(type='region_moments', size=[16, 12], step=[1, 1], orders=[0],
             regions=dict(type='apertures', apertures=circles),
             spectral=dict(size=41, step=10, convention='optical'),
             noise=dict(type='gauss', rms=1e-6)),
        GAS, values=dict(vpt_vt=100), with_mock=True),
        dict(view='planes', kinds=['model']))
    # Each region has one value, with noise and without
    [item] = info['items']
    assert (item['name'], item['axes'], item['shape'], item['kinds']) == (
        'moment0', ['region'], [3], ['model', 'mock'])
    west, middle, east = arrays['0/model'].ravel()
    assert middle > west > 0 and middle > east > 0


def test_a_galaxy_is_placed_in_the_field_and_the_channels(client):
    # The field does not contain the origin of the model. Its centre is
    # (9.5 + 10) * 2 arcsec from the reference pixel in x, and (4.5 -
    # 30) * 2 in y.
    cube = CUBE | dict(rpix=[-10, 30], spectral=dict(
        size=30, step=10, rval=300, convention='radio'))

    def placement(values, **options):
        info, _ = evaluated(
            client, through(cube, GAS, values=values, **options))
        return info['placement'], info['shift']
    placed, shift = placement(
        dict(xpos=39, ypos=-51, vsys=300, vpt_vt=100))
    assert placed['centre'] == pytest.approx([39, -51])
    assert placed['systemic_velocity'] == pytest.approx(300, abs=1)
    assert placed['velocity_parameter'] == 'vsys'
    assert placed['is_in_field'] and placed['is_in_channels']
    assert shift == [0, 0]
    # At the origin and at 30 km/s the galaxy is outside the field and
    # the channels
    placed, _ = placement(dict(vsys=30))
    assert placed['is_in_field'] is False
    assert placed['is_in_channels'] is False
    # The same galaxy, moved into the field by `shift`
    placed, _ = placement(dict(vsys=300), shift=[39, -51])
    assert placed['centre'] == pytest.approx([39, -51])
    placed, shift = placement(dict(vsys=300), shift='into-field')
    assert placed['centre'] == pytest.approx([39, -51])
    assert shift == pytest.approx([39, -51])
    # 'into-field' does not move a galaxy that is in the field
    placed, shift = placement(dict(xpos=30, ypos=-50), shift='into-field')
    assert (placed['centre'], shift) == ([30, -50], [0, 0])


def test_a_systemic_velocity_is_as_the_channels_measure_it(client):
    # The relativistic velocity is converted to the radio convention of
    # the channels: c (1 - 1 / D), where D is the Doppler factor
    info, _ = evaluated(client, through(
        CUBE | dict(spectral=dict(
            size=30, step=10, rval=4900, convention='radio')),
        GAS, values=dict(vsys=5000)))
    light, beta = 299792.458, 5000 / 299792.458
    assert info['placement']['systemic_velocity'] == pytest.approx(
        light * (1 - ((1 - beta) / (1 + beta)) ** 0.5))
    assert info['placement']['is_in_channels'] is True


def test_an_observation_gives_its_psf_and_its_rotation(client):
    stars = dict(components=RENDERED['components'][1:])
    beam = dict(type='gauss', bmaj=6, bmin=3, bpa=30)
    for instrument, width in (
            (dict(psf=beam), dict(
                fwhm_major=pytest.approx(6), fwhm_minor=pytest.approx(3),
                position_angle=30)),
            ({}, None)):
        info, _ = evaluated(client, through(dict(
            type='pixel_brightness', size=[16, 16], step=2, rota=20,
            instrument=instrument), stars))
        assert info['psf'] == width
        assert info['sky']['rotation'] == 20


def test_a_galaxy_through_an_observation_has_its_rotation(client):
    values = dict(vsys=100, vpt_rt=1, vpt_vt=200, incl=30, posa=30)
    info, _ = evaluated(client, through(CUBE, GAS, values=values))
    positions, velocities = map(np.array, info['rotation'].values())
    # An arctangent on the line of sight, receding towards the position
    # angle
    np.testing.assert_allclose(
        velocities, 100 + 200 * np.sin(np.radians(30))
        * 2 / np.pi * np.arctan(positions), atol=0.2)
    assert positions.min() == -positions.max() < 0
    # An image of the same gas has no velocities
    info, _ = evaluated(client, through(dict(
        type='pixel_brightness', tracer=dict(type='lines'),
        size=[20, 10], step=2), GAS, values=values))
    assert info['rotation'] is None


@pytest.mark.parametrize('of', [
    dict(kind='galaxy', project='study', content=RENDERED, size=32,
         values=dict(gas_vpt_vt=200, gas_posa='stars_posa')),
    through(
        CUBE | dict(name='seen', flux_scale='one'), RENDERED,
        values=dict(gas_vpt_vt=200, gas_xpos=90), shift='into-field')])
def test_a_galaxy_with_a_name_is_evaluated_as_one_without(client, of):
    # The name of a galaxy is put before its parameters in a group, but
    # not in a request
    of_name = of | dict(content=RENDERED | dict(name='north'))
    (info, arrays), (plain, plain_arrays) = (
        evaluated(client, subject, TOTAL, dict(
            view='moments', kinds=['model'], maps=['moment1']))
        for subject in (of_name, of))
    values, _ = total(info)
    assert max(values) > 0
    assert info | dict(revision=None) == plain | dict(revision=None)
    assert arrays.keys() == plain_arrays.keys() != set()
    for name, array in plain_arrays.items():
        np.testing.assert_array_equal(arrays[name], array)


def test_a_slit_gives_the_positions_along_it(client):
    info, _ = evaluated(client, through(dict(
        type='slit_spectra', size=8, step=2, rpix=3, slit_pa=0,
        slit_width=1, spectral=dict(
            size=30, step=20, convention='radio')), GAS))
    assert info['sky'] is None
    assert info['slit_positions'] == list(range(-6, 10, 2))
    assert (info['items'][0]['axes'], info['items'][0]['shape']) == (
        ['spectral', 'position'], [30, 8])


def test_moment_maps_have_the_units_of_their_items(client, root):
    # The intensity map has the unit of the data, which are already
    # integrated over the velocities
    write_data(root)
    info, _ = evaluated(client, through(
        dict(type='pixel_moments', spectral=dict(
            size=40, step=20, convention='radio')),
        dataset=dict(
            type='pixel_moments',
            moment0=dict(data='data/map.fits', unit='Jy km / s', error=0.1),
            moment1=dict(data='data/map.fits', unit='km/s', error=1)),
        values=dict(gas_vpt_vt=200)))
    assert {item['name']: item['unit'] for item in info['items']} == dict(
        moment0='Jy km s-1', moment1='km s-1')
    assert set(info['items'][0]['kinds']) == {'model', 'data', 'error'}
    # Without data the intensity map has the unit of the observation.
    # The other maps have powers of km/s.
    info, _ = evaluated(client, through(dict(
        type='pixel_moments', size=[16, 12], orders=[0, 1, 2, 3, 4],
        unit='mJy', spectral=dict(size=24, step=10, convention='radio')),
        GAS))
    assert [item['unit'] for item in info['items']] == [
        'mJy', 'km s-1', 'km s-1', 'km3 s-3', 'km4 s-4']


def test_an_observation_with_offsets_is_seen_without_them(client):
    # The offsets place an observation relative to the others of a fit.
    # An observation on its own does not use them.
    spectra = [
        evaluated(client, through(
            CUBE | more, values=dict(gas_vpt_vt=200)),
            dict(view='spectra', kinds=['model'], region=dict(kind='field'))
        )[0]['views'][0]['spectra'][0]['values']
        for more in ({}, dict(offsets=dict(position=True, velocity=True)))]
    assert max(spectra[0]) > 0
    assert spectra[0] == spectra[1]


def test_the_moments_of_a_cube_of_two_lines_are_about_one(client):
    # [NII] 6583 is 942 km/s from Halpha. With velocities relative to
    # either line, the centre of the galaxy has the systemic velocity.
    galaxy = dict(copy.deepcopy(GAS), redshift=0)
    gas = galaxy['components'][0]
    gas['lines'] = ['halpha', 'nii6583']
    cube = dict(
        type='pixel_spectra', size=[9, 9], step=2, spectral=dict(
            size=100, step=20, rval=400, rest='6564.61 Angstrom',
            convention='optical'))
    of = through(cube, galaxy, values=dict(vsys=30))
    about = dict(view='moments', maps=['moment1'], kinds=['model'])
    info, arrays = evaluated(
        client, of, about, *(
            about | dict(line=line)
            for line in ('halpha', 'nii6583', 'oiii5007')))
    assert info['lines'] == ['halpha', 'nii6583']
    assert arrays['0/model/moment1'][4, 4] > 200
    for i in (1, 2):
        assert arrays[f'{i}/model/moment1'][4, 4] == pytest.approx(
            30, abs=10)
    assert info['views'][3]['problem'] == "no line 'oiii5007' here"
    # Two lines close to each other count as one
    gas['lines'] = ['halpha', 'oii3726', 'oii3729']
    cube['spectral'] |= dict(rest='3727.09 Angstrom')
    info, _ = evaluated(client, of)
    assert info['lines'] == ['oii3726 + oii3729']


def test_the_ideal_cube_of_a_galaxy_is_about_it(client):
    of = dict(
        kind='galaxy', project='study', content=GAS, size=32,
        values=dict(xpos=3, ypos=-2, vsys=100, vpt_vt=200, posa=30))
    info, arrays = evaluated(
        client, of, dict(view='pv', kinds=['model'], position_angle=30))
    [item] = info['items']
    assert (item['axes'], item['shape'][1:]) == (
        ['spectral', 'y', 'x'], [32, 32])
    # The cube is centred on the galaxy
    x, y = info['sky']['reference_pixel']
    scale = info['sky']['pixel_scale'][0]
    assert ((15.5 - x) * scale, (15.5 - y) * scale) == pytest.approx((3, -2))
    assert info['placement']['centre'] == [3, -2]
    assert info['placement']['position_angle'] == 30
    rotation = info['rotation']
    assert np.mean(rotation['velocities']) == pytest.approx(100, abs=0.1)
    assert info['views'][0]['pixel_scale'] == scale
    assert arrays['0/model'].shape[0] == item['shape'][0]
    # A galaxy that has only stars emits no line
    response = client.post('/api/v1/evaluations', json=dict(
        of=of | dict(content='disk', values={})))
    assert response.status_code == 422
    assert 'no component that emits lines' in response.json()['detail']


def test_the_light_of_a_galaxy_is_all_in_the_channels_of_its_cube(client):
    # The spectrum has two horns around 0, and no light at the ends
    of = dict(
        kind='galaxy', project='study', size=48, content=GAS,
        values=dict(vpt_vt=200, posa=0))
    info, arrays = evaluated(client, of, TOTAL, dict(
        view='pv', kinds=['model'], position_angle=0))
    values, velocities = total(info)
    assert max(values[0], values[-1]) < 1e-3 * values.max()
    below, above = velocities < 0, velocities > 0
    np.testing.assert_allclose(
        velocities[below][np.argmax(values[below])],
        -velocities[above][np.argmax(values[above])],
        atol=2 * (velocities[1] - velocities[0]))
    # The position angle points to the receding side, so the light there
    # has positive velocities. The rotation has the same sign.
    positions = np.array(info['views'][1]['positions'])
    for position, sign in ((12, 1), (-12, -1)):
        side = arrays['1/model'][:, np.argmin(np.abs(positions - position))]
        assert sign * velocities[np.nanargmax(side)] > 50
    rotation = info['rotation']['velocities']
    assert rotation[-1] > 50 and rotation[0] < -50


@pytest.mark.parametrize('lines', [{}, dict(lines='hi21')])
def test_a_galaxy_at_a_redshift_is_in_the_channels_of_its_cube(client, lines):
    # The channels are at the velocities of the redshifted lines, and so
    # are the rotation and the systemic velocity. For frequencies the
    # velocities are radio velocities.
    info, _ = evaluated(client, dict(
        kind='galaxy', project='study', size=32, content=dict(
            components=[GAS['components'][0] | lines], redshift=0.002),
        values=dict(vpt_vt=200, posa=0)), TOTAL)
    values, velocities = total(info)
    assert max(values[0], values[-1]) < 1e-3 * values.max()
    middle = np.sum(values * velocities) / np.sum(values)
    width = velocities[1] - velocities[0]
    assert abs(np.mean(info['rotation']['velocities']) - middle) < width
    assert abs(info['placement']['systemic_velocity'] - middle) < width


@pytest.mark.parametrize('posa, middle, ends', [
    # The rings of a fit of NGC 3198. The first ring has almost no light
    # and is 11 degrees off the others. A cut along the first ring would
    # miss the galaxy.
    ([203.9, 214.7, 217.5], 214.7, [203.9, 217.5]),
    ([359, 1, 3], 361, [359, 363]),
    ([40, 40, 40], 40, None)])
def test_a_warp_is_cut_along_the_middle_of_its_rings(
        client, posa, middle, ends):
    disk = dict(
        GAS['components'][0], rnodes=[0, 5, 10], loose=True, tilted=True)
    info, _ = evaluated(client, dict(
        kind='galaxy', project='study', content=dict(components=[disk]),
        size=32, values=dict(posa=posa, incl=[60, 60, 60])))
    assert info['placement']['position_angle'] == pytest.approx(middle)
    assert info['placement']['position_angle_range'] == (
        None if ends is None else pytest.approx(ends))


def test_a_galaxy_is_seen_with_the_data_it_is_paired_with(client, root):
    # The dataset is given by name or by its options. The model has the
    # grid of the data, not that of the observation.
    write_data(root)
    for dataset in ('map', dict(
            type='pixel_brightness', data='data/map.fits', error=0.1)):
        info, _ = evaluated(client, through('image', 'disk', dataset=dataset))
        assert set(kinds_of(info)) == {'model', 'data', 'error'}
        assert info['items'][0]['shape'] == [5, 6]
    # Data of a type that the observation does not produce are refused
    response = client.post('/api/v1/evaluations', json=dict(of=through(
        'image', 'disk', dataset=dict(
            type='pixel_moments', moment0=dict(data='data/map.fits')))))
    assert response.status_code == 422
    assert 'needs pixel brightness' in response.json()['detail']


def test_a_setup_is_evaluated_at_its_starts(client, disk):
    # The setup is given by its name or by its edited content
    for of in (setup_of(None), setup_of(disk)):
        info, _ = evaluated(client, of)
        assert kinds_of(info) == ['model']
        assert info['items'][0]['shape'] == [12, 16]


def test_a_setup_with_an_error_says_it_in_plain_words(client, disk):
    disk['params'] = dict(properties=dict(ypos=0))
    said = []
    for path, body in (
            ('evaluations', dict(of=setup_of(disk))),
            ('renders/setup-curves', dict(
                project='study', setup='disk', content=disk))):
        response = client.post(f'/api/v1/{path}', json=body)
        assert response.status_code == 422
        said.append(response.json()['detail'])
    assert said == ['xpos: no value; give it one'] * 2


def test_a_setup_gives_the_warnings_of_its_evaluation(client, root, disk):
    # Problems of the setup itself, e.g. data without errors, are not
    # repeated here. A galaxy outside the field is a problem of the
    # evaluation.
    write_data(root)
    disk['datasets'] = [dict(
        type='pixel_brightness', data='data/map.fits', unit='Jy/beam')]
    info, _ = evaluated(client, setup_of(disk))
    assert info['problems'] == []
    disk['params'] = ['disk', dict(properties=dict(xpos=500))]
    info, _ = evaluated(client, setup_of(disk))
    [problem] = info['problems']
    assert problem['message'].startswith('no light of the model falls on')


def test_a_setup_is_evaluated_whatever_its_fitter_needs(client, disk):
    # The fitter needs both limits, but the parameter has only one
    disk['fitter'] = dict(type='cmaes')
    disk['params'] += [dict(properties=dict(rpt_s=dict(value=2, min=1)))]
    info, _ = evaluated(client, setup_of(disk))
    assert kinds_of(info) == ['model']


def test_a_setup_with_data_is_evaluated_as_a_fit_does(client, root, disk):
    # The model has the grid of the data, not that of the observation.
    # The evaluation also has the data, their errors and the residuals,
    # and statistics for each observation and for all together.
    write_data(root)
    disk['datasets'] = ['map']
    info, arrays = evaluated(client, setup_of(disk), dict(
        view='planes', kinds=['data', 'model', 'residual', 'wresidual']))
    assert info['items'][0]['shape'] == [5, 6]
    assert set(kinds_of(info)) == {
        'model', 'data', 'error', 'residual', 'wresidual'}
    data, model, residual, weighted = (
        arrays[f'0/{kind}']
        for kind in ('data', 'model', 'residual', 'wresidual'))
    np.testing.assert_allclose(residual, data - model, atol=1e-6)
    np.testing.assert_allclose(weighted, residual / 0.1, rtol=1e-5)
    units = {x['kind']: x['unit'] for x in info['views'][0]['planes']}
    assert units['wresidual'] == '' and units['residual'] == units['data']
    statistics = info['statistics']
    assert statistics['reduced_chi2'] > 0
    [first] = statistics['observations']
    assert first['label'] == 'observation0'
    assert first['chi2_per_point'] == pytest.approx(np.mean(weighted ** 2))
    assert info['placement']['position_angle'] == 30


def test_the_model_of_a_cube_is_given_as_fits_with_its_rotation(client):
    # The disk rotates at 100 km/s and has an inclination of 30 degrees.
    # In its outer part the velocities along the major axis reach about
    # +50 km/s on the side of the position angle, and -50 km/s on the
    # other.
    content = dict(
        driver=dict(type='host'),
        galaxies=[dict(components=[dict(
            type='line_thin_disk', loose=False, tilted=False,
            rnodes=list(range(8)), rptraits=dict(type='exponential'),
            vptraits=dict(type='arctan', direction='tan'),
            dptraits=dict(type='uniform'))])],
        observations=[dict(
            type='pixel_spectra', size=[16, 12],
            spectral=dict(size=24, step=10, rval=-115, convention='radio'))],
        params=dict(properties=dict(
            xpos=0, ypos=0, posa=30, incl=30, rpt_a=1, rpt_s=3, vsys=0,
            vpt_rt=0.1, vpt_vt=100, dpt_a=10)))
    of = setup_of(content)
    info, _ = evaluated(client, of)
    positions, velocities = info['rotation'].values()
    assert positions[0] == -positions[-1] == -7
    assert np.all(np.diff(velocities) > 0)
    assert velocities[-1] == pytest.approx(
        100 * 2 / np.pi * np.arctan(70) / 2, abs=0.1)
    response = client.post('/api/v1/evaluations/fits', json=dict(
        of=of, item='spectra', kind='model'))
    assert response.headers['content-type'] == 'application/fits'
    with fits.open(io.BytesIO(response.content)) as hdus:
        header = hdus[0].header
        assert hdus[0].data.shape == (24, 12, 16)
        assert header['CTYPE3'].startswith('V')
        assert header['GBKFKIND'] == 'model'
        assert header['GBKFOF'] == 'disk at its start'
    assert client.post('/api/v1/evaluations/fits', json=dict(
        of=of, item='spectra', kind='data')).status_code == 422


def test_a_galaxy_beside_data_has_its_statistics(client, root):
    # The data are the model plus two times their error, so each point
    # adds 4 to the chi-square
    assert evaluated(client, through(CUBE, GAS))[0]['statistics'] is None
    response = client.post('/api/v1/evaluations/fits', json=dict(
        of=through(CUBE, GAS), item='spectra', kind='model'))
    with fits.open(io.BytesIO(response.content)) as hdus:
        data = hdus[0].data = hdus[0].data + 0.2
        hdus.writeto(pathlib.Path(root, 'study/data.fits'))
    beside = through(CUBE, GAS, dataset=dict(
        type='pixel_spectra', data='data.fits', error=0.1))

    def chi2(**values):
        seen, _ = evaluated(client, beside | dict(values=values))
        [own] = seen['statistics']['observations']
        assert own['chi2_per_point'] == seen['statistics']['reduced_chi2']
        return own['chi2_per_point']
    assert chi2() == pytest.approx(4, rel=1e-3)
    # The model has no light, so the residuals are the data
    assert chi2(rpt_a=0) == pytest.approx(np.mean((data / 0.1) ** 2))


def test_a_galaxy_says_why_it_has_no_statistics(client, root):
    # The model of a velocity map can have pixels without a value. The
    # option missing_residual must say what such a pixel costs, and it
    # is not set.
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10.0, CRPIX1=10.5, CDELT1=-1 / 3600,
        CTYPE2='DEC--TAN', CRVAL2=-30.0, CRPIX2=5.5, CDELT2=1 / 3600))
    fits.writeto(
        pathlib.Path(root, 'study/map.fits'), np.ones((10, 20)), header)
    seen, _ = evaluated(client, through(
        dict(type='pixel_moments', orders=[1], spectral=CUBE['spectral']),
        GAS, dataset=dict(
            type='pixel_moments', moment1=dict(data='map.fits', error=1))))
    assert seen['statistics'] is None
    [problem] = seen['problems']
    assert problem['message'].startswith('no statistics: missing_residual')


def test_the_velocities_of_an_evaluation_are_said_as_stated(client, root):
    def axis(of):
        return evaluated(client, of)[0]['spectral_axis']
    # The options of an observation or the header of its data describe
    # the velocities
    stated = axis(through(CUBE | dict(spectral=dict(
        size=3, step=20, rval=500, rest='6562.8 Angstrom', medium='air',
        frame='barycentric')), GAS))
    assert stated == dict(
        quantity='velocity', unit='km s-1', convention='optical',
        medium='air', frame='barycentric',
        rest=dict(value=pytest.approx(6562.8), unit='Angstrom'),
        values=pytest.approx([480, 500, 520]))
    write_cube(
        root, 'hi.fits', np.ones((3, 10, 20)), CTYPE3='VRAD', CUNIT3='km/s',
        CRVAL3=500, CRPIX3=2, CDELT3=20, RESTFRQ=1420.405752e6,
        SPECSYS='LSRK')
    assert axis(through(
        dict(type='pixel_spectra'), GAS, dataset=dict(
            type='pixel_spectra', data='data/hi.fits', error=1))) \
        == stated | dict(
            convention='radio', medium=None, frame='lsrk',
            rest=dict(value=pytest.approx(1.420405752), unit='GHz'))
    # What neither of them gives is None
    unstated = axis(through(CUBE, GAS))
    assert (unstated['convention'], unstated['frame'], unstated['rest']) \
        == ('radio', None, None)


@pytest.mark.parametrize('kind', ['model', 'mock'])
def test_a_file_of_an_evaluation_has_its_unit_and_its_beam(client, kind):
    # The observation has no data. Its options give the unit and the
    # beam.
    seen = through(CUBE | dict(
        unit='mJy/beam', instrument=dict(
            psf=dict(type='gauss', bmaj=6, bmin=4.5, bpa=30)),
        noise=dict(type='gauss', rms=0.1)), GAS, with_mock=True)
    response = client.post('/api/v1/evaluations/fits', json=dict(
        of=seen, item='spectra', kind=kind))
    with fits.open(io.BytesIO(response.content)) as hdus:
        header = hdus[0].header
    beam = [header[card] for card in ('BMAJ', 'BMIN', 'BPA')]
    assert beam == pytest.approx([6 / 3600, 4.5 / 3600, 30])
    assert astropy.units.Unit(header['BUNIT']) \
        == astropy.units.Unit('mJy/beam')


def test_a_lensed_galaxy_has_no_rotation_along_a_line(client):
    # Behind a lens the major axis is not a straight line on the sky.
    # The galaxy at the lower redshift is in front of the lens.
    def rotation(redshift):
        info, _ = evaluated(client, setup_of(dict(
            driver=dict(type='host'),
            galaxies=[dict(redshift=redshift, components=[dict(
                type='line_thin_disk', loose=False, tilted=False,
                rnodes=list(range(8)), rptraits=dict(type='exponential'),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))])],
            lenses=[dict(
                name='lens', redshift=0.5, source_redshift=1.5,
                pieces=[dict(type='sie')])],
            observations=[dict(
                type='pixel_spectra', size=[16, 12],
                spectral=dict(
                    size=24, step=10, rval=-115, convention='radio'))],
            params=dict(properties=dict(
                xpos=0, ypos=0, posa=30, incl=30, rpt_a=1, rpt_s=3, vsys=0,
                vpt_rt=0.1, vpt_vt=100, dpt_a=10,
                lens_sie_theta_e=2, lens_sie_q=0.8, lens_sie_posa=0,
                lens_sie_xpos=0, lens_sie_ypos=0)))))
        return info['rotation']
    assert rotation(1.5) is None
    assert rotation(0.2) is not None


def test_a_run_is_evaluated_at_its_best_fit(client, root):
    # The run has two galaxies. Each part of the model can also be
    # evaluated alone.
    of = dict(kind='run', run_id=write_pair(root))
    whole, _ = evaluated(client, of)
    assert whole['parts'] == ['east', 'west']
    assert whole['placement']['centre'] == [-6, 0]
    west, _ = evaluated(client, of | dict(part='west'))
    assert west['placement']['centre'] == [6, 0]
    assert kinds_of(west) == ['model']
    refused = client.post('/api/v1/evaluations', json=dict(
        of=of | dict(part='north')))
    assert refused.status_code == 422 and 'north' in refused.text
    # The files of the best fit can have an older version of the format
    best = pathlib.Path(root, of['run_id'], 'fit/restart.yaml')
    best.write_text(best.read_text(encoding='utf-8').replace(
        f'version: {FORMAT_VERSION}', f'version: {FORMAT_VERSION - 1}', 1),
        encoding='utf-8')
    again, _ = evaluated(client, of)
    assert again['revision'] != whole['revision']
    assert again['placement'] == whole['placement']


def test_a_run_without_a_best_fit_is_not_evaluated(client, root):
    run_id = write_run_of(root, 'disk', 1)
    refused = client.post(
        '/api/v1/evaluations', json=dict(of=dict(kind='run', run_id=run_id)))
    assert refused.json()['type'] == 'wrong-state'
    assert refused.json()['detail'] == 'disk, run 1 has no best fit'


def test_a_run_that_goes_is_evaluated_anew_once_it_has_a_solution(
        client, root):
    solution = yaml.load(pathlib.Path(
        root, write_pair(root), 'fit/restart.yaml'))
    tried = copy.deepcopy(solution)
    tried['params']['properties']['east_xpos'] = -3
    of = dict(kind='run', run_id='study/runs/pair/2')

    def centre():
        return evaluated(client, of)[0]['placement']['centre']

    folder = pathlib.Path(root, of['run_id'])
    with gbkfit.outputs.create(str(folder), 'fit') as (
            writer):
        writer.write('fit/best.yaml', 'best_config', tried)
        # The files are made to look old, because the server keeps an
        # evaluation only if its files were not written just now
        for file in ('fit/best.yaml', gbkfit.outputs.MANIFEST):
            os.utime(writer.filename(file), (1, 1))
        assert centre() == [-3, 0]
        writer.write('fit/restart.yaml', 'restart_config', solution)
        assert centre() == [-6, 0]


def test_the_moments_of_a_part_are_where_the_data_have_signal(client, root):
    # The first of the 5 rows has a line of 20 above noise of 1. The
    # model is in the middle of this row.
    values = np.random.default_rng(3).normal(0, 1, (11, 5, 9))
    values[4:7, 0] += 20
    write_cube(
        root, 'cube.fits', values, CTYPE3='VRAD', CRVAL3=0, CRPIX3=1,
        CDELT3=10, CUNIT3='km/s')
    components = [
        dict(name=name, type='line_point', kinematics=dict(type='gauss'))
        for name in ('one', 'two')]
    of = setup_of(dict(
        driver=dict(type='host'), galaxies=[dict(components=components)],
        observations=[dict(type='pixel_spectra', instrument=None)],
        datasets=[dict(
            type='pixel_spectra', data='data/cube.fits', error=1.0)],
        params=dict(properties={
            f'{name}_{key}': value for name in ('one', 'two')
            for key, value in dict(
                xpos=0, ypos=-2, vsys=50, disp=8, flux=1000).items()})))
    part = of | dict(part='two')
    asked = dict(view='moments', maps=['moment0'], kinds=['model'])
    (alone, masked), arrays = viewed(
        client, part, asked, asked | dict(mask_of=of))
    # Without data the moments of the model are measured everywhere
    assert (alone['mask'], alone['noise']) == ('none', None)
    assert (masked['mask'], masked['noise']) == ('signal', 'given')
    assert np.isfinite(arrays['0/model/moment0']).all()
    signal = np.zeros((5, 9), bool)
    signal[0] = True
    np.testing.assert_array_equal(
        np.isfinite(arrays['1/model/moment0'])[1:], signal[1:])
    [profiles], _ = viewed(client, part, dict(
        view='profiles', kinds=['model'], mask_of=of))
    assert profiles['npixels'] == 9


def test_an_evaluation_that_is_shared_is_of_the_files_as_they_are(
        server, root, monkeypatch):
    # A file changes while the first client waits. The second client
    # asks for the same evaluation and must get the new state.
    async def main():
        render = server.renders.render
        rendered, answered = asyncio.Event(), asyncio.Event()

        async def held(request, gone=None):
            result = await render(request, gone)
            rendered.set()
            await answered.wait()
            return result

        def ask():
            return asyncio.create_task(server.evaluations.evaluation(
                EvaluationRequest.model_validate(dict(
                    of=dict(kind='setup', project='study', setup='disk'),
                    views=[dict(view='planes', kinds=['model'])])),
                asyncio.Event().wait))
        monkeypatch.setattr(server.renders, 'render', held)
        first = ask()
        await rendered.wait()
        params = pathlib.Path(root, 'study/params/disk.yaml')
        params.write_bytes(
            params.read_bytes().replace(b'rpt_a: 1', b'rpt_a: 2'))
        second = ask()
        await asyncio.sleep(0)
        answered.set()
        _, old = await first
        _, new = await second
        np.testing.assert_allclose(new['0/model'], 2 * old['0/model'])
    asyncio.run(main())


def test_a_model_is_evaluated_once_for_all_its_views(
        client, server, disk, monkeypatch):
    rendered, render = [], server.renders.render
    subjects = gbkfit_server.evaluation.subjects

    async def counted(task, gone=None):
        rendered.append(task.title)
        return await render(task, gone)

    def count(name):
        evaluate = getattr(subjects, name)

        def counted_too(*args):
            rendered.append('evaluated')
            return evaluate(*args)
        monkeypatch.setattr(subjects, name, counted_too)
    monkeypatch.setattr(server.renders, 'render', counted)
    count('evaluate_alone')
    count('evaluate_setup')
    count('evaluate_through')
    of, plane = setup_of(disk), dict(view='planes', kinds=['model'])
    info, first = evaluated(client, of, plane)
    # An evaluation does not keep the arrays in memory. The first view
    # after it gets them from the worker, which does not evaluate the
    # model again. Then the arrays stay in memory.
    for _ in range(2):
        (view,), arrays = viewed(client, of, plane)
        assert view == info['views'][0]
        np.testing.assert_array_equal(arrays['0/model'], first['0/model'])
    again, arrays = evaluated(client, of, plane)
    assert again == info
    np.testing.assert_array_equal(arrays['0/model'], first['0/model'])
    assert rendered == ['disk at its start', 'evaluated', 'disk at its start']
    rendered.clear()
    # A galaxy with another title is not evaluated again
    for title in ('one', 'another'):
        evaluated(client, through('image', 'disk', title=title))
    assert rendered == [
        'galaxy one through image', 'evaluated',
        'galaxy another through image']
    rendered.clear()
    # The same holds for a galaxy alone
    alone = dict(kind='galaxy', project='study', content=GAS, size=32)
    evaluated(client, alone, plane)
    viewed(client, alone, plane)
    assert rendered == [
        'a galaxy, cube sky', 'evaluated', 'a galaxy, cube sky']
    # A piece that the setup names is changed
    path = pathlib.Path(server.workspace.root, 'study/params/disk.yaml')
    path.write_text(path.read_text(encoding='utf-8').replace(
        'posa: 30', 'posa: 40'), encoding='utf-8')
    changed, _ = evaluated(client, of)
    assert changed['placement']['position_angle'] == 40
    assert changed['revision'] != info['revision']
