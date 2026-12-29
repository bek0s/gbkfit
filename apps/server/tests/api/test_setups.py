"""The route that describes the setups of projects."""

import copy

import pytest

import gbkfit.model

import pieces
from builders import RENDERED, write_data


def test_a_setup_gives_each_parameter_the_file_of_its_layer(client, setup):
    # As edited: a layer in place after the params piece of the galaxy
    # replaces its inclination; a parameter no layer gives has none
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['params'] = ['disk', dict(properties=dict(incl=60))]
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()
    assert info['problems'] == []
    by_name = {p['name']: p for p in info['parameters']}
    assert by_name['posa']['source'] == 'params/disk.yaml'
    assert by_name['posa']['properties'] == dict(posa=30)
    assert by_name['incl']['source'] == 'setups/disk.yaml'
    assert by_name['incl']['properties'] == dict(incl=60)
    assert by_name['incl']['item'] == '' and by_name['incl']['unit'] == 'deg'
    assert by_name['rpt_s']['source'] == 'params/disk.yaml'
    # Each with its valid range and period, and the option of the setup
    # that makes it: the component of its galaxy
    assert by_name['incl']['range'] == dict(
        min=None, max=None, min_exclusive=False, max_exclusive=False)
    assert by_name['posa']['period'] == 360
    assert by_name['incl']['owner'] == ['galaxies', 0, 'components', 0]
    content['params'].append(dict(properties=dict(nothing=1)))
    problems = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()['problems']
    assert any('nothing' in p['message'] for p in problems)


def test_a_setup_warns_of_a_galaxy_that_starts_off_its_data(client):
    # A cube from 155 to 445 km/s, 40 by 20 arcsec about the origin
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    cube = dict(
        type='pixel_spectra', name='hi', size=[20, 10], step=2,
        spectral=dict(size=30, step=10, rval=300, convention='radio'))

    def warnings(**values):
        described = client.post('/api/v1/setups/describe', json=dict(
            path='study/setups/off.yaml', setup=dict(
                galaxies=[galaxy], observations=[cube],
                params=dict(properties=values)))).json()
        return {
            p['path'][-1]: p['message'] for p in described['problems']
            if p['severity'] == 'warning'}
    pdescs = gbkfit.model.galaxy_parser.load(copy.deepcopy(galaxy)).pdescs()
    values = {name: desc.default() for name, desc in pdescs.items()} \
        | dict(gas_vpt_vt=100, gas_vsys=300)
    assert warnings(**values) == {}
    assert warnings(**values | dict(gas_vsys=500, gas_xpos=30)) == dict(
        gas_xpos="the centre of the galaxy is outside the field of 'hi'",
        gas_vsys="the galaxy is at 499.58 km/s, outside the channels of "
                 "'hi' (155 to 445 km/s)")


def test_a_setup_says_how_its_flux_scales_are_taken_from_the_data(
        client, root, setup):
    # Of an observation with a flux scale, with or without data (not of
    # one without data where another has some); the setup is then
    # fitted with that solve, which the library reads
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    observation = pieces.read(client, 'observations', 'image').json()['content']

    def described(properties, *datasets):
        content['observations'] = [
            observation | dict(name=name, flux_scale='one')
            for name in ('a', 'b')[:len(datasets)]]
        content['datasets'] = list(datasets)
        content['fitter'] = dict(type='scipy.least_squares')
        content['params'] = ['disk', dict(properties=properties)]
        info = client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()
        return info, {p['name']: p['solve'] for p in info['parameters']}

    solve = dict(type='gauss', mean=1, std=0.5, min=0)
    info, solves = described({}, 'map')
    assert any('no value' in p['message'] for p in info['problems'])
    assert solves['a_flux_scale'] == solve
    assert solves['incl'] is None
    assert described({}, None)[1]['a_flux_scale'] == solve
    info, _ = described(dict(a_flux_scale=dict(solve=solve)), 'map')
    assert info['problems'] == [] and info['fit_refusal'] is None
    _, solves = described({}, 'map', None)
    assert solves['a_flux_scale'] == solve
    assert solves['b_flux_scale'] is None


def test_a_setup_says_what_the_step_of_a_free_value_is_a_fraction_of(
        client, setup):
    # The value, or 1% of its range where that is larger
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['params'].append(dict(properties=dict(
        incl=dict(value=50, min=20, max=80),
        posa=dict(value=0, min=-90, max=90), xpos=1)))
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()
    scales = {p['name']: p['step_scale'] for p in info['parameters']}
    assert scales['incl'] == 50
    assert scales['posa'] == pytest.approx(1.8)
    assert scales['xpos'] is None


def test_a_setup_says_why_it_cannot_be_fitted(client, root, setup):
    # A fit without data was a warning alone, and Run started one
    # that failed: no fitter, then no data, then it can be fitted
    def refusal(content):
        return client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()['fit_refusal']

    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    assert 'needs a fitter' in refusal(content)
    content['fitter'] = dict(type='scipy.least_squares')
    assert 'needs data' in refusal(content)
    content['datasets'] = ['map']
    assert refusal(content) is None


def test_a_setup_gives_the_grid_of_each_observation_as_a_fit_makes_it(
        client, root, setup):
    # The data win: the grid of the data of 6 x 5 pixels of 1 arcsec;
    # an image, without channels
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['datasets'] = ['map']
    [observation] = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=content)).json()['observations']
    assert (observation['field']['nx'], observation['field']['ny']) == (6, 5)
    assert observation['field']['pixel_scale'] == pytest.approx([1, 1])
    assert observation['channels'] is None


def test_a_setup_gives_the_errors_of_the_data_of_each_observation(
        client, root, setup):
    # As its fits count them: the errors of the dataset; without errors,
    # each value counts with an error of 1 in its unit, which the
    # library warns of
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']

    def described(dataset):
        content['datasets'] = [dataset]
        return client.post('/api/v1/setups/describe', json=dict(
            path=setup, setup=content)).json()
    [[errors]] = described('map')['errors']
    assert errors == dict(
        item='brightness', unit=None, given=True, unit_noise=False)
    info = described(dict(
        type='pixel_brightness', data='data/map.fits', unit='Jy/beam'))
    assert info['errors'] == [[dict(
        item='brightness', unit='Jy / beam', given=False,
        unit_noise=True)]]
    [warning] = info['problems']
    assert warning['path'] == ['datasets', 0]
    assert "each value counts with an error of 1" in warning['message']


def test_a_setup_says_what_its_layers_have_beside_its_parameters(
        client, setup):
    options = pieces.read(client, 'setups', 'disk').json()['content']
    prior = dict(type='gauss', expr='rpt_s - 2 * rpt_a', mean=0, std=1)
    options['params'] += [dict(
        derived=dict(half='rpt_s / 2', twice=dict(expr='2 * rpt_s')),
        priors=[prior])]
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=options)).json()
    assert info['derived'] == dict(half='rpt_s / 2', twice='2 * rpt_s')
    assert info['joint_priors'] == [prior]
    options['params'] = ['disk']
    info = client.post('/api/v1/setups/describe', json=dict(
        path=setup, setup=options)).json()
    assert (info['derived'], info['joint_priors']) == ({}, [])
