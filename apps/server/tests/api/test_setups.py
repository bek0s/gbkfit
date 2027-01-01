"""The routes that describe and check the setups of projects."""

import copy

import pytest

import gbkfit.model
from gbkfit_server.limits import ServerLimits

import pieces
from answers import described
from builders import RENDERED, write_data


def test_a_setup_gives_each_parameter_the_file_of_its_layer(client, setup):
    # The edited setup has a layer with the inclination after the params
    # piece of the galaxy. The parameter gets its value from the last
    # layer that has it. A parameter without a value has no layer.
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['params'] = ['disk', dict(properties=dict(incl=60))]
    info = described(client, 'setup', content, setup='disk')
    assert info['problems'] == []
    by_name = {p['name']: p for p in info['parameters']}
    assert by_name['posa']['layer'] == 'params/disk.yaml'
    assert by_name['posa']['properties'] == dict(posa=30)
    assert by_name['incl']['layer'] == 'setups/disk.yaml'
    assert by_name['incl']['properties'] == dict(incl=60)
    assert by_name['incl']['item'] == '' and by_name['incl']['unit'] == 'deg'
    assert by_name['rpt_s']['layer'] == 'params/disk.yaml'
    # Each parameter has a valid range, a period, and an owner: here the
    # component of the galaxy
    assert by_name['incl']['valid_range'] == dict(
        min=None, max=None, is_min_exclusive=False,
        is_max_exclusive=False)
    assert by_name['posa']['period'] == 360
    assert by_name['incl']['owner'] == ['galaxies', 0, 'components', 0]
    content['params'].append(dict(properties=dict(nothing=1)))
    problems = described(client, 'setup', content, setup='disk')['problems']
    assert any('nothing' in p['message'] for p in problems)


def test_a_parameter_is_of_the_item_that_makes_it(client):
    # The name of a parameter can begin with the names of several items.
    # a_b_incl belongs to the disk b of the galaxy a, and not to the
    # galaxy a_b.
    def galaxy(name, *disks):
        return dict(name=name, components=[
            RENDERED['components'][0] | dict(name=disk) for disk in disks])
    image = dict(type='pixel_spectra', size=[8, 8], step=1, spectral=dict(
        size=8, step=20, convention='radio'), flux_scale='one')
    info = described(client, 'setup', dict(
        galaxies=[galaxy('a', 'b'), galaxy('a_b', 'c')],
        observations=[image | dict(name='a_b_hi')], params=[]), setup='two')
    items = {p['name']: p['item'] for p in info['parameters']}
    assert (items['a_b_incl'], items['a_b_c_incl']) == ('a', 'a_b')
    assert items['a_b_hi_flux_scale'] == 'a_b_hi'


def test_a_value_at_a_ring_of_a_setup_has_the_radius_of_the_ring(client):
    disk = RENDERED['components'][0] | dict(
        name='gas', tilted=True, rnodes=[0, 3, 9])
    info = described(client, 'setup', dict(
        galaxies=[dict(components=[disk])],
        observations=[dict(
            type='pixel_spectra', name='hi', size=[8, 8], step=1,
            spectral=dict(size=8, step=20, convention='radio'),
            flux_scale='one')], params=[]), setup='rings')
    by_name = {p['name']: p for p in info['parameters']}
    assert by_name['gas_posa']['radii'] == [0, 3, 9]
    assert by_name['gas_posa']['key'] == 'posa'
    assert by_name['gas_vsys']['radii'] is None
    assert by_name['hi_flux_scale']['radii'] is None
    assert by_name['hi_flux_scale']['key'] == 'flux_scale'


def test_a_setup_warns_of_a_galaxy_that_starts_off_its_data(client):
    # The cube covers 155 to 445 km/s, and 40 x 20 arcsec around the
    # origin
    galaxy = copy.deepcopy(RENDERED)
    del galaxy['components'][1]
    cube = dict(
        type='pixel_spectra', name='hi', size=[20, 10], step=2,
        spectral=dict(size=30, step=10, rval=300, convention='radio'))

    def warnings(**values):
        info = described(client, 'setup', dict(
            galaxies=[galaxy], observations=[cube],
            params=dict(properties=values)), setup='off')
        return {
            p['path'][-1]: p['message'] for p in info['problems']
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
    # The flux scale can be solved for an observation with a flux scale.
    # If other observations have data, one without data is left out. The
    # setup can then be fitted with the suggested option.
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    observation = pieces.read(client, 'observations', 'image').json()['content']

    def solved(properties, *datasets):
        content['observations'] = [
            observation | dict(name=name, flux_scale='one')
            for name in ('a', 'b')[:len(datasets)]]
        content['datasets'] = list(datasets)
        content['fitter'] = dict(type='scipy.least_squares')
        content['params'] = ['disk', dict(properties=properties)]
        info = described(client, 'setup', content, setup='disk')
        return info, {p['name']: p['solve'] for p in info['parameters']}

    solve = dict(type='gauss', mean=1, std=0.5, min=0)
    info, solves = solved({}, 'map')
    assert any('no value' in p['message'] for p in info['problems'])
    assert solves['a_flux_scale'] == solve
    assert solves['incl'] is None
    assert solved({}, None)[1]['a_flux_scale'] == solve
    info, _ = solved(dict(a_flux_scale=dict(solve=solve)), 'map')
    assert info['problems'] == [] and info['fit_problem'] is None
    _, solves = solved({}, 'map', None)
    assert solves['a_flux_scale'] == solve
    assert solves['b_flux_scale'] is None
    assert [p['name'] for p in info['parameters']
            if p['is_solved_by_default']] == ['a_flux_scale']


def test_a_setup_says_how_its_light_and_its_sky_are_solved(
        client, root, setup):
    # The prior is wide around the start value, or flat without one that
    # says what is wide
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    observation = pieces.read(client, 'observations', 'image').json()['content']
    content |= dict(
        galaxies=[dict(components=[dict(
            type='continuum_spheroid', name='bulge', rmax=10,
            profile=dict(type='sersic'))])],
        observations=[observation | dict(name='r', background='constant')],
        fitter=dict(type='scipy.least_squares'))

    def parameters(datasets, **properties):
        content.update(
            datasets=datasets, params=dict(properties=dict(
                bulge_re=2, bulge_n=4, bulge_xpos=0, bulge_ypos=0)
                | properties))
        info = described(client, 'setup', content, setup='disk')
        return info, {p['name']: p for p in info['parameters']}

    for datasets in ([None], ['map']):
        _, params = parameters(datasets, bulge_ie=dict(value=5, min=0))
        light = params['bulge_ie']
        assert light['solve'] == dict(
            type='gauss', mean=5, std=5000, min=0, likelihood='profiled')
        assert not light['is_solved_by_default']
        assert params['r_background']['solve'] == dict(
            type='gauss', mean=0, std=1e30, likelihood='profiled')
        assert params['bulge_re']['solve'] is None
    solves = {
        name: dict(solve=params[name]['solve'])
        for name in ('bulge_ie', 'r_background')}
    assert parameters(['map'], **solves)[0]['problems'] == []
    # A prior without its width says so at the option
    del solves['r_background']['solve']['std']
    [problem] = parameters(['map'], **solves)[0]['problems']
    assert problem['path'] == [
        'params', 'properties', 'r_background', 'solve', 'std']


def test_a_setup_says_what_the_step_of_a_free_value_is_a_fraction_of(
        client, setup):
    # The step is a fraction of the value, or of 1% of the range if this
    # is larger
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['params'].append(dict(properties=dict(
        incl=dict(value=50, min=20, max=80),
        posa=dict(value=0, min=-90, max=90), xpos=1)))
    info = described(client, 'setup', content, setup='disk')
    scales = {p['name']: p['step_scale'] for p in info['parameters']}
    assert scales['incl'] == 50
    assert scales['posa'] == pytest.approx(1.8)
    assert scales['xpos'] is None


def test_a_setup_says_why_it_cannot_be_fitted(client, root, setup):
    # The reasons come in order: no fitter, no data, and then none
    def problem(content):
        return described(client, 'setup', content, setup='disk')['fit_problem']

    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    assert 'needs a fitter' in problem(content)
    content['fitter'] = dict(type='scipy.least_squares')
    assert 'needs data' in problem(content)
    content['datasets'] = ['map']
    assert problem(content) is None


def test_a_setup_gives_the_grid_of_each_observation_as_a_fit_makes_it(
        client, root, setup):
    # The grid comes from the data: 6 x 5 pixels of 1 arcsec. An image
    # has no channels.
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    content['datasets'] = ['map']
    [observation] = described(client, 'setup', content, setup='disk')['observations']
    assert (observation['field']['nx'], observation['field']['ny']) == (6, 5)
    assert observation['field']['pixel_scale'] == pytest.approx([1, 1])
    assert observation['channels'] is None


def test_a_setup_gives_the_errors_of_the_data_of_each_observation(
        client, root, setup):
    # The errors come from the dataset. Without errors every value has
    # an error of 1 in its unit, with a warning from the library.
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']

    def with_data(dataset):
        content['datasets'] = [dataset]
        return described(client, 'setup', content, setup='disk')
    [[errors]] = with_data('map')['errors']
    assert errors == dict(
        item='brightness', unit=None, has_errors=True, is_unit_noise=False)
    info = with_data(dict(
        type='pixel_brightness', data='data/map.fits', unit='Jy/beam'))
    assert info['errors'] == [[dict(
        item='brightness', unit='Jy beam-1', has_errors=False,
        is_unit_noise=True)]]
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
    info = described(client, 'setup', options, setup='disk')
    assert info['derived'] == dict(half='rpt_s / 2', twice='2 * rpt_s')
    assert info['joint_priors'] == [prior]
    options['params'] = ['disk']
    info = described(client, 'setup', options, setup='disk')
    assert (info['derived'], info['joint_priors']) == ({}, [])


def test_a_setup_is_described_as_it_is_saved(client, setup):
    # A setup can be described by its name alone. If it does not exist,
    # the error says so.
    content = pieces.read(client, 'setups', 'disk').json()['content']
    asked = dict(project='study', setup='disk')
    saved = client.post('/api/v1/descriptions/setup', json=asked)
    assert saved.json() == described(client, 'setup', content, setup='disk')
    assert client.post(
        '/api/v1/descriptions/setup', json=asked | dict(setup='none')
    ).status_code == 404


def test_the_setups_of_a_project_are_checked(client, root, setup):
    # The checks have the problems of the descriptions. A setup is
    # checked again only if its files have changed.
    def checks():
        while True:
            answer = client.get(
                '/api/v1/setup-checks', params=dict(project='study')).json()
            if answer['nleft'] == 0:
                return {
                    check.pop('setup'): check for check in answer['checks']}
    write_data(root)
    content = pieces.read(client, 'setups', 'disk').json()['content']
    pieces.create(client, 'setups', 'fit', content | dict(
        datasets=['map'], fitter=dict(type='scipy.least_squares')))
    pieces.create(client, 'setups', 'lost', content | dict(
        galaxies=['nowhere']))
    found = checks()
    assert list(found) == ['disk', 'fit', 'lost']
    for name, check in found.items():
        info = client.post('/api/v1/descriptions/setup', json=dict(
            project='study', setup=name)).json()
        assert check == {key: info[key] for key in check}
    assert found['fit'] == dict(problems=[], fit_problem=None)
    assert 'needs a fitter' in found['disk']['fit_problem']
    assert 'nowhere' in found['lost']['problems'][0]['message']
    # A piece that a setup names is changed, and a missing one is
    # created
    galaxy = pieces.read(client, 'galaxies', 'disk').json()['content']
    pieces.create(client, 'galaxies', 'nowhere', galaxy, values={})
    assert checks()['lost'] == found['disk']
    pieces.write(client, 'datasets', 'map', dict(type='pixel_brightness'))
    assert checks()['fit']['problems']


@pytest.mark.parametrize('limits', [ServerLimits(check_seconds=0)])
def test_the_setups_that_take_long_are_checked_as_it_is_asked_again(
        client, setup):
    content = pieces.read(client, 'setups', 'disk').json()['content']
    for name in 'ab':
        pieces.create(client, 'setups', name, content)
    seen = []
    for _ in range(4):
        answer = client.get(
            '/api/v1/setup-checks', params=dict(project='study')).json()
        seen.append((len(answer['checks']), answer['nleft']))
    assert seen == [(1, 2), (2, 1), (3, 0), (3, 0)]


@pytest.mark.parametrize('limits', [ServerLimits(check_seconds=0)])
def test_the_setups_asked_for_first_are_checked_first(client, setup):
    content = pieces.read(client, 'setups', 'disk').json()['content']
    for name in 'abc':
        pieces.create(client, 'setups', name, content)
    seen = []
    for first in (['c', 'gone'], ['disk', 'c', 'b'], []):
        answer = client.get('/api/v1/setup-checks', params=dict(
            project='study', first=first)).json()
        seen.append([check['setup'] for check in answer['checks']])
    assert seen == [['c'], ['c', 'disk'], ['a', 'c', 'disk']]
