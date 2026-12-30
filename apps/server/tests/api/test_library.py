"""
The routes that describe the library: the types of components, the
fitters, the schema of the options, and the catalogue of lines.
"""

import pytest

import gbkfit
from gbkfit.model import LinesTracer, View, component_parser

from answers import described


def test_each_type_of_component_is_given_with_its_parts(client):
    types = client.get('/api/v1/library').json()['component_types']
    assert list(types)[:3] == [
        'line_thin_disk', 'line_thick_disk', 'line_cone']
    assert len(types) == 18 and 'dust_spheroid' in types
    # Each type has a role and a shape, with their titles
    dust = types['dust_cone']
    assert (dust['role'], dust['role_title'], dust['shape'],
            dust['shape_title']) == ('dust', 'Dust', 'cone', 'Cone')
    # The parts are in the order in which people read them. A trait
    # along the radius comes with its trait of heights, and the options
    # of the role have their places too.
    parts = [
        (part['option'], part['heights'])
        for part in types['line_thick_disk']['parts']]
    assert parts[:3] == [
        ('rnodes', None), ('rptraits', 'rhtraits'), ('vptraits', 'vhtraits')]
    assert ('lines', None) in parts and ('self_absorption', None) in parts
    assert [part['option'] for part in types['dust_cone']['parts']] == [
        'rnodes', 'rptraits', 'sptraits', 'law']
    # A point has no traits. It has a kinematics and its bands.
    assert [part['option'] for part in types['continuum_point']['parts']] \
        == ['kinematics', 'bands']
    assert types['continuum_point']['traits'] == {}
    assert types['continuum_point']['directions'] == []


def test_each_type_of_component_says_its_height_and_its_depth(client):
    types = client.get('/api/v1/library').json()['component_types']
    assert {
        type_['shape'] for type_ in types.values() if not type_['has_height']
    } == {'thin_disk', 'point'}
    particles = types['line_particles']
    assert particles['has_height'] and not particles['has_depth']
    # The library decides whether a component needs a depth axis in a
    # cube. Types of particles are left out, because their examples name
    # files that do not exist.
    cube = View(spectral=True, tracer=LinesTracer())
    examples = [
        example for member in gbkfit.schema()['$defs']['component']['oneOf']
        for example in member.get('examples', ())
        if not example['type'].endswith('particles')]
    assert len(examples) == 16
    for example in examples:
        assert component_parser.load(example).needs_depth(cube) \
            == types[example['type']]['has_depth'], example['type']


def test_the_traits_each_type_of_component_takes_are_given(client):
    takes = client.get('/api/v1/library').json()['component_types']
    # A cone accepts only some density traits, and its velocities are
    # outwards or tangential
    assert 'spiral' in takes['line_thin_disk']['traits']['rpt']
    assert 'spiral' not in takes['line_cone']['traits']['rpt']
    # A thin disk has no traits of heights, no warps out of its plane
    # and no velocities away from it. The only exception is the vertical
    # equilibrium, which is not drawn. A thick disk has all of these.
    # The equilibrium of its dispersion is an option and not a trait.
    assert takes['line_thin_disk']['traits']['rht'] == ['equilibrium']
    assert 'equilibrium' in takes['line_thick_disk']['traits']['rht']
    assert 'equilibrium' not in takes['line_thick_disk']['traits']['dpt']
    for kind in ('vht', 'dht', 'zpt'):
        assert takes['line_thin_disk']['traits'][kind] == []
        assert takes['line_thick_disk']['traits'][kind]
    assert 'away' not in takes['line_thin_disk']['directions']
    assert 'away' in takes['line_thick_disk']['directions']
    assert set(takes['line_cone']['directions']) == {'tan', 'out'}
    assert takes['line_cone']['dispersion_directions'] == ['iso']
    assert 'mass' not in takes['continuum_spheroid']['traits']['vpt']


def test_the_library_is_sent_once_to_a_client_that_keeps_it(client):
    first = client.get('/api/v1/library')
    again = client.get('/api/v1/library', headers={
        'If-None-Match': first.headers['ETag']})
    assert (first.status_code, again.status_code) == (200, 304)
    assert first.json()['version'] and not again.content
    assert again.headers['ETag'] == first.headers['ETag']
    # A client with another version gets the whole library
    assert client.get('/api/v1/library', headers={
        'If-None-Match': '"another"'}).json() == first.json()


def test_the_schema_of_the_configurations_is_served(client):
    schema = client.get('/api/v1/library').json()['options_schema']
    assert {'psf', 'lsf'} <= set(schema['$defs'])


def test_the_kinds_of_fitters_say_what_they_are_and_give(client):
    kinds = {
        kind['type']: kind
        for kind in client.get('/api/v1/library').json()['fitter_kinds']}
    emcee = kinds['emcee']
    assert (emcee['family'], emcee['family_title'], emcee['provides']) == (
        'mcmc', 'MCMC', ['posterior'])
    assert emcee['is_batched'] is True
    assert {'prior', 'width'} <= set(emcee['properties'])
    assert kinds['scipy.least_squares']['needs'] == ['residuals']
    assert kinds['nautilus']['min_free'] == 2
    # The properties of the multi-start fitter depend on the optimizer
    # that it runs
    assert kinds['multistart']['properties'] is None
    # The fitters are sorted by family, the fastest first
    families = [k['family'] for k in kinds.values()]
    assert families.index('least_squares') < families.index('nested')


def test_a_fitter_is_described(client):
    def problems(fitter):
        return described(client, 'fitter', fitter)['problems']
    assert problems(dict(type='emcee', nwalkers=32, nsteps=100)) == []
    [problem] = problems(dict(type='emcee', nsteps=0))
    assert (problem['severity'], problem['path']) == ('error', ['nsteps'])
    # Two options contradict each other. The problem is at the option to
    # change.
    [problem] = problems(dict(type='emcee', nsteps=100, burnin=200))
    assert problem['path'] == ['burnin']
    assert problem['message'].endswith('must be below nsteps (100); it is 200')


def shapes(schema):
    """Yield every set of options that a schema accepts."""
    if 'oneOf' not in schema:
        yield schema
    for each in schema.get('oneOf', ()):
        yield from shapes(each)


def test_the_folders_of_pieces_are_served_with_their_options(client):
    library = client.get('/api/v1/library').json()
    folders = {folder.pop('folder'): folder
               for folder in library['piece_folders']}
    assert folders['psfs'] == dict(family='psf', options='#/$defs/psf')
    assert folders['galaxies'] == dict(family=None, options='#/$defs/Galaxy')
    assert folders.pop('comparisons') == dict(family=None, options=None)
    # A new piece has only options that the schema of its folder has
    for name, folder in folders.items():
        schema = library['options_schema']
        for key in folder['options'].split('/')[1:]:
            schema = schema[key]
        new = client.post('/api/v1/pieces', json=dict(
            kind='template', project='study', folder=name, name='new'))
        content = new.json()['content']
        assert any(set(content) <= set(shape['properties'])
                   for shape in shapes(schema)), name


def test_the_options_of_the_preparations_are_served(client):
    tasks = client.get('/api/v1/library').json()['preparation_options']
    assert set(tasks) == {
        'prep_pixel_brightness', 'prep_pixel_spectra', 'prep_pixel_moments'}
    cube = tasks['prep_pixel_spectra']
    # The server decides where a preparation writes, so output_dir is
    # not an option
    assert 'output_dir' not in cube['properties']
    assert 'file_d' in cube['required'] and 'unit' not in cube['required']
    assert cube['properties']['minify'] == dict(type='boolean')
    assert cube['properties']['unit']['default'] is None


def test_the_lines_of_the_catalogue_are_served(client):
    def asked(**query):
        return {line['name']: line for line in client.get(
            '/api/v1/lines', params=query).json()}
    # Each line has the unit in which people quote it
    lines = asked()
    assert lines['halpha'] == dict(
        name='halpha', rest=dict(value=pytest.approx(6564.61), unit='Angstrom'),
        values={}, velocity=None)
    assert lines['hi21']['rest'] == dict(
        value=pytest.approx(1.420405751768), unit='GHz')
    assert lines['paalpha']['rest']['unit'] == 'um'
    # The values can be asked for in other units, in vacuum or in air:
    # Halpha is at 6562.80 Angstrom in air. A wavelength has no value in
    # a unit of frequency, and a frequency has none in a unit of length.
    lines = asked(units=['nm', 'MHz'])
    assert lines['halpha']['values'] == dict(
        nm=pytest.approx(656.461), MHz=None)
    assert lines['hi21']['values'] == dict(
        nm=None, MHz=pytest.approx(1420.405751768))
    air = asked(units='Angstrom', medium='air')
    assert air['halpha']['values'] == dict(
        Angstrom=pytest.approx(6562.797, abs=1e-3))
    # The velocities are relative to a given rest, in the convention of
    # its quantity. [NII] 6583 is about 940 km/s (optical) from Halpha.
    near = asked(near='6564.61 Angstrom')
    assert near['halpha']['velocity'] == pytest.approx(0, abs=1e-6)
    assert near['nii6583']['velocity'] == pytest.approx(940, abs=10)
    assert client.get('/api/v1/lines', params=dict(
        units=['nm', 'km/s'])).status_code == 422
