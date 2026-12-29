"""
The routes of what the library offers: the fitters, the schema, the
types of components and the lines.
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
    # Each of a role and a shape, with their titles
    dust = types['dust_cone']
    assert (dust['role'], dust['role_title'], dust['shape'],
            dust['shape_title']) == ('dust', 'Dust', 'cone', 'Cone')
    # In the order people read them, with the heights of its traits,
    # and the options of its role in their places
    parts = [
        (part['option'], part['heights'])
        for part in types['line_thick_disk']['parts']]
    assert parts[:3] == [
        ('rnodes', None), ('rptraits', 'rhtraits'), ('vptraits', 'vhtraits')]
    assert ('lines', None) in parts and ('self_absorption', None) in parts
    assert [part['option'] for part in types['dust_cone']['parts']] == [
        'rnodes', 'rptraits', 'sptraits', 'law']
    # A type without traits takes none (a point: its kinematics and its
    # light)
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
    # As the library evaluates the example of each in a cube; those of
    # particles have no file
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
    # A cone takes only some density traits, and flows out or around
    assert 'spiral' in takes['line_thin_disk']['traits']['rpt']
    assert 'spiral' not in takes['line_cone']['traits']['rpt']
    # A thin disk has no heights but the vertical equilibrium that it
    # does not draw, warps out of its plane, or speeds away from it; a
    # thick one has them; the equilibrium of the dispersion is no trait,
    # but the option equilibrium of a thick disk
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
    # Of another library, all of it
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
    # Multi-start takes the properties of the optimizer it runs
    assert kinds['multistart']['properties'] is None
    # By family, the quickest first
    families = [k['family'] for k in kinds.values()]
    assert families.index('least_squares') < families.index('nested')


def test_a_fitter_is_described(client):
    def problems(fitter):
        return described(client, 'fitter', fitter)['problems']
    assert problems(dict(type='emcee', nwalkers=32, nsteps=100)) == []
    [problem] = problems(dict(type='emcee', nsteps=0))
    assert (problem['severity'], problem['path']) == ('error', ['nsteps'])
    # A problem of two options, at the one that fixes it
    [problem] = problems(dict(type='emcee', nsteps=100, burnin=200))
    assert problem['path'] == ['burnin']
    assert problem['message'].endswith('must be below nsteps (100); it is 200')


def shapes(schema):
    """Yield the shapes that the options of a schema can have."""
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
    # In the schema, each has the options that a new piece starts with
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
    # But for where it writes, which the server says
    assert 'output_dir' not in cube['properties']
    assert 'file_d' in cube['required'] and 'unit' not in cube['required']
    assert cube['properties']['minify'] == dict(type='boolean')
    assert cube['properties']['unit']['default'] is None


def test_the_lines_of_the_catalogue_are_served(client):
    def asked(**query):
        return {line['name']: line for line in client.get(
            '/api/v1/lines', params=query).json()}
    # In the unit that people read each in
    lines = asked()
    assert lines['halpha'] == dict(
        name='halpha', rest=dict(value=pytest.approx(6564.61), unit='Angstrom'),
        values={}, velocity=None)
    assert lines['hi21']['rest'] == dict(
        value=pytest.approx(1.420405751768), unit='GHz')
    assert lines['paalpha']['rest']['unit'] == 'um'
    # In the units of an axis, in vacuum and in air: Halpha is at
    # 6562.80 Angstrom in air; lines of the other kind have none
    lines = asked(units=['nm', 'MHz'])
    assert lines['halpha']['values'] == dict(
        nm=pytest.approx(656.461), MHz=None)
    assert lines['hi21']['values'] == dict(
        nm=None, MHz=pytest.approx(1420.405751768))
    air = asked(units='Angstrom', medium='air')
    assert air['halpha']['values'] == dict(
        Angstrom=pytest.approx(6562.797, abs=1e-3))
    # Their velocities from a rest, in its convention: [NII] 6583 is
    # some 940 km/s (optical) from Halpha
    near = asked(near='6564.61 Angstrom')
    assert near['halpha']['velocity'] == pytest.approx(0, abs=1e-6)
    assert near['nii6583']['velocity'] == pytest.approx(940, abs=10)
    assert client.get('/api/v1/lines', params=dict(
        units=['nm', 'km/s'])).status_code == 422
