"""
Every route that describes or draws a piece accepts either the name of
the piece or its options, with the same result.
"""

import pytest

import pieces
from builders import RENDERED, write_data


# A piece of each folder, and the routes that use it
PIECES = {
    'galaxies': (RENDERED, [
        'descriptions/galaxy', 'descriptions/galaxy-values',
        'renders/galaxy-maps', 'renders/galaxy-curves']),
    'lenses': (
        dict(name='near', redshift=0.5, source_redshift=2,
             pieces=[dict(type='sie')]),
        ['descriptions/lens', 'renders/lens']),
    'observations': (
        dict(type='region_spectra', size=[5, 3], step=[1, 1], instrument=None,
             spectral=dict(size=8, step=10, convention='radio'), regions=dict(
                 type='apertures', apertures=[
                     dict(type='circle', x=0, y=0, radius=1)])),
        ['descriptions/observation', 'renders/regions']),
    'psfs': (
        dict(type='gauss', sigma=1.0),
        ['descriptions/psf', 'renders/psf']),
    'lsfs': (
        dict(type='gauss', sigma='10 km/s'),
        ['descriptions/lsf', 'renders/lsf']),
    'noise': (dict(type='gauss', rms=0.1), ['descriptions/noise']),
    'fitters': (
        dict(type='scipy.least_squares'), ['descriptions/fitter']),
    'datasets': (
        dict(type='pixel_brightness', data='data/map.fits'),
        ['descriptions/dataset', 'descriptions/dataset-values'])}

# What a route needs besides the piece
MORE = {'renders/lens': dict(values=dict(
    sie_theta_e=1, sie_q=1, sie_posa=0, sie_xpos=0, sie_ypos=0))}


@pytest.mark.parametrize('folder, route', [
    (folder, route) for folder, (_, routes) in PIECES.items()
    for route in routes])
def test_a_piece_is_asked_for_by_its_name_or_its_options(
        client, root, folder, route):
    def answer(content):
        return client.post(f'/api/v1/{route}', json=dict(
            project='study', content=content) | MORE.get(route, {}))
    write_data(root)
    options, _ = PIECES[folder]
    created = pieces.create(client, folder, 'mine', options, values={}
                            if folder in ('galaxies', 'lenses') else None)
    assert created.status_code == 201, created.text
    by_name = answer('mine')
    assert by_name.status_code == 200, by_name.text
    assert by_name.content == answer(options).content
    missing = answer('none')
    assert (missing.status_code, missing.json()['type']) == (
        404, 'not-found')
    assert missing.json()['detail'] == f"no piece 'none' of {folder}"
