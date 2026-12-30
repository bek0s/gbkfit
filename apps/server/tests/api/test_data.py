"""
The routes of the data files of projects: folders, descriptions,
headers, imports, uploads, and deletion.
"""

import pathlib

import numpy as np
import pytest
from astropy.io import fits

import pieces
from answers import described, viewed
from builders import SKY_REFERENCES


def description(client, file, **request):
    """Return the response to a description of a file of the project."""
    return client.post('/api/v1/descriptions/data-file', json=dict(
        file=f'study/data/{file}', **request))


def arrays_of(client, file, spectral=None, **reading):
    """
    Return the arrays of a file of the project, read with these options.
    """
    return description(client, file, reading=reading | dict(
        spectral=spectral or {})).json()['arrays']


def test_folders_are_listed_and_files_of_data_described(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
        CTYPE3='VRAD', CRVAL3=0, CDELT3=10000, CUNIT3='m/s',
        CRPIX1=1, CRPIX2=1, CRPIX3=1,
        BUNIT='Jy/beam', BMAJ=3 / 3600, BMIN=2 / 3600, BPA=30, RMS=0.002))
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    pathlib.Path(root, 'study/data/notes.txt').write_text(
        'a cube', encoding='utf-8')
    folder = client.get('/api/v1/folders/study/data').json()
    assert (folder['path'], folder['parent'], folder['folders']) == (
        'study/data', 'study', [])
    assert [(f['file'], f['is_data']) for f in folder['files']] == [
        ('study/data/cube.fits', True), ('study/data/notes.txt', False)]
    assert client.get('/api/v1/folders/study/none').status_code == 404
    workspace = client.get('/api/v1/folders/.').json()
    assert workspace['parent'] is None
    assert workspace['folders'] == [dict(name='study', path='study')]
    (array,) = arrays_of(client, 'cube.fits')
    assert array['shape'] == [4, 3, 2]
    assert [axis['ctype'] for axis in array['axes']] == [
        'VRAD', 'DEC--TAN', 'RA---TAN']
    assert array['pixel_scale'] == pytest.approx([1, 1])
    # Units have one form, e.g. 'm s-1' for m/s
    assert array['spectral']['unit'] == 'm s-1'
    assert array['velocities']['width'] == pytest.approx(10)
    assert array['beam'] == pytest.approx(dict(bmaj=3, bmin=2, bpa=30))
    assert array['rms'] == 0.002
    assert array['problems'] == []
    assert description(client, '../setups/disk.yaml').status_code == 422
    assert description(client, 'none.fits').status_code == 404
    # The cards of an HDU are given as they are in the file
    cards = client.get('/api/v1/data-headers/study/data/cube.fits').json()['cards']
    assert any(card.startswith("BUNIT   = 'Jy/beam") for card in cards)
    assert client.get(
        '/api/v1/data-headers/study/data/cube.fits?array=3').status_code == 404
    # The axis has velocities without a convention. Until a convention
    # is given, only the size of the pixels on the sky is known.
    header['CTYPE3'] = 'VELO-HEL'
    fits.writeto(
        pathlib.Path(root, 'study/data/velo.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    (array,) = arrays_of(client, 'velo.fits')
    assert array['is_velocity_ambiguous']
    assert array['pixel_scale'] == pytest.approx([1, 1])
    assert array['sky'] is None and array['velocities'] is None
    (array,) = arrays_of(client, 'velo.fits', dict(convention='radio'))
    assert array['sky']['pixel_scale'] == array['pixel_scale']
    assert array['velocities']['width'] == pytest.approx(10)
    # A convention that the library does not accept is a problem of the
    # option
    (array,) = arrays_of(client, 'velo.fits', dict(convention='relativistic'))
    assert [problem['path'] for problem in array['problems']] == [
        ['spectral', 'convention']]
    # The given medium contradicts the header, which is a problem of the
    # option
    header['CTYPE3'] = 'VOPT'
    header['AIRORVAC'] = 'vac'
    fits.writeto(
        pathlib.Path(root, 'study/data/vopt.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    (array,) = arrays_of(client, 'vopt.fits', dict(medium='air'))
    assert [problem['path'] for problem in array['problems']] == [
        ['spectral', 'medium']]


def test_a_cube_without_a_spectral_type_needs_one_given(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CRVAL3=0, CRPIX3=1, CDELT3=10))
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'),
        np.zeros((5, 3, 4), np.float32), header)
    [array] = arrays_of(client, 'cube.fits')
    assert array['problems'][0] == dict(
        severity='error', path=['spectral', 'kind'], message='CTYPE3 missing')


def test_a_file_of_tables_alone_is_not_one_of_data(client, root):
    table = fits.BinTableHDU.from_columns([
        fits.Column(name='v', format='E', array=np.ones(3))])
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(
        pathlib.Path(root, 'study/data/table.fits'))
    response = description(client, 'table.fits')
    assert response.status_code == 422
    assert response.json()['detail'] == 'no image or cube in it'


def test_a_cube_of_wavelengths_is_described_in_velocities_of_a_rest(
        client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-0.2 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CDELT2=0.2 / 3600, CUNIT2='deg',
        CTYPE3='AWAV', CRVAL3=6600, CDELT3=1.25, CUNIT3='Angstrom',
        CRPIX3=1) | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/ifu.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    # Without a rest wavelength the axis has a problem, and only the
    # size of the pixels on the sky is known
    (array,) = arrays_of(client, 'ifu.fits')
    assert array['pixel_scale'] == pytest.approx([0.2, 0.2])
    assert array['problems'] == [dict(
        severity='error', path=['spectral', 'rest'],
        message='AWAV axis: rest missing')]
    assert array['velocities'] is None
    (array,) = arrays_of(client, 'ifu.fits', dict(rest='6562.8 Angstrom'))
    assert array['problems'] == []
    assert array['velocities']['rest'] == dict(
        value=pytest.approx(6562.8), unit='Angstrom')
    assert array['velocities']['width'] == pytest.approx(
        299792.458 * 1.25 / 6562.8, rel=1e-3)
    # CALIFA writes a type of axis that FITS does not define. The type
    # must then be given. It is never guessed from the name.
    header['CTYPE3'] = 'WAVELENGTH'
    fits.writeto(
        pathlib.Path(root, 'study/data/califa.fits'),
        np.zeros((4, 3, 2), np.float32), header)
    rest = dict(rest='6562.8 Angstrom')
    (array,) = arrays_of(client, 'califa.fits', rest)
    assert array['problems'] == [dict(
        severity='error', path=['spectral', 'kind'],
        message="CTYPE3 'WAVELENGTH' not FITS")]
    (array,) = arrays_of(
        client, 'califa.fits', rest | dict(kind='air_wavelength'))
    assert array['problems'] == []
    assert array['velocities']['width'] == pytest.approx(
        299792.458 * 1.25 / 6562.8, rel=1e-3)
    assert description(client, 'califa.fits', reading=dict(
        spectral=dict(kind='WAVELENGTH'))).status_code == 422
    # The header can give the rest frequency, e.g. of a radio cube
    radio = fits.Header(dict(
        CTYPE1='RA---SIN', CDELT1=-2 / 3600, CUNIT1='deg',
        CTYPE2='DEC--SIN', CDELT2=2 / 3600, CUNIT2='deg',
        CTYPE3='VRAD', CRVAL3=1000, CDELT3=4000, CUNIT3='m/s', CRPIX3=1,
        RESTFRQ=1.420405752e9, SPECSYS='BARYCENT') | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/radio.fits'),
        np.zeros((4, 3, 2), np.float32), radio)
    (array,) = arrays_of(client, 'radio.fits')
    assert array['spectral']['rest'] == dict(
        value=pytest.approx(1.420405752), unit='GHz')


def test_the_header_of_an_hdu_by_its_index_or_name(client, root):
    # Without an HDU the first one with data is used, here the extension
    # after an empty primary HDU
    fits.HDUList([
        fits.PrimaryHDU(), fits.ImageHDU(
            np.zeros((2, 2), np.float32), fits.Header(dict(BUNIT='K')),
            name='SCI')]).writeto(pathlib.Path(root, 'study/data/ext.fits'))

    def cards(**params):
        return client.get(
            '/api/v1/data-headers/study/data/ext.fits', params=params)
    assert "EXTNAME = 'SCI     '" in ' '.join(cards().json()['cards'])
    assert cards(array='SCI').json() == cards().json() \
        == cards(array=1).json()
    assert cards(array=0).json()['cards'][0].startswith('SIMPLE')
    assert cards(array='ERR').status_code == 404
    assert client.get('/api/v1/data-headers/../outside.fits').status_code in (
        400, 404)
    # A header can be read from a file outside the workspace, so the
    # missing file is not found. Only files of the workspace can be
    # deleted, so the path is refused.
    out = '/api/v1/data-{}/study/data/%2E%2E/%2E%2E/%2E%2E/x.fits'
    assert client.get(out.format('headers')).status_code == 404
    assert client.delete(out.format('files')).status_code == 422


def test_a_stated_unit_replaces_bunit_and_the_grid_its_references(
        client, root):
    # The BUNIT of LVHIS is not a valid unit, and CRPIXn is missing
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CRVAL1=10, CDELT1=-1 / 3600, CUNIT1='deg',
        CTYPE2='DEC--TAN', CRVAL2=-30, CDELT2=1 / 3600, CUNIT2='deg',
        BUNIT='JY/BEAM', BMAJ=3 / 3600, BMIN=2 / 3600, BPA=30))
    fits.writeto(
        pathlib.Path(root, 'study/data/map.fits'),
        np.zeros((3, 2), np.float32), header)

    def problems(unit=None, stated=()):
        (array,) = description(
            client, 'map.fits', reading=dict(unit=unit), stated=stated
        ).json()['arrays']
        return [(p['path'], p['message']) for p in array['problems']]
    assert problems() == [
        (['rpix'], 'CRPIX1 missing'), (['rpix'], 'CRPIX2 missing'),
        (['unit'], "BUNIT 'JY/BEAM' invalid")]
    assert problems(unit='Jy/beam', stated=['rpix', 'rval']) == []
    assert problems(unit='Jy/bm', stated=['rpix', 'rval']) == [
        (['unit'], "unit 'Jy/bm' invalid")]


def test_files_of_data_are_deleted_unless_the_project_names_them(
        client, root):
    folder = pathlib.Path(root, 'study/data')
    for name in ('used.fits', 'free.fits', 'prep_free.fits'):
        fits.writeto(folder / name, np.ones((3, 4), np.float32))
    # The second dataset uses the prepared copy of free.fits, not
    # free.fits itself
    for name, file in (('image', 'used.fits'), ('copy', 'prep_free.fits')):
        pieces.create(
            client, 'datasets', name,
            dict(type='pixel_brightness', data=f'data/{file}'))
    response = client.delete('/api/v1/data-files/study/data/used.fits')
    assert response.status_code == 409
    assert 'datasets/image.yaml' in response.json()['detail']
    assert client.delete(
        '/api/v1/data-files/study/data/free.fits').status_code == 204
    assert not (folder / 'free.fits').exists()
    assert client.delete(
        '/api/v1/data-files/study/data/free.fits').status_code == 404
    # Only data files in the folder data/ of a project can be deleted
    assert client.delete(
        '/api/v1/data-files/study/datasets/image.yaml').status_code == 422


def test_files_of_data_are_imported_and_uploaded_into_a_project(client, root):
    survey = pathlib.Path(root, 'survey')
    for name, value in (('cube.fits', 0), ('other/cube.fits', 1)):
        (survey / name).parent.mkdir(parents=True, exist_ok=True)
        fits.writeto(survey / name, np.full((2, 2, 2), value, np.float32))

    def imported(path):
        return client.post('/api/v1/data-files', json=dict(
            project='study', file=path)).json()['file']

    assert imported('survey/cube.fits') == 'study/data/cube.fits'
    assert pathlib.Path(root, 'study/data/cube.fits').read_bytes() \
        == (survey / 'cube.fits').read_bytes()
    # A file that was imported before is not copied again. Another file
    # with the same name gets a number. A file of the project stays
    # where it is.
    assert imported('survey/cube.fits') == 'study/data/cube.fits'
    assert imported('survey/other/cube.fits') == 'study/data/cube-2.fits'
    assert imported('study/data/cube-2.fits') == 'study/data/cube-2.fits'

    def uploaded(name, content):
        return client.post(
            f'/api/v1/uploads/{name}', params=dict(project='study'),
            content=content)

    for content, file in (
            (b'SIMPLE', 'sent.fits'), (b'SIMPLE', 'sent.fits'),
            (b'OTHER', 'sent-2.fits')):
        assert uploaded('sent.fits', content).json() == dict(
            file=f'study/data/{file}')
    assert uploaded('sent.txt', b'').status_code == 422


def test_one_map_of_an_array_of_several_is_described_and_viewed(
        client, root):
    # One array with the maps of three lines, which the header names, as
    # in files of MaNGA
    values = np.arange(36, dtype=np.float32).reshape(3, 3, 4)
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, C1='OII-3727', C2='Ha-6564', BUNIT='km/s'
    ) | SKY_REFERENCES)
    fits.writeto(pathlib.Path(root, 'study/data/lines.fits'), values, header)
    path = 'study/data/lines.fits'
    [array] = arrays_of(client, 'lines.fits')
    assert array['planes'] == ['OII-3727', 'Ha-6564', '']
    assert array['shape'] == [3, 3, 4] and array['problems']
    # With `plane` one of the maps is read
    [array] = arrays_of(client, 'lines.fits', plane=1)
    assert array['shape'] == [3, 4] and array['problems'] == []
    assert array['planes'] == ['OII-3727', 'Ha-6564', '']
    for plane in (1, 2):
        _, arrays = viewed(
            client, dict(kind='data-file', file=path, reading=dict(
                plane=plane)), dict(view='planes'))
        np.testing.assert_array_equal(arrays['0/data'], values[plane])
    # A dataset can use one of the maps
    def in_dataset(plane):
        said = described(client, 'dataset', dict(
            type='pixel_moments', moment1=dict(
                data=dict(file='data/lines.fits', plane=plane), error=1)))
        [file] = said['files']
        return said['problems'], file['array']
    assert in_dataset(1) == ([], array)
    # If the plane does not exist, the whole array is described, with a
    # problem
    _, whole = in_dataset(7)
    assert whole['shape'] == [3, 3, 4] and whole['problems']
