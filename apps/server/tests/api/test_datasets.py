"""The routes of the datasets of projects: checked and drawn."""

import pathlib

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits

from gbkfit.dataset import (
    Data,
    DatasetPixelBrightness,
    DatasetPixelMoments,
    DatasetPixelSpectra,
    DatasetProfile,
    DatasetRegionMoments,
    DatasetRegionSpectra,
    DatasetSlitlessSpectra,
    DatasetSlitSpectra,
    DatasetVisibilities,
    RegionsBins,
    UVCoverage,
)
from gbkfit.grid import SpectralAxis
from gbkfit.tasks.prep import Preparation, write_preparation
from gbkfit_server.files.states import NO_FILES
from gbkfit_server.workspace.named_pieces import ReadDataset, read_dataset

import pieces
from answers import described, read_arrays
from builders import write_data


def test_a_dataset_is_drawn_small(client, root):
    # An image of 6 x 5 pixels of ones: drawn whole within 8 pixels,
    # and in 3 x 3 within 4, each pixel the mean of those it covers
    def thumbnail(dataset, **size):
        header, arrays = read_arrays(client.post(
            '/api/v1/renders/dataset-thumbnail', json=dict(
                project='study', dataset=dataset) | size))
        return header, arrays['values']
    write_data(root)
    header, values = thumbnail('map', size=8)
    assert (header['item'], header['quantity']) == ('brightness', 'light')
    assert values.shape == (5, 6) and np.all(values == 1)
    header, values = thumbnail('map', size=4)
    assert values.shape == (3, 3)
    assert header['pixel_ratio'] == pytest.approx(1)
    # Of pixels of 2 x 1 arcsec, which it says to keep their shape
    header, _ = thumbnail(dict(
        type='pixel_brightness', data='data/map.fits', step=[2, 1]))
    assert header['pixel_ratio'] == pytest.approx(0.5)
    assert client.post('/api/v1/renders/dataset-thumbnail', json=dict(
        project='study', dataset='nothing')).status_code == 404


def one_of_each_type():
    """A small dataset of each type of the library."""
    def data(*shape):
        return Data(np.ones(shape), error=np.ones(shape))
    axis = SpectralAxis(step=10)
    bins = RegionsBins([[0, 1, 2]], step=1)
    return [
        DatasetPixelBrightness(data(4, 4), step=1),
        DatasetPixelMoments({0: data(4, 4)}, step=1),
        DatasetPixelSpectra(data(5, 4, 4), step=1, spectral=axis),
        DatasetProfile(dict(speed=data(3)), [1, 2, 3] * u.arcsec),
        DatasetRegionMoments({0: data(3)}, bins),
        DatasetRegionSpectra(data(5, 3), bins, axis),
        DatasetSlitSpectra(data(5, 4), step=1, spectral=axis),
        DatasetSlitlessSpectra(data(4, 4), step=1),
        DatasetVisibilities(data(2, 3), data(2, 3), UVCoverage(
            np.ones((3, 3)), [1.4e9, 1.5e9], (0, 0), 'lsrk', '1.42 GHz'))]


def test_the_datasets_on_a_grid_have_a_picture(client, monkeypatch):
    types = client.get('/api/v1/library').json()['dataset_types']
    datasets = {each.type(): each for each in one_of_each_type()}
    assert datasets.keys() == types.keys()
    monkeypatch.setattr(
        'gbkfit_server.views.thumbnails.read_dataset',
        lambda project, options: ReadDataset(
            datasets[options['type']], NO_FILES))
    drawn = set()
    for type_, facts in types.items():
        response = client.post('/api/v1/renders/dataset-thumbnail', json=dict(
            project='study', dataset=dict(type=type_)))
        if facts['has_picture']:
            _, arrays = read_arrays(response)
            assert arrays['values'].ndim == 2
            drawn.add(type_)
        else:
            assert response.status_code == 422
            assert response.json()['type'] == 'invalid'
    assert drawn == {
        'pixel_brightness', 'pixel_moments', 'pixel_spectra',
        'slit_spectra', 'slitless_spectra'}


def test_a_dataset_is_drawn_again_only_once_its_file_changes(
        client, root, monkeypatch):
    read = []
    monkeypatch.setattr(
        'gbkfit_server.views.thumbnails.read_dataset', lambda *args: (
            read.append(args), read_dataset(*args))[1])

    def thumbnail(size):
        _, arrays = read_arrays(client.post(
            '/api/v1/renders/dataset-thumbnail', json=dict(
                project='study', dataset='map', size=size)))
        return arrays['values']
    write_data(root)
    assert np.all(thumbnail(8) == thumbnail(8))
    assert len(read) == 1
    thumbnail(4)
    assert len(read) == 2
    path = pathlib.Path(root, 'study/data/map.fits')
    fits.writeto(path, fits.getdata(path) * 2, fits.getheader(path),
                 overwrite=True)
    assert np.all(thumbnail(8) == 2)


def test_the_datasets_of_a_project_are_checked(client, root):
    # The array that each option names, as its dataset reads it, and
    # what is wrong with it; again once a file has changed
    def checks():
        while True:
            answer = client.get(
                '/api/v1/dataset-checks', params=dict(project='study')
            ).json()
            if answer['nleft'] == 0:
                return {check['dataset']: check for check in answer['checks']}
    write_data(root)
    data = pathlib.Path(root, 'study/data')
    fits.HDUList([
        fits.PrimaryHDU(), fits.ImageHDU(np.ones((5, 6)), name='FLUX'),
        fits.ImageHDU(np.ones((4, 4)), name='IVAR')
    ]).writeto(data / 'two.fits')
    write_preparation(Preparation(
        'prep_pixel_moments', {}, dict(file_d=[str(data / 'two.fits')]),
        '2026-01-02T03:04:05+00:00', '1.0'))
    pieces.create(client, 'datasets', 'maps', dict(
        type='pixel_moments',
        moment0=dict(
            data=dict(file='data/two.fits', hdu='flux'), unit='Jy',
            error=dict(file='data/two.fits', hdu='IVAR')),
        moment1=dict(
            data=dict(file='data/two.fits', hdu=5), mask='data/no.fits')))
    pathlib.Path(root, 'study/datasets/odd.yaml').write_text(
        '- 1', encoding='utf-8')
    found = checks()
    assert list(found) == ['map', 'maps', 'odd']
    assert found['odd']['problems'] and not found['odd']['files']
    (file,) = found['map']['files']
    assert file['option'] == ['data'] and not file['is_prepared']
    (array,) = client.post('/api/v1/descriptions/data-file', json=dict(
        file='study/data/map.fits', reading=dict(plane=0))
    ).json()['arrays']
    assert file['array'] == array
    dataset = pieces.read(client, 'datasets', 'maps').json()['content']
    # As it is described, also while it is edited
    assert found['maps'] == dict(dataset='maps') | described(
        client, 'dataset', dataset)
    files = {tuple(file['option']): file for file in found['maps']['files']}
    flux = files['moment0', 'data']
    assert (flux['array']['name'], flux['array']['unit']) == ('FLUX', 'Jy')
    assert flux['is_prepared']
    assert files['moment0', 'error']['array']['shape'] == [4, 4]
    assert files['moment1', 'data']['problem'] == 'no array 5 in it'
    assert 'no.fits' in files['moment1', 'mask']['problem']
    # The file that was missing comes
    fits.writeto(data / 'no.fits', np.ones((5, 6)))
    files = checks()['maps']['files']
    assert files[-1]['array']['shape'] == [5, 6]


def test_the_grid_that_a_dataset_states_is_not_missing_in_its_files(
        client, root):
    # A header of the types of its axes alone
    header = fits.Header(dict(CTYPE1='RA---TAN', CTYPE2='DEC--TAN'))
    fits.writeto(
        pathlib.Path(root, 'study/data/map.fits'), np.ones((5, 6)), header)

    def problems(name, **grid):
        pieces.create(client, 'datasets', name, dict(
            type='pixel_brightness', data='data/map.fits', **grid))
        checks = client.get('/api/v1/dataset-checks', params=dict(
            project='study', first=[name])).json()['checks']
        (check,) = (check for check in checks if check['dataset'] == name)
        return check['files'][0]['array']['problems']
    assert problems('bare')
    assert not problems('stated', step=[1, 1], rpix=[0, 0], rval=[0, 0])


def test_the_files_of_a_dataset_are_checked_together(client, root):
    # From their headers: errors of another shape than their data, at
    # the option of their file; files relative to the project
    for name, shape in dict(data=(4, 5), error=(5, 6)).items():
        fits.writeto(
            pathlib.Path(root, f'study/data/{name}.fits'),
            np.ones(shape, np.float32))
    dataset = dict(
        type='pixel_brightness', data='data/data.fits',
        error='data/error.fits', error_kind='sigma')
    problems = described(client, 'dataset', dataset)['problems']
    assert [p for p in problems if p['severity'] == 'error'] == [dict(
        severity='error', path=['error'],
        message='errors 6×5 · must match the data, 5×4')]


def test_the_files_of_a_dataset_can_be_anywhere(
        client, root, tmp_path_factory, monkeypatch):
    # As on the command line: on another disk, or in the home folder
    disk = tmp_path_factory.mktemp('disk')
    monkeypatch.setenv('HOME', str(disk))
    write_data(root)
    pathlib.Path(root, 'study/data/map.fits').rename(disk / 'map.fits')
    outside = str(disk / 'map.fits')
    for name, file in dict(far=outside, home='~/map.fits').items():
        pieces.create(client, 'datasets', name, dict(
            type='pixel_brightness', data=file, error=0.1))
        assert [problem['message'] for problem in described(
            client, 'dataset', pieces.read(
                client, 'datasets', name).json()['content'])['problems']
        ] == ['BUNIT missing']

    def checked():
        checks = client.get('/api/v1/dataset-checks', params=dict(
            project='study')).json()['checks']
        return {check['dataset']: check['files'][0] for check in checks}
    files = checked()
    assert files['far']['array'] == files['home']['array']
    assert files['far']['array']['shape'] == [5, 6]

    def light():
        _, arrays = read_arrays(client.post(
            '/api/v1/renders/dataset-thumbnail', json=dict(
                project='study', dataset='far')))
        return arrays['values'].mean()
    assert light() == 1
    # What reads the file by its path does too
    assert client.post('/api/v1/descriptions/data-file', json=dict(
        file=outside)).json()['file'] == outside
    header = client.get(f'/api/v1/data-headers/{outside}').json()['cards']
    assert any('RA---TAN' in card for card in header)
    source = dict(kind='data-file', file=outside, array=0)
    assert client.post('/api/v1/views', json=dict(
        of=source, views=[dict(view='planes', kinds=['data'])])
    ).status_code == 200
    # A change of it is seen
    fits.writeto(outside, np.full((4, 4), 2.0), overwrite=True)
    assert light() == 2
    assert checked()['far']['array']['shape'] == [4, 4]
    # It is not of the workspace: only a copy of it is
    assert client.delete(
        f'/api/v1/data-files/{outside}').status_code == 422
    assert client.post('/api/v1/data-files', json=dict(
        project='study', file=outside)).json()['file'] \
        == 'study/data/map.fits'


@pytest.mark.parametrize('name', ['notes.fits', 'notes.fits.gz', 'notes.txt'])
def test_what_is_no_file_of_data_says_nothing_of_its_content(
        client, tmp_path_factory, name):
    file = tmp_path_factory.mktemp('home') / name
    file.write_text('SECRET = 1234\n' * 400, encoding='utf-8')
    dataset = dict(type='pixel_brightness', data=str(file))
    for path, body in {
            'descriptions/data-file': dict(file=str(file)),
            'views': dict(
                of=dict(kind='data-file', file=str(file), array=0),
                views=[dict(view='planes', kinds=['data'])]),
            'descriptions/dataset': dict(project='study', content=dataset),
            'descriptions/dataset-values': dict(
                project='study', content=dataset),
            'renders/dataset-thumbnail': dict(
                project='study', dataset=dataset),
            f'data-headers/{file}': None}.items():
        method = 'GET' if body is None else 'POST'
        answer = client.request(method, f'/api/v1/{path}', json=body)
        assert answer.status_code in (200, 422), path
        assert '1234' not in answer.text and 'SECRET' not in answer.text
        assert client.request(
            method, f'/api/v1/{path}', json=body,
            headers=dict(authorization='')).status_code == 401
    (read,) = described(client, 'dataset', dataset)['files']
    assert read['array'] is None and name in read['problem']


def test_a_dataset_is_described_as_it_reads_its_files(client, root):
    # Its channels by the rest and the convention that it gives, which
    # the header lacks
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CTYPE3='FREQ', CUNIT3='GHz',
        CRPIX1=1, CRPIX2=1, CRPIX3=1, CRVAL1=0, CRVAL2=0, CRVAL3=1.4,
        CDELT1=-1 / 3600, CDELT2=1 / 3600, CDELT3=-0.01))
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'), np.ones((3, 5, 6)), header)

    def array(**spectral):
        (file,) = described(client, 'dataset', dict(
            type='pixel_spectra', data='data/cube.fits', **spectral))['files']
        return file['array']
    assert array()['velocities'] is None
    read = array(spectral=dict(rest='1.42 GHz', convention='radio'))
    assert read['pixel_scale'] == pytest.approx([1, 1])
    assert read['velocities']['width'] == pytest.approx(2111.2, rel=1e-3)
    assert read['spectral']['rest'] == dict(
        value=pytest.approx(1.42), unit='GHz')


def test_the_values_of_a_dataset_are_checked(client, root):
    # A continuum, the same in every channel, on a part of the field
    cube = np.random.default_rng(1).normal(0, 0.1, (40, 20, 20))
    cube[:, 5:15, 5:15] += 1
    fits.writeto(
        pathlib.Path(root, 'study/data/cube.fits'), cube.astype(np.float32))
    dataset = dict(type='pixel_spectra', data='data/cube.fits')
    assert described(client, 'dataset-values', dataset)['problems'] == [dict(
        severity='warning', path=['data'],
        message='light at both ends of the spectra · subtract their '
        'continuum')]


def test_a_project_gives_the_datasets_of_its_observations(client, root):
    write_data(root)
    setup = pathlib.Path(root, 'study/setups/pair.yaml')
    setup.write_text(
        'galaxies: disk\n'
        'observations: [image, {name: b, use: image}, image]\n'
        'datasets: [null, map, {type: pixel_brightness}]\n',
        encoding='utf-8')
    assert client.get('/api/v1/projects/study').json()['pairs'] == [
        dict(setup='pair', observation='image', dataset='map')]


def test_a_dataset_gives_an_observation_its_sampling_and_beam(client, root):
    def sampling(dataset='map', **type_):
        return client.post('/api/v1/descriptions/dataset-sampling', json=dict(
            project='study', dataset=dataset) | type_)
    write_data(root)
    given = sampling(type='pixel_brightness').json()
    assert given['sampling']['size'] == [6, 5]
    assert given['sampling']['step'] == pytest.approx([1, 1])
    assert given['psf'] is None and 'no beam' in given['psf_problem']
    # The kind of observations of such data, by default
    assert given == sampling().json()
    assert given['type'] == 'pixel_brightness'
    # A beam in the header: the Gaussian of it
    with fits.open(pathlib.Path(root, 'study/data/map.fits'), 'update') \
            as hdus:
        hdus[0].header.update(BMAJ=3 / 3600, BMIN=2 / 3600, BPA=20)
    given = sampling(type='pixel_brightness').json()
    assert given['psf'] == dict(
        type='gauss', bmaj=pytest.approx(3), bmin=pytest.approx(2),
        bpa=pytest.approx(20))
    # Data of another kind, or none, are refused
    assert sampling('map', type='pixel_spectra').status_code == 422
    assert sampling('none', type='pixel_brightness').status_code == 404
