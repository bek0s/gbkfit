"""The routes that prepare data files for a project."""

import errno
import os
import pathlib
import time

import numpy as np
import pytest
from astropy.io import fits

from gbkfit_server.describe.data_files import PreparedFiles

from builders import SKY_REFERENCES


IMAGE = fits.Header(dict(
    CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
    CDELT2=1 / 3600) | SKY_REFERENCES)
CUBE = fits.Header(dict(IMAGE) | dict(
    CTYPE3='VRAD', CDELT3=10000, CUNIT3='m/s', CRVAL3=0, CRPIX3=1))


def options_of(**given):
    """Return all options of a preparation that a client gives."""
    return dict(
        file_e=None, file_m=None, roi_spat=None, clip_min=None,
        clip_max=None, ccl_lcount=None, ccl_pcount=None, ccl_lratio=None,
        sclip_sigma=None, sclip_iters=5, minify=False, nanpad=None,
        dtype='float32') | given


@pytest.fixture
def folder(root):
    """Return the data folder of the project."""
    return pathlib.Path(root, 'study/data')


def record_of(client, file):
    """Return the record of the preparation of a file."""
    return client.post('/api/v1/descriptions/data-file', json=dict(
        file=file)).json()['preparation']


@pytest.fixture
def prepare(client, server):
    """
    A function that prepares files and returns the ended preparation.
    """
    def prepare(task, options, **more):
        response = client.post('/api/v1/preparations', json=dict(
            request_id=str(len(server.preparations.all())), project='study',
            task=task, options=options, **more))
        assert response.status_code == 201, response.json()
        id_ = response.json()['id']
        for _ in range(600):
            [found] = [
                one for one in server.preparations.all() if one.id == id_]
            if found.ended is not None:
                return found
            time.sleep(0.1)
        raise AssertionError(f"{task} does not end")
    return prepare


def test_a_preview_is_kept_and_its_preparation_recorded(
        client, root, folder, prepare):
    fits.writeto(
        folder / 'image.fits',
        np.arange(12, dtype=np.float32).reshape(3, 4), IMAGE)
    done = prepare('prep_pixel_brightness', options_of(
        file_d='study/data/image.fits', roi_spat=[1, 3, 0, 3]),
        is_preview=True)
    assert done.state == 'complete' and done.is_preview
    # The files of a preview are in a hidden folder, which is not listed
    [files] = done.files
    assert files.data.startswith('study/data/.prep-')
    assert fits.getdata(pathlib.Path(root, files.data)).shape == (3, 2)
    assert [f['name'] for f in client.get(
        '/api/v1/folders/study/data').json()['files']] == ['image.fits']
    kept = client.post(f'/api/v1/preparations/{done.id}/keep').json()
    assert not kept['is_preview']
    assert kept['order'] > done.order
    assert kept['files'] == [dict(
        data='study/data/prep_image.fits', error=None, mask=None,
        footprint=None)]
    assert not pathlib.Path(root, files.data).exists()
    # A preview can be kept only once
    refused = client.post(f'/api/v1/preparations/{done.id}/keep')
    assert refused.json()['type'] == 'wrong-state'
    assert client.get(f'/api/v1/preparations/{done.id}').json() == kept
    assert client.get('/api/v1/preparations/none').status_code == 404
    record = record_of(client, 'study/data/prep_image.fits')
    assert record['task'] == 'prep_pixel_brightness'
    assert record['options']['file_d'] == 'study/data/image.fits'
    assert record['options']['roi_spat'] == [1, 3, 0, 3]
    assert 'output_dir' not in record['options']
    assert record['files'] == kept['files']
    assert record_of(client, 'study/data/image.fits') is None
    # The paths in the record follow the project when it is renamed
    client.patch('/api/v1/projects/study', json=dict(path='moved'))
    record = record_of(client, 'moved/data/prep_image.fits')
    assert record['options']['file_d'] == 'moved/data/image.fits'


@pytest.fixture
def preview(folder, prepare):
    """A preview with two files that is not kept yet."""
    fits.HDUList([fits.PrimaryHDU(np.ones((3, 4), np.float32), IMAGE),
                  fits.ImageHDU(np.ones((3, 4), np.float32), name='ERR')
                  ]).writeto(folder / 'image.fits')
    return prepare('prep_pixel_brightness', options_of(
        file_d='study/data/image.fits',
        file_e=dict(file='study/data/image.fits', hdu='ERR')),
        is_preview=True)


def test_a_preview_that_could_not_be_kept_can_be_kept_again(
        client, root, folder, preview, monkeypatch):
    keep = f'/api/v1/preparations/{preview.id}/keep'
    replace, kept = os.replace, []

    def full(source, target):
        # The disk has space for the first file only
        if str(target).endswith('.fits'):
            kept.append(target)
            if len(kept) > 1:
                raise OSError(errno.ENOSPC, "no space left")
        replace(source, target)
    with monkeypatch.context() as patched:
        patched.setattr(os, 'replace', full)
        assert client.post(keep).json()['type'] == 'unavailable'
    [files] = client.get(f'/api/v1/preparations/{preview.id}').json()['files']
    assert files['data'] == preview.files[0].data
    assert pathlib.Path(root, files['data']).exists()
    [files] = client.post(keep).json()['files']
    assert (files['data'], files['error']) == (
        'study/data/prep_image.fits', 'study/data/prep_image_error.fits')
    assert sorted(os.listdir(folder)) == [
        'image.fits', 'prep_image.fits', 'prep_image.json',
        'prep_image_error.fits']
    # The kept file is not a hard link to the file of the preview
    assert os.stat(folder / 'prep_image.fits').st_nlink == 1


def test_a_preview_goes_with_its_project(client, root, preview):
    client.patch('/api/v1/projects/study', json=dict(path='moved'))
    path = f'/api/v1/preparations/{preview.id}'
    moved = client.get(path).json()
    assert moved['project'] == 'moved' and moved['order'] > preview.order
    [files] = moved['files']
    assert files['data'] == preview.files[0].data.replace('study', 'moved')
    assert pathlib.Path(root, files['data']).exists()
    [files] = client.post(f'{path}/keep').json()['files']
    assert files['data'] == 'moved/data/prep_image.fits'
    # The paths of a kept preview follow the project as well
    client.patch('/api/v1/projects/moved', json=dict(path='again'))
    assert client.get(path).json()['files'][0]['data'] \
        == 'again/data/prep_image.fits'


def test_a_preview_is_gone_with_its_project(client, preview):
    assert client.delete('/api/v1/projects/study').status_code == 204
    path = f'/api/v1/preparations/{preview.id}'
    assert client.get(path).json()['files'] == []
    assert client.post(f'{path}/keep').json()['type'] == 'wrong-state'


def test_previews_not_kept_are_removed_as_newer_ones_end(
        client, server, root, folder, prepare):
    fits.writeto(folder / 'image.fits', np.ones((3, 4), np.float32), IMAGE)
    done = [
        prepare('prep_pixel_brightness', options_of(
            file_d='study/data/image.fits', clip_min=clip), is_preview=True)
        for clip in range(4)]
    files = [pathlib.Path(root, one.files[0].data) for one in done]
    assert [file.exists() for file in files] == [False, True, True, True]
    assert server.preparations.all()[0].files == ()
    refused = client.post(f'/api/v1/preparations/{done[0].id}/keep')
    assert refused.json()['type'] == 'wrong-state'


def test_a_cube_is_prepared_into_the_project(client, folder, prepare):
    values = np.full((5, 3, 4), -1, np.float32)
    values[2] = 1
    fits.HDUList([fits.PrimaryHDU(values, CUBE), fits.ImageHDU(
        np.ones_like(values), name='STAT')]).writeto(folder / 'cube.fits')

    def files_of(clip_min):
        done = prepare('prep_pixel_spectra', options_of(
            file_d='study/data/cube.fits',
            file_e=dict(file='study/data/cube.fits', hdu='STAT'),
            error_kind='variance', roi_spec=None, clip_min=clip_min,
            sclip_iters=None))
        assert done.state == 'complete', done.log_end
        [files] = done.files
        return files
    assert files_of(0) == PreparedFiles(
        data='study/data/prep_cube.fits',
        error='study/data/prep_cube_error.fits', mask=None, footprint=None)
    prepared = fits.getdata(folder / 'prep_cube.fits')
    assert np.isnan(prepared[0]).all() and (prepared[2] == 1).all()
    # The same preparation gives the same files. Another preparation
    # gets a number.
    assert files_of(0).data == 'study/data/prep_cube.fits'
    assert files_of(None).data == 'study/data/prep_cube-2.fits'
    assert sorted(os.listdir(folder)) == [
        'cube.fits', 'prep_cube-2.fits', 'prep_cube-2.json',
        'prep_cube.fits', 'prep_cube.json', 'prep_cube_error-2.fits',
        'prep_cube_error.fits']
    # Each preparation has its own record
    record = record_of(client, 'study/data/prep_cube-2.fits')
    assert record['options']['clip_min'] is None
    assert record['options']['file_e'] == dict(
        file='study/data/cube.fits', hdu='STAT')
    assert record['files'] == [dict(
        data='study/data/prep_cube-2.fits',
        error='study/data/prep_cube_error-2.fits', mask=None,
        footprint=None)]
    # The record is deleted with the file, and does not count as a use
    # of the original file
    assert client.delete(
        '/api/v1/data-files/study/data/prep_cube-2.fits').status_code == 204
    assert not (folder / 'prep_cube-2.json').exists()
    assert client.delete(
        '/api/v1/data-files/study/data/cube.fits').status_code == 204


def test_a_flux_map_is_prepared_into_the_project(folder, prepare):
    fits.writeto(
        folder / 'image.fits',
        np.arange(12, dtype=np.float32).reshape(3, 4), IMAGE)
    done = prepare('prep_pixel_brightness', options_of(
        file_d='study/data/image.fits', roi_spat=[1, 3, 0, 3], clip_min=2))
    assert done.state == 'complete', done.log_end
    assert done.files[0].data == 'study/data/prep_image.fits'
    prepared = fits.getdata(folder / 'prep_image.fits')
    assert prepared.shape == (3, 2) and np.isnan(prepared[0, 0])
    assert prepared[2, 1] == 10


def test_moment_maps_are_prepared_with_one_mask(client, folder, prepare):
    velocity = np.full((4, 5), 100, np.float32)
    velocity[0, 0] = np.nan
    velocity[3, 4] = 900
    fits.writeto(folder / 'mom0.fits', np.ones((4, 5), np.float32), IMAGE)
    fits.HDUList([fits.PrimaryHDU(velocity, IMAGE), fits.ImageHDU(
        np.ones_like(velocity), name='ERR')]).writeto(folder / 'mom1.fits')
    done = prepare('prep_pixel_moments', options_of(
        file_d=['study/data/mom0.fits', 'study/data/mom1.fits'],
        file_e=[None, dict(file='study/data/mom1.fits', hdu='ERR')],
        clip_max=[None, 500], sclip_sigma=[None, None]))
    assert done.state == 'complete', done.log_end
    assert done.files == (
        PreparedFiles(
            data='study/data/prep_mom0.fits', error=None, mask=None,
            footprint=None),
        PreparedFiles(
            data='study/data/prep_mom1.fits',
            error='study/data/prep_mom1_error.fits', mask=None,
            footprint=None))
    for name in ['prep_mom0.fits', 'prep_mom1.fits']:
        record = record_of(client, f'study/data/{name}')
        assert record['files'] == [
            files.model_dump() for files in done.files]
    # A pixel that is missing or out of range in one map is removed from
    # all maps
    prepared = fits.getdata(folder / 'prep_mom0.fits')
    assert np.isnan(prepared[0, 0]) and np.isnan(prepared[3, 4])
    assert np.isfinite(prepared).sum() == 18


def test_what_is_wrong_with_a_preparation_is_said(client, folder, prepare):
    # An invalid option is refused before the preparation starts
    def refused(**given):
        response = client.post('/api/v1/preparations', json=dict(
            request_id='one', project='study', task='prep_pixel_brightness')
            | given)
        assert response.status_code == 422
        return response.json()['detail']
    assert "no file '../out.fits'" in refused(
        options=dict(file_d='../out.fits'))
    # The files of moment maps must be a list
    assert refused(
        task='prep_pixel_moments',
        options=dict(file_d='study/data/mom0.fits')).startswith(
            'file_d: must be of type Sequence')
    assert refused(options=dict(file_d='study/data/none.fits')) \
        == "file_d: no file 'study/data/none.fits'"
    # A problem that only the task finds is reported when the
    # preparation has failed
    (folder / 'text.fits').write_text('no image', encoding='utf-8')
    done = prepare('prep_pixel_brightness', options_of(
        file_d='study/data/text.fits'))
    assert done.state == 'failed'
    assert 'text.fits' in done.problem
    assert done.problem in done.log_end
    assert client.post('/api/v1/preparations/none/stop').status_code == 404
