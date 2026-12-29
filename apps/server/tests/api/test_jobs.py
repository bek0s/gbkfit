"""The routes of the jobs: fits, and the preparation of data."""

import os
import pathlib
import time

import numpy as np
from astropy.io import fits

from builders import SKY_REFERENCES
from waiting import job_ended


def test_a_job_writes_a_run(client, setup):
    response = client.post('/api/v1/jobs', json=dict(task='eval', options=dict(
        mode='model', config=setup, profile_iters=0)))
    assert response.status_code == 201
    job = response.json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    run = client.get(f"/api/v1/runs/{job['run']}").json()
    assert 'model' in {product['kind'] for product in run['products']}
    assert client.get('/api/v1/runs/study/nothing').status_code == 404


def test_a_preview_of_prep_is_kept_and_its_preparation_recorded(
        client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    folder = pathlib.Path(root, 'study/data')
    fits.writeto(
        folder / 'image.fits',
        np.arange(12, dtype=np.float32).reshape(3, 4), header)
    options = dict(
        file_d='study/data/image.fits', file_e=None, file_m=None,
        roi_spat=[1, 3, 0, 3], clip_min=None, clip_max=None,
        ccl_lcount=None, ccl_pcount=None, ccl_lratio=None,
        sclip_sigma=None, sclip_iters=5, minify=False, nanpad=None,
        dtype='float32', output_dir='study/data')
    job = job_ended(client, client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', options=options, preview=True)).json())
    assert job['state'] == 'complete' and job['preview']
    # Its files stay apart, out of the listing of the folder
    preview = job['files']['file_d']
    assert preview.startswith('study/data/.prep-')
    assert fits.getdata(pathlib.Path(root, preview)).shape == (3, 2)
    assert [f['name'] for f in client.get(
        '/api/v1/folders/study/data').json()['files']] == ['image.fits']
    kept = client.post(f"/api/v1/jobs/{job['id']}/keep").json()
    assert not kept['preview']
    assert kept['files'] == dict(file_d='study/data/prep_image.fits')
    assert not pathlib.Path(root, preview).exists()
    # Kept once
    assert client.post(
        f"/api/v1/jobs/{job['id']}/keep").status_code == 400
    record = client.get(
        '/api/v1/preparations/study/data/prep_image.fits').json()
    assert record['task'] == 'prep_pixel_brightness'
    assert record['options']['file_d'] == 'study/data/image.fits'
    assert record['options']['roi_spat'] == [1, 3, 0, 3]
    assert 'output_dir' not in record['options']
    assert record['files'] == kept['files']
    assert client.get(
        '/api/v1/preparations/study/data/image.fits').json() is None
    # The record follows the project as it moves
    client.patch('/api/v1/projects/study', json=dict(path='moved'))
    record = client.get(
        '/api/v1/preparations/moved/data/prep_image.fits').json()
    assert record['options']['file_d'] == 'moved/data/image.fits'


def test_previews_not_kept_are_removed_as_newer_ones_end(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    fits.writeto(
        pathlib.Path(root, 'study/data/image.fits'),
        np.ones((3, 4), np.float32), header)
    jobs = [job_ended(client, client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', preview=True, options=dict(
            file_d='study/data/image.fits', file_e=None, file_m=None,
            roi_spat=None, clip_min=clip, clip_max=None, ccl_lcount=None,
            ccl_pcount=None, ccl_lratio=None, sclip_sigma=None,
            sclip_iters=5, minify=False, nanpad=None, dtype='float32',
            output_dir='study/data'))).json())
        for clip in range(4)]
    first = client.get(f"/api/v1/jobs/{jobs[0]['id']}").json()
    assert first['files'] is None
    assert not pathlib.Path(root, jobs[0]['files']['file_d']).exists()
    assert all(pathlib.Path(root, job['files']['file_d']).exists()
               for job in jobs[1:])
    assert client.post(
        f"/api/v1/jobs/{jobs[0]['id']}/keep").status_code == 400
    assert client.post('/api/v1/jobs', json=dict(
        task='fit', preview=True,
        options=dict(config='study/setups/disk.yaml'))).status_code == 400


def test_a_job_prepares_a_cube_into_the_project(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600, CTYPE3='VRAD', CDELT3=10000, CUNIT3='m/s',
        CRVAL3=0, CRPIX3=1) | SKY_REFERENCES)
    values = np.full((5, 3, 4), -1, np.float32)
    values[2] = 1
    fits.HDUList([fits.PrimaryHDU(values, header), fits.ImageHDU(
        np.ones_like(values), name='STAT')]).writeto(
            pathlib.Path(root, 'study/data/cube.fits'))

    def prepare(clip_min):
        job = client.post('/api/v1/jobs', json=dict(
            task='prep_pixel_spectra', options=dict(
                file_d='study/data/cube.fits',
                file_e=dict(file='study/data/cube.fits', hdu='STAT'),
                error_kind='variance', file_m=None, roi_spat=None, roi_spec=None,
                clip_min=clip_min, clip_max=None, ccl_lcount=None,
                ccl_pcount=None, ccl_lratio=None, sclip_sigma=None,
                sclip_iters=None, minify=False, nanpad=None,
                dtype='float32', output_dir='study/data'))).json()
        for _ in range(600):
            job = client.get(f"/api/v1/jobs/{job['id']}").json()
            if job['state'] not in ('queued', 'running'):
                break
            time.sleep(0.1)
        assert job['state'] == 'complete', job['output']
        return job['files']
    assert prepare(0) == dict(
        file_d='study/data/prep_cube.fits',
        file_e='study/data/prep_cube_error.fits')
    prepared = fits.getdata(pathlib.Path(root, 'study/data/prep_cube.fits'))
    assert np.isnan(prepared[0]).all() and (prepared[2] == 1).all()
    # Prepared again, the same files are kept; others are numbered
    assert prepare(0)['file_d'] == 'study/data/prep_cube.fits'
    assert prepare(None)['file_d'] == 'study/data/prep_cube-2.fits'
    assert sorted(os.listdir(pathlib.Path(root, 'study/data'))) == [
        'cube.fits', 'prep_cube-2.fits', 'prep_cube-2.json',
        'prep_cube.fits', 'prep_cube.json', 'prep_cube_error-2.fits',
        'prep_cube_error.fits']
    # How each was prepared is recorded
    record = client.get(
        '/api/v1/preparations/study/data/prep_cube-2.fits').json()
    assert record['options']['clip_min'] is None
    assert record['options']['file_e'] == dict(
        file='study/data/cube.fits', hdu='STAT')
    assert record['files'] == dict(
        file_d='study/data/prep_cube-2.fits',
        file_e='study/data/prep_cube_error-2.fits')
    # Its record goes with it, and names no file in use
    assert client.delete(
        '/api/v1/data/study/data/prep_cube-2.fits').status_code == 204
    assert not pathlib.Path(root, 'study/data/prep_cube-2.json').exists()
    assert client.delete(
        '/api/v1/data/study/data/cube.fits').status_code == 204


def test_a_job_prepares_a_flux_map_into_the_project(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.PrimaryHDU(values, header).writeto(
        pathlib.Path(root, 'study/data/image.fits'))
    job = client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_brightness', options=dict(
            file_d='study/data/image.fits', file_e=None, file_m=None,
            roi_spat=[1, 3, 0, 3], clip_min=2, clip_max=None,
            ccl_lcount=None, ccl_pcount=None, ccl_lratio=None,
            sclip_sigma=None, sclip_iters=5, minify=False, nanpad=None,
            dtype='float32', output_dir='study/data'))).json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    assert job['files'] == dict(file_d='study/data/prep_image.fits')
    prepared = fits.getdata(pathlib.Path(root, 'study/data/prep_image.fits'))
    assert prepared.shape == (3, 2) and np.isnan(prepared[0, 0])
    assert prepared[2, 1] == 10


def test_a_job_prepares_moment_maps_with_one_mask(client, root):
    header = fits.Header(dict(
        CTYPE1='RA---TAN', CDELT1=-1 / 3600, CTYPE2='DEC--TAN',
        CDELT2=1 / 3600) | SKY_REFERENCES)
    flux = np.ones((4, 5), np.float32)
    velocity = np.full((4, 5), 100, np.float32)
    velocity[0, 0] = np.nan
    velocity[3, 4] = 900
    folder = pathlib.Path(root, 'study/data')
    fits.writeto(folder / 'mom0.fits', flux, header)
    fits.HDUList([fits.PrimaryHDU(velocity, header), fits.ImageHDU(
        np.ones_like(velocity), name='ERR')]).writeto(folder / 'mom1.fits')
    job = client.post('/api/v1/jobs', json=dict(
        task='prep_pixel_moments', options=dict(
            file_d=['study/data/mom0.fits', 'study/data/mom1.fits'],
            file_e=[None, dict(file='study/data/mom1.fits', hdu='ERR')],
            file_m=None, roi_spat=None, clip_min=None,
            clip_max=[None, 500], ccl_lcount=None, ccl_pcount=None,
            ccl_lratio=None, sclip_sigma=[None, None], sclip_iters=5,
            minify=False, nanpad=None, dtype='float32',
            output_dir='study/data'))).json()
    for _ in range(600):
        job = client.get(f"/api/v1/jobs/{job['id']}").json()
        if job['state'] not in ('queued', 'running'):
            break
        time.sleep(0.1)
    assert job['state'] == 'complete', job['output']
    assert job['files'] == dict(
        file_d=['study/data/prep_mom0.fits', 'study/data/prep_mom1.fits'],
        file_e=[None, 'study/data/prep_mom1_error.fits'])
    for name in ['prep_mom0.fits', 'prep_mom1.fits']:
        record = client.get(f'/api/v1/preparations/study/data/{name}').json()
        assert record['files'] == job['files']
    # A pixel left out of one map, as NaN or out of its range, is left
    # out of all
    prepared = fits.getdata(folder / 'prep_mom0.fits')
    assert np.isnan(prepared[0, 0]) and np.isnan(prepared[3, 4])
    assert np.isfinite(prepared).sum() == 18
