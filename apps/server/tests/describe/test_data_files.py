"""The descriptions of data files."""

import json
import pathlib
import shutil

import numpy as np
import pytest
from astropy.io import fits

import gbkfit.io
from gbkfit.tasks.prep import Preparation, write_preparation
from gbkfit_server.describe.data_files import (
    DataFileRequest,
    describe_data_file,
)
from gbkfit_server.server import Server
from gbkfit_server.tasks.executor import LocalExecutor
from gbkfit_server.workspace.reading import Reading
from gbkfit_server.workspace.workspace import Workspace

from builders import write_cube, write_data


def test_a_file_is_described_again_only_once_it_changes(root, monkeypatch):
    server = Server(root, LocalExecutor())
    path = pathlib.Path(root, 'study/data/map.fits')
    read = []
    describe_fits = gbkfit.io.describe_fits
    monkeypatch.setattr(gbkfit.io, 'describe_fits', lambda *args, **options: (
        read.append(args), describe_fits(*args, **options))[1])
    fits.writeto(path, np.zeros((3, 2)))
    for unit in (None, None, 'Jy', None):
        (array,) = describe_data_file(server.workspace, DataFileRequest(
            file='study/data/map.fits', reading=Reading(unit=unit))).arrays
        assert (array.shape, array.unit) == ((3, 2), unit)
    assert len(read) == 2
    fits.writeto(path, np.zeros((5, 4)), overwrite=True)
    (array,) = describe_data_file(
        server.workspace, DataFileRequest(file='study/data/map.fits')).arrays
    assert array.shape == (5, 4)


def test_the_velocities_of_a_file_are_as_it_says(pictures, root):
    # The velocities are radio velocities in the local standard of rest,
    # starting at 100 km/s
    cube = write_cube(
        root, 'lsrk.fits', np.ones((7, 5, 3)), CTYPE3='VRAD', CRVAL3=1e5,
        CRPIX3=1.0, CDELT3=4e3, CUNIT3='m/s', RESTFRQ=1420405751.768,
        SPECSYS='LSRK')
    convention, first, last = pictures.velocities(cube)
    assert convention == 'radio'
    assert (first, last) == pytest.approx((100, 124))


def described(root, name, hdus, **request):
    """
    Write a file to the data of the project, and return its description.
    """
    path = pathlib.Path(root, 'study/data', name)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return describe_data_file(
        Workspace(root),
        DataFileRequest(file=f'study/data/{name}', **request))


def test_an_array_is_in_the_order_of_numpy_with_its_axes(root):
    cube = write_cube(
        root, 'radio.fits', np.ones((7, 5, 3)), CTYPE3='VRAD', CRVAL3=1e5,
        CRPIX3=1.0, CDELT3=4e3, CUNIT3='m/s', RESTFRQ=1420405751.768,
        SPECSYS='LSRK', CROTA2=30.0, BMAJ=3 / 3600, BMIN=2 / 3600, BPA=20.0)
    (array,) = describe_data_file(
        Workspace(root), DataFileRequest(file=f'study/{cube}')).arrays
    assert array.shape == (7, 5, 3)
    assert [(axis.ctype, axis.cunit) for axis in array.axes] == [
        ('VRAD', 'm/s'), ('DEC--TAN', 'deg'), ('RA---TAN', 'deg')]
    assert array.pixel_scale == pytest.approx((1, 1))
    assert array.sky.reference_pixel == (1, 2)
    assert array.sky.rotation == pytest.approx(-30)
    assert (array.beam.bmaj, array.beam.bpa) == pytest.approx((3, 20))
    assert array.spectral.rest.model_dump() == dict(
        value=pytest.approx(1.420405751768), unit='GHz')
    velocities = array.velocities
    assert (velocities.convention, velocities.frame) == ('radio', 'lsrk')
    assert (velocities.first, velocities.last, velocities.width) \
        == pytest.approx((100, 124, 4))
    assert velocities.nchannels == 7
    # The range is as in the header, in the unit of the header
    assert array.spectral.unit == 'm s-1'
    assert array.header_range == pytest.approx((1e5, 1.24e5))


def test_an_axis_that_needs_a_rest_says_what_it_is_until_it_has_one(root):
    cards = dict(
        CTYPE3='AWAV', CRVAL3=6600.0, CRPIX3=1.0, CDELT3=1.25,
        CUNIT3='Angstrom')
    file = f"study/{write_cube(root, 'ifu.fits', np.ones((4, 3, 2)), **cards)}"
    (array,) = describe_data_file(
        Workspace(root), DataFileRequest(file=file)).arrays
    assert (array.spectral.quantity, array.spectral.medium) == (
        'wavelength', 'air')
    assert array.velocities is None and array.sky is None
    assert array.pixel_scale == pytest.approx((1, 1))
    assert [problem.path for problem in array.problems] == [
        ('spectral', 'rest')]
    (array,) = describe_data_file(Workspace(root), DataFileRequest(
        file=file, reading=dict(spectral=dict(rest='6562.8 Angstrom')))
    ).arrays
    assert array.problems == ()
    assert array.spectral.quantity == 'wavelength'
    assert array.velocities.convention == 'optical'
    assert array.velocities.rest == array.spectral.rest


def test_a_cube_with_a_beam_for_each_channel_has_them_all(root):
    header = fits.Header(dict(CASAMBM=True))
    beams = fits.BinTableHDU.from_columns([
        fits.Column('BMAJ', 'E', 'arcsec', array=np.array([5, 4, 3.0])),
        fits.Column('BMIN', 'E', 'arcsec', array=np.array([4, 3, 2.0])),
        fits.Column('BPA', 'E', 'deg', array=np.array([10, 20, 30.0])),
        fits.Column('CHAN', 'J', array=np.arange(3)),
        fits.Column('POL', 'J', array=np.zeros(3))], name='BEAMS')
    header.update(
        CTYPE1='RA---TAN', CRVAL1=10.0, CRPIX1=1.0, CDELT1=-1 / 3600,
        CTYPE2='DEC--TAN', CRVAL2=-30.0, CRPIX2=1.0, CDELT2=1 / 3600,
        CTYPE3='VRAD', CRVAL3=0.0, CRPIX3=1.0, CDELT3=4e3, CUNIT3='m/s')
    (array,) = described(
        root, 'casa.fits', [
            fits.PrimaryHDU(np.ones((3, 4, 5), np.float32), header), beams]
    ).arrays
    assert array.beam is None
    assert [(beam.bmaj, beam.bmin, beam.bpa) for beam in array.channel_beams] \
        == [(5, 4, 10), (4, 3, 20), (3, 2, 30)]


@pytest.mark.parametrize('shape', [(5,), (3, 5), (2, 2, 3, 5)])
def test_an_array_that_no_dataset_takes_is_described_too(root, shape):
    (array,) = described(
        root, 'odd.fits', [fits.PrimaryHDU(np.ones(shape))]).arrays
    assert array.shape == shape
    assert array.pixel_scale is None or len(shape) > 1


def test_how_a_file_was_prepared_goes_with_it(root):
    write_data(root)
    folder = pathlib.Path(root, 'study/data')
    shutil.copy(folder / 'map.fits', folder / 'prep_map.fits')
    write_preparation(Preparation(
        'prep_pixel_brightness', dict(
            file_d=str(folder / 'map.fits'), clip_min=0.5),
        dict(file_d=str(folder / 'prep_map.fits')),
        '2026-01-02T03:04:05+00:00', '1.0'))

    def prepared(file):
        return describe_data_file(
            Workspace(root), DataFileRequest(file=file)).preparation

    record = prepared('study/data/prep_map.fits')
    assert record.task == 'prep_pixel_brightness'
    assert record.options == dict(file_d='study/data/map.fits', clip_min=0.5)
    assert record.time.year == 2026
    assert [files.model_dump() for files in record.files] == [dict(
        data='study/data/prep_map.fits', error=None, mask=None,
        footprint=None)]
    assert prepared('study/data/map.fits') is None
    # The record of a newer version is ignored, but the file is still
    # read
    path = folder / 'prep_map.json'
    path.write_text(json.dumps(
        json.loads(path.read_text('utf-8')) | dict(version=99)), 'utf-8')
    assert prepared('study/data/prep_map.fits') is None
