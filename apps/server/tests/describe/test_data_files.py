"""The descriptions of files of data."""

import pathlib

import numpy as np
import pytest
from astropy.io import fits

import gbkfit.io
from gbkfit_server.describe.data_files import describe_data
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server

from builders import write_cube


def test_a_file_is_described_again_only_once_it_changes(root, monkeypatch):
    server = Server(root, LocalExecutor())
    path = pathlib.Path(root, 'study/data/map.fits')
    read = []
    describe_fits = gbkfit.io.describe_fits
    monkeypatch.setattr(gbkfit.io, 'describe_fits', lambda *args, **options: (
        read.append(args), describe_fits(*args, **options))[1])
    fits.writeto(path, np.zeros((3, 2)))
    for unit in (None, None, 'Jy', None):
        (array,) = describe_data(
            server.workspace, 'study/data/map.fits', unit=unit)
        assert (array['shape'], array['unit']) == ([2, 3], unit)
    assert len(read) == 2
    fits.writeto(path, np.zeros((5, 4)), overwrite=True)
    (array,) = describe_data(server.workspace, 'study/data/map.fits')
    assert array['shape'] == [4, 5]


def test_the_velocities_of_a_file_are_as_it_says(pictures, root):
    # Radio velocities from 100 km/s, in the local standard of rest
    cube = write_cube(
        root, 'lsrk.fits', np.ones((7, 5, 3)), CTYPE3='VRAD', CRVAL3=1e5,
        CRPIX3=1.0, CDELT3=4e3, CUNIT3='m/s', RESTFRQ=1420405751.768,
        SPECSYS='LSRK')
    convention, first, last = pictures.velocities(cube)
    assert convention == 'radio'
    assert (first, last) == pytest.approx((100, 124))
