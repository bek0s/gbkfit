"""The descriptions of files of data."""

import pathlib

import numpy as np
from astropy.io import fits

import gbkfit.io
from gbkfit_server.describe.data_files import describe_data
from gbkfit_server.runs.executor import LocalExecutor
from gbkfit_server.server import Server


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
