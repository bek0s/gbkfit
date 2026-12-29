"""
What the server shows of files and of models, as arrays and numbers.

The tests of what is true of a picture (e.g. that a line at 20 km/s is
seen at 20 km/s) ask here: how the server is asked is written once, and
can change without what is true.
"""

import dataclasses
import io
from typing import Any

import numpy as np
from astropy.io import fits

from gbkfit_server.describe.data_files import describe_data
from gbkfit_server.rendering.setup import (
    SetupFluxesRequest,
    SetupObservedRequest,
)
from gbkfit_server.views.datasets import Datasets
from gbkfit_server.views.store import Views
from gbkfit_server.workspace.workspace import Workspace

from stand_ins import render_context


# The room for the cubes that the views keep (bytes)
_ROOM = 2 ** 28

# The moment maps, by the names the server gives them
_MOMENTS = dict(flux='moment0', velocity='moment1', dispersion='moment2')


@dataclasses.dataclass
class Spectrum:
    """
    The values of a spectrum, and the coordinates of its channels, in
    their unit.
    """
    values: np.ndarray
    spectral: np.ndarray
    unit: str


@dataclasses.dataclass
class Evaluated:
    """
    The model of a setup as its first observation sees it: its arrays by
    their kind and item (e.g. 'model', 'spectra'), with their units and
    the paths of their pictures; where the galaxy is; and its rotation
    along its major axis (its positions, and its velocities there).
    """
    arrays: dict[tuple[str, str], np.ndarray]
    units: dict[tuple[str, str], str]
    paths: dict[tuple[str, str], str]
    placement: Any
    rotation: tuple[np.ndarray, np.ndarray] | None


class Pictures:
    """
    The pictures of a workspace with the project 'study'. The path of a
    picture is that of a file of the project (e.g. 'data/cube.fits'), or
    of an array of a model evaluated.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._views = Views(self._workspace, _ROOM)
        self._datasets = Datasets(self._workspace)

    def axes(self, path):
        """The number of pixels along each axis of a file, by CTYPE."""
        array = self._described(path)
        return dict(zip(array['axes'], array['shape'], strict=True))

    def velocities(self, path):
        """
        The convention of the velocities of a file, and those of its
        first and its last channel (km/s).
        """
        found = self._described(path)['velocities']
        return found['convention'], found['first'], found['last']

    def plane(self, path, channel):
        """A channel of a cube."""
        return self._views.channel(_in_study(path), 0, channel)

    def spectrum(self, path, pixel=(None, None), box=None):
        """
        The spectrum of a pixel (x, y), or the sum of those of a box
        (x0, x1, y0, y1, inclusive) or of all the pixels.
        """
        path = _in_study(path)
        cube = self._views.cube(path, 0)
        return Spectrum(
            self._views.spectrum(path, 0, *pixel, region=box),
            cube.spectral, cube.unit)

    def moments(self, path, seed_snr=0):
        """
        The moment maps of a cube, by name (moment0 to moment2): of all
        its voxels, or of those of its signal.
        """
        return _moments(self._views.moments(_in_study(path), 0, seed_snr))

    def pv(self, path, position_angle):
        """
        The cut through the middle of a cube at a position angle: its
        positions (pixels), and its values (channels, positions).
        """
        cut = self._views.pv(_in_study(path), 0, position_angle)
        return cut.positions, cut.data

    def profiles(self, data, model, error):
        """
        The sums of data, of a model and of errors in each channel, over
        the pixels where the data have signal.
        """
        found = self._views.profiles(
            *map(_in_study, (data, model, error)), snr=5)
        return found.data, found.model, found.error

    def dataset_map(self, dataset, item):
        """A map of a dataset, as a fit has it."""
        return self._datasets.map('study', dataset, item)[0]

    def dataset_moments(self, dataset):
        """The moment maps of all the voxels of a dataset of a cube."""
        return _moments(
            self._datasets.moments('study', dataset, snr=0).maps)

    def evaluated(self, **setup):
        """The model of a setup of the project, at its starts."""
        observed = self._render(SetupObservedRequest(
            path='study/setups/tried.yaml', setup=setup))
        arrays = {(a.kind, a.item): a for a in observed.arrays}
        rotation = observed.rotation
        return Evaluated(
            {key: a.cube.values for key, a in arrays.items()},
            {key: a.unit for key, a in arrays.items()},
            {key: self._views.put(a.cube) for key, a in arrays.items()},
            observed.placement,
            None if rotation is None else (
                np.array(rotation.positions), np.array(rotation.velocities)))

    def flux(self, **setup):
        """The flux of the model of a setup, and its unit."""
        light = self._render(SetupFluxesRequest(
            path='study/setups/tried.yaml', setup=setup))
        return light.total, light.unit

    def header(self, path):
        """The header of the FITS file of the model of a setup."""
        with fits.open(io.BytesIO(self._views.fits(path, 'model'))) as hdus:
            return hdus[0].header.copy()

    def _described(self, path):
        """What the headers of a file of one array say of it."""
        (array,) = describe_data(self._workspace, _in_study(path))
        return array

    def _render(self, request):
        with render_context(self._workspace, dict(type='host')) as context:
            return request.render(context)


def _in_study(path):
    """The path of a file of the project; of a model, as it is."""
    return path if path.startswith('@') else f'study/{path}'


def _moments(maps):
    """The moment maps, by the names of FITS and of the library."""
    return {name: maps[own] for own, name in _MOMENTS.items()}
