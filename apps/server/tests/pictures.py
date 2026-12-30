"""
The pictures of the server as arrays and numbers.

The tests of the content of a picture, e.g. that a line at 20 km/s is
shown at 20 km/s, use the class Pictures. Only this module knows how to
ask the server for a picture.
"""

import asyncio
import dataclasses
import io
from typing import Any

import numpy as np
from astropy.io import fits

from gbkfit_server.describe.data_files import (
    DataFileRequest,
    describe_data_file,
)
from gbkfit_server.evaluation.evaluations import (
    EvaluationRequest,
    Evaluations,
    FitsRequest,
    ViewsRequest,
)
from gbkfit_server.evaluation.loaded_setup import load_setup
from gbkfit_server.scene.light import light_of
from gbkfit_server.workspace.workspace import Workspace

from stand_ins import RendersHere


# The memory for the arrays that are kept for views (bytes)
_ROOM = 2 ** 28


@dataclasses.dataclass
class Spectrum:
    """
    The values of a spectrum, and the coordinates and the unit of its
    channels.
    """
    values: np.ndarray
    spectral: np.ndarray
    unit: str


@dataclasses.dataclass
class Evaluated:
    """
    The model of a setup, as the first observation sees it.

    Attributes
    ----------
    arrays
        The arrays by kind and item, e.g. ('model', 'spectra').
    units
        The unit of each array.
    paths
        The value that identifies each array in the methods of Pictures.
    placement
        The position and the orientation of the galaxy.
    rotation
        The positions along the major axis, and the velocities there.
        None if the model has no rotation.
    """
    arrays: dict[tuple[str, str], np.ndarray]
    units: dict[tuple[str, str], str]
    paths: dict[tuple[str, str], dict[str, Any]]
    placement: Any
    rotation: tuple[np.ndarray, np.ndarray] | None


class Pictures:
    """
    The pictures of a workspace with the project 'study'. A `path` is
    the path of a file in the project, e.g. 'data/cube.fits', or one of
    the paths of an evaluated model.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._renders = RendersHere(root)
        self._evaluations = Evaluations(
            self._workspace, self._renders, _ROOM)

    def axes(self, path):
        """
        Return the number of pixels along each axis of a file, by CTYPE.
        """
        array = self._described(path)
        return {
            axis.ctype: size
            for axis, size in zip(array.axes, array.shape, strict=True)}

    def velocities(self, path):
        """
        Return the convention of the velocities of a file, and the
        velocities of its first and last channel (km/s).
        """
        found = self._described(path).velocities
        return found.convention, found.first, found.last

    def plane(self, path, channel):
        """Return a channel of a cube."""
        view, arrays = self._view(path, view='planes', channel=channel)
        return arrays[view.planes[0].array]

    def spectrum(self, path, pixel=None, box=None):
        """
        Return the spectrum of a pixel (x, y), or the sum of the spectra
        in a box (x0, x1, y0, y1, ends included). Without either, return
        the sum over all pixels.
        """
        region = dict(kind='field')
        if pixel is not None:
            region = dict(kind='pixel', x=pixel[0], y=pixel[1])
        elif box is not None:
            region = dict(
                kind='box', x0=box[0], x1=box[1], y0=box[2], y1=box[3])
        view, _ = self._view(path, view='spectra', region=region)
        return Spectrum(
            _row(view.spectra[0].values),
            np.array(view.spectral_axis.values), view.spectral_axis.unit)

    def moments(self, path, seed_snr=0):
        """
        Return the moment maps of a cube by name, e.g. moment0. With
        `seed_snr` only the voxels of the signal count.
        """
        view, arrays = self._view(
            path, view='moments', seed_snr=seed_snr, maps=[
                'moment0', 'moment1', 'moment2', 'skewness',
                'excess_kurtosis'])
        return {map_.name: arrays[map_.array] for map_ in view.maps}

    def pv(self, path, position_angle):
        """
        Return the position-velocity cut through the centre of a cube:
        its positions (pixels), and its values (channels, positions).
        """
        view, arrays = self._view(
            path, view='pv', position_angle=position_angle)
        return np.array(view.positions), arrays[view.diagrams[0].array]

    def profiles(self, dataset):
        """
        Return the spectrum of a dataset and its errors, summed over the
        pixels with signal.
        """
        view, _ = self._view(
            _of_dataset(dataset), view='profiles', kinds=['data', 'error'])
        return tuple(_row(spectrum.values) for spectrum in view.spectra)

    def dataset_map(self, dataset, item):
        """Return a map of a dataset, as a fit reads the map."""
        view, arrays = self._view(
            _of_dataset(dataset), view='planes', item=item)
        return arrays[view.planes[0].array]

    def dataset_moments(self, dataset):
        """
        Return the moment maps of a dataset of a cube, from all its
        voxels.
        """
        return self.moments(_of_dataset(dataset))

    def evaluated(self, **setup):
        """Return the model of a setup at the start values."""
        of = dict(kind='setup', project='study', setup='tried', content=setup)
        evaluation, _ = asyncio.run(self._evaluations.evaluation(
            EvaluationRequest(of=of), _stays))
        arrays, units, paths = {}, {}, {}
        for item in evaluation.items:
            nchannels = item.shape[0] if len(item.shape) == 3 else 1
            for kind in item.kinds:
                key = kind, item.name
                paths[key] = dict(of, item=item.name, array_kind=kind)
                arrays[key] = np.stack([
                    self.plane(paths[key], channel)
                    for channel in range(nchannels)])
                units[key] = item.unit
        rotation = evaluation.rotation
        return Evaluated(
            arrays, units, paths, evaluation.placement,
            None if rotation is None else (
                np.array(rotation.positions), np.array(rotation.velocities)))

    def flux(self, **setup):
        """Return the flux of the model of a setup, and its unit."""
        light = asyncio.run(self._renders.render(_LightOfSetup(setup)))
        return light.total, light.unit

    def header(self, path):
        """Return the header of the FITS file of an array of a model."""
        of, array = _asked(path)
        file = asyncio.run(self._evaluations.fits(FitsRequest(
            of=of, item=array['item'], kind=array['kinds'][0]), _stays))
        with fits.open(io.BytesIO(file)) as hdus:
            return hdus[0].header.copy()

    def _described(self, path):
        """Return the description of a file that has one array."""
        (array,) = describe_data_file(
            self._workspace, DataFileRequest(file=f'study/{path}')).arrays
        return array

    def _view(self, path, **view):
        """
        Return a view and its arrays. The view must not be refused.
        """
        of, array = _asked(path)
        answer, arrays = asyncio.run(self._evaluations.views(
            ViewsRequest(of=of, views=[array | view]), _stays))
        (found,) = answer.views
        assert found.view == view['view'], found
        return found, arrays


async def _stays():
    """Wait forever, like a client that does not go away."""
    await asyncio.Event().wait()


@dataclasses.dataclass
class _LightOfSetup:
    """A render task for the light of a setup at its start values."""
    setup: dict[str, Any]
    title = 'the light of a setup'

    def render(self, context):
        """Return the light in the first observation."""
        loaded, params = load_setup(context, 'study', 'tried', self.setup)
        evaluation = loaded.evaluate(params.space, context.driver, [])
        return light_of(loaded.plan, 0, evaluation.values)


def _of_dataset(dataset):
    """Return the subject of a view that shows a dataset."""
    return dict(kind='dataset', project='study', dataset=dataset)


def _asked(path):
    """
    Return the subject of a view for a path (see Pictures), and the
    options that choose an array of the subject.
    """
    if isinstance(path, str):
        return dict(kind='data-file', file=f'study/{path}'), {}
    of = dict(path)
    item, kind = of.pop('item', None), of.pop('array_kind', None)
    return of, {} if kind is None else dict(item=item, kinds=[kind])


def _row(values):
    """Return values as an array, with NaN for None."""
    return np.array(values, dtype=float)
