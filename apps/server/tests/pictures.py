"""
What the server shows of files and of models, as arrays and numbers.

The tests of what is true of a picture (e.g. that a line at 20 km/s is
seen at 20 km/s) ask here: how the server is asked is written once, and
can change without what is true.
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
from gbkfit_server.rendering.evaluations import (
    EvaluationRequest,
    Evaluations,
    FitsRequest,
    ViewsRequest,
)
from gbkfit_server.rendering.fitted import evaluated_setup
from gbkfit_server.rendering.setup import setup_texts
from gbkfit_server.scene.light import light_of
from gbkfit_server.workspace.workspace import Workspace

from stand_ins import RendersHere


# The room for what is kept for views (bytes)
_ROOM = 2 ** 28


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
    what their pictures are asked for by; where the galaxy is; and its
    rotation along its major axis (its positions, and its velocities
    there).
    """
    arrays: dict[tuple[str, str], np.ndarray]
    units: dict[tuple[str, str], str]
    paths: dict[tuple[str, str], dict[str, Any]]
    placement: Any
    rotation: tuple[np.ndarray, np.ndarray] | None


class Pictures:
    """
    The pictures of a workspace with the project 'study'. A picture is
    asked for by the path of a file of the project (e.g.
    'data/cube.fits'), or by that of an array of a model evaluated.
    """

    def __init__(self, root):
        self._workspace = Workspace(root)
        self._renders = RendersHere(root)
        self._evaluations = Evaluations(
            self._workspace, self._renders, _ROOM)

    def axes(self, path):
        """The number of pixels along each axis of a file, by CTYPE."""
        array = self._described(path)
        return {
            axis.ctype: size
            for axis, size in zip(array.axes, array.shape, strict=True)}

    def velocities(self, path):
        """
        The convention of the velocities of a file, and those of its
        first and its last channel (km/s).
        """
        found = self._described(path).velocities
        return found.convention, found.first, found.last

    def plane(self, path, channel):
        """A channel of a cube."""
        view, arrays = self._view(path, view='planes', channel=channel)
        return arrays[view.planes[0].array]

    def spectrum(self, path, pixel=None, box=None):
        """
        The spectrum of a pixel (x, y), or the sum of those of a box
        (x0, x1, y0, y1, inclusive) or of all the pixels.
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
        The moment maps of a cube, by name (e.g. moment0): of all its
        voxels, or of those of its signal.
        """
        view, arrays = self._view(
            path, view='moments', seed_snr=seed_snr, maps=[
                'moment0', 'moment1', 'moment2', 'skewness',
                'excess_kurtosis'])
        return {map_.name: arrays[map_.array] for map_ in view.maps}

    def pv(self, path, position_angle):
        """
        The cut through the middle of a cube at a position angle: its
        positions (pixels), and its values (channels, positions).
        """
        view, arrays = self._view(
            path, view='pv', position_angle=position_angle)
        return np.array(view.positions), arrays[view.diagrams[0].array]

    def profiles(self, dataset):
        """
        The sums of a dataset in each channel, and their errors, over
        the pixels where it has signal.
        """
        view, _ = self._view(
            _of_dataset(dataset), view='profiles', kinds=['data', 'error'])
        return tuple(_row(spectrum.values) for spectrum in view.spectra)

    def dataset_map(self, dataset, item):
        """A map of a dataset, as a fit has it."""
        view, arrays = self._view(
            _of_dataset(dataset), view='planes', item=item)
        return arrays[view.planes[0].array]

    def dataset_moments(self, dataset):
        """The moment maps of all the voxels of a dataset of a cube."""
        return self.moments(_of_dataset(dataset))

    def evaluated(self, **setup):
        """The model of a setup of the project, at its starts."""
        of = dict(kind='setup', project='study', name='tried', content=setup)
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
        """The flux of the model of a setup, and its unit."""
        light = asyncio.run(self._renders.render(_LightOfSetup(setup)))
        return light.total, light.unit

    def header(self, path):
        """The header of the FITS file of an array of a model."""
        of, array = _asked(path)
        file = asyncio.run(self._evaluations.fits(FitsRequest(
            of=of, item=array['item'], kind=array['kinds'][0]), _stays))
        with fits.open(io.BytesIO(file)) as hdus:
            return hdus[0].header.copy()

    def _described(self, path):
        """What the headers of a file of one array say of it."""
        (array,) = describe_data_file(
            self._workspace, DataFileRequest(file=f'study/{path}')).arrays
        return array

    def _view(self, path, **view):
        """A view, and its arrays; one that is refused is a mistake."""
        of, array = _asked(path)
        answer, arrays = asyncio.run(self._evaluations.views(
            ViewsRequest(of=of, views=[array | view]), _stays))
        (found,) = answer.views
        assert found.view == view['view'], found
        return found, arrays


async def _stays():
    """The client of a picture does not go away."""
    await asyncio.Event().wait()


@dataclasses.dataclass
class _LightOfSetup:
    """The light of a setup of the project, at its starts."""
    setup: dict[str, Any]
    title = 'the light of a setup'

    def render(self, context):
        """Return the light that its first observation sees."""
        filename = context.workspace.path('study/setups/tried.yaml')
        with evaluated_setup(
                context, filename, setup_texts(filename, self.setup), 0,
                []) as (_, loaded, evaluation):
            return light_of(loaded.group_plan(), 0, evaluation.values)


def _of_dataset(dataset):
    """What the pictures of a dataset are asked for by."""
    return dict(kind='dataset', project='study', dataset=dataset)


def _asked(path):
    """
    What a picture is of, by the path of a file of the project or that
    of an array of a model; and what of it.
    """
    if isinstance(path, str):
        return dict(kind='data-file', file=f'study/{path}'), {}
    of = dict(path)
    item, kind = of.pop('item', None), of.pop('array_kind', None)
    return of, {} if kind is None else dict(item=item, kinds=[kind])


def _row(values):
    """The values of a series, NaN where there is none."""
    return np.array(values, dtype=float)
