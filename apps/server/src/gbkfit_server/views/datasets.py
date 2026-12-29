"""
The datasets of the projects of a workspace, drawn: small, as a picture
of what they are (e.g. in the recipe of a fit, beside what is compared
with them), and as the maps a fit has of them: a map without the values
it leaves out, or the quick moment maps of a cube.
"""

import dataclasses
import math
import warnings
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from gbkfit.dataset import (
    DatasetGrid,
    DatasetPixelBrightness,
    DatasetPixelMoments,
    DatasetPixelSpectra,
)
from gbkfit.units import format_unit
from gbkfit_server.errors import Invalid
from gbkfit_server.model import Unit
from gbkfit_server.processes.arrays import Arrays
from gbkfit_server.workspace.reader import load_dataset
from gbkfit_server.workspace.workspace import Workspace

from .measures import channel_range, is_signal_alone, moments_of, signal_of


__all__ = [
    'DatasetMapInfo',
    'DatasetMoments',
    'DatasetMomentsInfo',
    'DatasetPicture',
    'DatasetPictureInfo',
    'Datasets'
]


# The datasets whose maps are of the sky
_ON_THE_SKY = (
    DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra)


class DatasetPictureInfo(BaseModel):
    """
    A dataset drawn small (see DatasetPicture): the name of its map
    drawn, what it is ('light' or 'velocity', centred on its median),
    its width and height (pixels), the height of its pixels over their
    width on the sky, and its values row by row (numpy order; null where
    it has none).
    """
    key: str
    kind: Literal['light', 'velocity']
    width: int
    height: int
    pixel_ratio: float
    values: list[float | None]


class DatasetMapInfo(Arrays):
    """A map of a dataset: the array of the name of its item."""
    unit: Unit


class DatasetMomentsInfo(Arrays):
    """
    The quick moment maps of the cube of a dataset, by their names
    (ny, nx).
    """
    is_signal_alone: bool
    """They are of all the voxels it keeps (see DatasetMoments)."""


@dataclasses.dataclass
class DatasetPicture:
    """
    A dataset drawn small: the name of its map drawn, what the map is
    ('light': of a cube, its light summed over its channels, or a map of
    light; 'velocity': a map of the first moment, centred on its
    median), its width and height (pixels), the height of its pixels
    over their width (on the sky, of a map of it), and its values, row
    by row from the first (numpy order; None where it has none).
    """
    key: str
    kind: Literal['light', 'velocity']
    width: int
    height: int
    pixel_ratio: float
    values: list[float | None]


@dataclasses.dataclass
class DatasetMoments:
    """
    The quick moment maps of the cube of a dataset (see
    Datasets.moments), by name, and whether they are of all the voxels
    it keeps, whatever the signal-to-noise ratio, as these are its
    signal alone (see views.is_signal_alone).
    """
    maps: dict[str, np.ndarray]
    is_signal_alone: bool


class Datasets:
    """
    The datasets of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def picture(
            self, project: str, dataset: str | Mapping[str, Any], size: int
    ) -> DatasetPicture:
        """
        Return a dataset of a project drawn at most size pixels across
        (see DatasetPicture): of a cube, its light summed over its
        channels; of maps, that of its first moment (its velocities), if
        it has one, else its first map; each pixel the mean of those it
        covers.

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the dataset cannot be read.
        """
        data = load_dataset(self._workspace.open_project(project), dataset)
        keys = list(data.keys())
        key = 'moment1' if 'moment1' in keys else keys[0]
        values = data[key].data()
        kind: Literal['light', 'velocity'] = 'light'
        with warnings.catch_warnings():
            # Of pixels of no value: NaN, as meant
            warnings.simplefilter('ignore', RuntimeWarning)
            if values.ndim == 3 and isinstance(data, DatasetGrid):
                # The spectral axis of the grid, in numpy order
                axis = values.ndim - 1 - _spectral_axis(data)
                values = np.nansum(values, axis=axis) \
                    * np.where(np.isfinite(values).any(axis=axis), 1, np.nan)
            elif key == 'moment1':
                kind = 'velocity'
                values = values - np.nanmedian(values)
            small = _shrunk(values, size)
        ratio = 1.0
        if isinstance(data, _ON_THE_SKY):
            step = data.grid().coords.step
            ratio = float(step[1] / step[0])
        return DatasetPicture(
            key, kind, small.shape[1], small.shape[0], ratio,
            [None if not math.isfinite(v) else float(v)
             for v in small.ravel()])

    def map(
            self, project: str, dataset: str | Mapping[str, Any], key: str
    ) -> tuple[np.ndarray, str | None]:
        """
        Return a map of a dataset of a project, by the name of its item
        (e.g. 'moment1'), as a fit has it: NaN where a value is left out
        (missing, masked, or of an error that is not one); and its unit
        there, if known (e.g. km/s of velocities of a file in m/s).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the dataset cannot be read, or has no such map.
        """
        data = load_dataset(self._workspace.open_project(project), dataset)
        if key not in data or data[key].data().ndim != 2:
            raise Invalid(f"the dataset has no map {key!r}")
        unit = data[key].unit()
        return data[key].data(), None if unit is None else format_unit(unit)

    def moments(
            self,
            project: str,
            dataset: str | Mapping[str, Any],
            snr: float,
            method: Literal['moments', 'gauss_hermite'] = 'moments',
            channels: tuple[int, int] | None = None
    ) -> DatasetMoments:
        """
        Return the quick moment maps of a dataset of a cube of a project
        (see views.moments_of), of its values as a fit has them, of the
        voxels of the mask of their signal of a signal-to-noise ratio,
        of their errors, if it has them (see views.signal_of; 0: of all
        of them): of all its channels, or of those of its mask in a
        range (the first and the last, inclusive).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the dataset cannot be read, is not of a cube, or has no
            such channels.
        """
        data = load_dataset(self._workspace.open_project(project), dataset)
        if not isinstance(data, DatasetPixelSpectra):
            raise Invalid("the dataset is not of a cube")
        values, errors = data['spectra'].data(), data['spectra'].error()
        part = channel_range(values.shape[0], channels)
        # Of all the channels, which know the noise better than a few
        signal = np.ones(values.shape, bool) if snr == 0 \
            else signal_of(values, snr, errors)
        return DatasetMoments(
            moments_of(
                values[part],
                data.grid().centres(_spectral_axis(data))[part],
                signal[part], method),
            is_signal_alone(values, errors))


def _spectral_axis(cube: DatasetGrid) -> int:
    """Return the spectral axis of the grid of a cube (FITS order)."""
    axis = cube.grid().spectral_axis
    assert axis is not None
    return axis


def _shrunk(values: np.ndarray, size: int) -> np.ndarray:
    """
    Return a map at most size pixels across: each pixel the mean of the
    block of pixels it covers (NaN where none has a value).
    """
    factor = max(1, math.ceil(max(values.shape) / size))
    ny, nx = (math.ceil(n / factor) * factor for n in values.shape)
    padded = np.full((ny, nx), np.nan)
    padded[:values.shape[0], :values.shape[1]] = values
    blocks = padded.reshape(ny // factor, factor, nx // factor, factor)
    return np.nanmean(blocks, axis=(1, 3))
