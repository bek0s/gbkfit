"""
The datasets of the projects of a workspace, drawn small, as a picture
of what they are (e.g. in the recipe of a fit, beside what is compared
with them).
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
from gbkfit_server.workspace.reader import load_dataset
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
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
