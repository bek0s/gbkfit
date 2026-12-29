"""
A dataset drawn small, as a picture of what it is (e.g. in the recipe of
a fit, beside what is compared with it).
"""

import math
import warnings
from typing import Literal

import numpy as np
from pydantic import Field

from gbkfit.dataset import (
    DatasetGrid,
    DatasetPixelBrightness,
    DatasetPixelMoments,
    DatasetPixelSpectra,
)
from gbkfit_server.model import Model
from gbkfit_server.processes.arrays import Arrays
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.named_pieces import load_dataset
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Thumbnail',
    'ThumbnailRequest',
    'draw_thumbnail'
]


# The datasets whose maps are of the sky
_ON_THE_SKY = (
    DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra)


class ThumbnailRequest(Model):
    """A dataset of a project to draw small."""
    project: str
    dataset: PieceOrOptions
    size: int = Field(64, ge=2, le=256)
    """The most pixels across."""


class Thumbnail(Arrays):
    """A dataset drawn small: the array 'values' (ny, nx)."""
    item: str
    """The one of its data items that is drawn."""
    quantity: Literal['light', 'velocity']
    """
    light: of a cube, summed over its channels; velocity: about its
    median.
    """
    pixel_ratio: float
    """The height of its pixels over their width, on the sky."""


def draw_thumbnail(
        workspace: Workspace, request: ThumbnailRequest
) -> tuple[Thumbnail, dict[str, np.ndarray]]:
    """
    Draw a dataset small: of a cube, its light; of maps, its velocities,
    if it has them, else its first map. Each pixel is the mean of those
    that it covers.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the dataset cannot be read.
    """
    data = load_dataset(
        workspace.open_project(request.project), request.dataset)
    items = list(data.keys())
    item = 'moment1' if 'moment1' in items else items[0]
    values = data[item].data()
    quantity: Literal['light', 'velocity'] = 'light'
    with warnings.catch_warnings():
        # Of pixels of no value: NaN, as meant
        warnings.simplefilter('ignore', RuntimeWarning)
        if values.ndim == 3 and isinstance(data, DatasetGrid):
            # The spectral axis of the grid, in numpy order
            axis = values.ndim - 1 - _spectral_axis(data)
            values = np.nansum(values, axis=axis) \
                * np.where(np.isfinite(values).any(axis=axis), 1, np.nan)
        elif item == 'moment1':
            quantity = 'velocity'
            values = values - np.nanmedian(values)
        small = _shrunk(values, request.size)
    ratio = 1.0
    if isinstance(data, _ON_THE_SKY):
        step = data.grid().coords.step
        ratio = float(step[1] / step[0])
    return Thumbnail(
        item=item, quantity=quantity, pixel_ratio=ratio), dict(values=small)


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
