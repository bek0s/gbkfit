"""
Small pictures of datasets, e.g. for the table of the datasets of a
project.
"""

import math
import threading
import warnings
from collections import OrderedDict
from typing import Literal, NamedTuple

import numpy as np
from pydantic import Field

from gbkfit.dataset import Dataset, DatasetGrid
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import Invalid
from gbkfit_server.files.states import FileStates
from gbkfit_server.model import Model
from gbkfit_server.scene.pictures import has_picture
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.named_pieces import read_dataset
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Thumbnail',
    'ThumbnailRequest',
    'Thumbnails'
]


# How many thumbnails are kept. The least recently used are dropped.
_KEPT = 1024


class ThumbnailRequest(Model):
    """A request for a small picture of a dataset."""
    project: str
    dataset: PieceOrOptions
    size: int = Field(64, ge=2, le=256)
    """The largest number of pixels along a side of the picture."""


class Thumbnail(Arrays):
    """
    A small picture of a dataset. The array `values` has the shape
    (ny, nx).
    """
    item: str
    """The name of the item of the dataset that is drawn."""
    quantity: Literal['light', 'velocity']
    """
    The meaning of the values. With `light`, a cube is summed over its
    channels. With `velocity`, the median velocity is subtracted.
    """
    pixel_ratio: float
    """
    The height of a pixel divided by its width, both measured on the
    sky.
    """


class _Drawn(NamedTuple):
    """A thumbnail, its values, and the files of its dataset."""
    header: Thumbnail
    values: np.ndarray
    files: FileStates


class Thumbnails:
    """
    The thumbnails of the datasets of a workspace. They are kept in
    memory, and drawn again only if a file of the dataset has changed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        self._lock = threading.Lock()
        # The thumbnails by their request, in JSON. The least recently
        # used one comes first.
        self._drawn: OrderedDict[str, _Drawn] = OrderedDict()

    def of(
            self, request: ThumbnailRequest
    ) -> tuple[Thumbnail, dict[str, np.ndarray]]:
        """
        Return the thumbnail of a dataset, and its values.

        Raises
        ------
        NotFound
            If the project or the dataset does not exist.
        Invalid
            If the dataset cannot be read, or has no picture (see
            has_picture).
        """
        project = self._workspace.open_project(request.project)
        key = request.model_dump_json()
        with self._lock:
            drawn = self._drawn.get(key)
        if drawn is None or not drawn.files.are_current():
            read = read_dataset(project, request.dataset)
            if not has_picture(type(read.dataset)):
                raise Invalid(
                    f"{read.dataset.type()} is not on a grid: it has no "
                    f"picture")
            drawn = _Drawn(*_draw(read.dataset, request.size), read.files)
        with self._lock:
            self._drawn[key] = drawn
            self._drawn.move_to_end(key)
            if len(self._drawn) > _KEPT:
                self._drawn.popitem(last=False)
        return drawn.header, dict(values=drawn.values)


def _draw(data: Dataset, size: int) -> tuple[Thumbnail, np.ndarray]:
    """
    Draw a thumbnail of a dataset, at most `size` pixels across. A cube
    is summed over its channels. Of maps, the velocities are drawn if
    there are any, or else the first map.
    """
    items = list(data.keys())
    item = 'moment1' if 'moment1' in items else items[0]
    values = data[item].data()
    quantity: Literal['light', 'velocity'] = 'light'
    with warnings.catch_warnings():
        # Pixels without values give a warning and NaN, which is meant
        warnings.simplefilter('ignore', RuntimeWarning)
        if values.ndim == 3 and isinstance(data, DatasetGrid):
            # The grid counts its axes from x, and numpy from the
            # slowest axis
            axis = values.ndim - 1 - _spectral_axis(data)
            values = np.nansum(values, axis=axis) \
                * np.where(np.isfinite(values).any(axis=axis), 1, np.nan)
        elif item == 'moment1':
            quantity = 'velocity'
            values = values - np.nanmedian(values)
        small = _shrunk(values, size)
    ratio = 1.0
    if data.sky_pixels and isinstance(data, DatasetGrid):
        step = data.grid().coords.step
        ratio = float(step[1] / step[0])
    return Thumbnail(item=item, quantity=quantity, pixel_ratio=ratio), small


def _spectral_axis(cube: DatasetGrid) -> int:
    """
    Return the index of the spectral axis of the grid of a cube. The
    axes are counted from x, as in FITS.
    """
    axis = cube.grid().spectral_axis
    assert axis is not None
    return axis


def _shrunk(values: np.ndarray, size: int) -> np.ndarray:
    """
    Return a map that is at most `size` pixels across. Each pixel is the
    mean of a block of pixels, or NaN if the block has no value.
    """
    factor = max(1, math.ceil(max(values.shape) / size))
    ny, nx = (math.ceil(n / factor) * factor for n in values.shape)
    padded = np.full((ny, nx), np.nan)
    padded[:values.shape[0], :values.shape[1]] = values
    blocks = padded.reshape(ny // factor, factor, nx // factor, factor)
    return np.nanmean(blocks, axis=(1, 3))
