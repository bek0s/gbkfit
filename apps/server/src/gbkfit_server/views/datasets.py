"""
A dataset drawn small, as a picture of what it is (e.g. in the recipe of
a fit, beside what is compared with it).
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
from gbkfit_server.model import Model
from gbkfit_server.scene.pictures import has_picture
from gbkfit_server.workspace.drafts import PieceOrOptions
from gbkfit_server.workspace.file_states import FileStates
from gbkfit_server.workspace.named_pieces import read_dataset
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'Thumbnail',
    'ThumbnailRequest',
    'Thumbnails'
]


# How many thumbnails are kept: the latest used
_KEPT = 1024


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


class _Drawn(NamedTuple):
    """A thumbnail, its values, and the files that it was drawn of."""
    header: Thumbnail
    values: np.ndarray
    files: FileStates


class Thumbnails:
    """
    The datasets of the projects of a workspace, drawn small: each again
    only once a file that it was drawn of has changed.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    """

    def __init__(self, workspace: Workspace):
        self._workspace = workspace
        self._lock = threading.Lock()
        # By what was asked for, in the order they were last used
        self._drawn: OrderedDict[str, _Drawn] = OrderedDict()

    def of(
            self, request: ThumbnailRequest
    ) -> tuple[Thumbnail, dict[str, np.ndarray]]:
        """
        Return a dataset drawn small, and its values.

        Raises
        ------
        NotFound
            If the project does not exist.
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
    Draw a dataset small: of a cube, its light; of maps, its velocities,
    if it has them, else its first map. Each pixel is the mean of those
    that it covers.
    """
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
        small = _shrunk(values, size)
    ratio = 1.0
    if data.sky_pixels and isinstance(data, DatasetGrid):
        step = data.grid().coords.step
        ratio = float(step[1] / step[0])
    return Thumbnail(item=item, quantity=quantity, pixel_ratio=ratio), small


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
