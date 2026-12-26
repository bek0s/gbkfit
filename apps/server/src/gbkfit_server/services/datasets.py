"""
The datasets of the projects of a workspace, as the library reads them
(see gbkfit.dataset): loaded (a piece of a project by name, or the
options of one), and drawn small, as a picture of what they are (e.g. in
the recipe of a fit, beside what is compared with them).
"""

import dataclasses
import math
import os
import warnings
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

import gbkfit.project
from gbkfit.config import ConfigError, error_message, paths_relative_to
from gbkfit.dataset import (
    Dataset, DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra,
    dataset_parser)

from .errors import Invalid
from .workspace import Workspace


__all__ = [
    'DatasetPicture',
    'Datasets',
    'load_dataset'
]


# The datasets whose maps are of the sky
_ON_THE_SKY = (
    DatasetPixelBrightness, DatasetPixelMoments, DatasetPixelSpectra)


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
        Invalid
            If the dataset cannot be read.
        """
        data = load_dataset(self._workspace.path(project), dataset)
        keys = list(data.keys())
        key = 'moment1' if 'moment1' in keys else keys[0]
        values = data[key].data()
        kind: Literal['light', 'velocity'] = 'light'
        with warnings.catch_warnings():
            # Of pixels of no value: NaN, as meant
            warnings.simplefilter('ignore', RuntimeWarning)
            if values.ndim == 3:
                # The spectral axis of the grid, in numpy order
                axis = values.ndim - 1 - data.grid().spectral_axis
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


def load_dataset(root: str, dataset: str | Mapping[str, Any]) -> Dataset:
    """
    Return a dataset of the project of a folder: a piece of it by name,
    or the options of one (its files relative to the project).

    Raises
    ------
    Invalid
        If the dataset cannot be read.
    """
    try:
        resolved = gbkfit.project.resolve(
            dict(datasets=[dataset]), os.path.join(root, 'observe.yaml'),
            gbkfit.project.open(root))
        with paths_relative_to(root):
            return dataset_parser.load(resolved.config['datasets'][0])
    except (ConfigError, ValueError, TypeError, OSError) as e:
        raise Invalid(error_message(e)) from e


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
