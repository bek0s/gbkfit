"""
The dataset of brightness on a grid of pixels: an image.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from gbkfit.config import DataFile, check_options
from gbkfit.grid import Rota, Rpix, Rval, Step
from gbkfit.instrument import PSF
from gbkfit.io import ErrorKind, MaskKind
from . import _grids
from .base import DatasetGrid, Outliers, cleaned
from .deferred import Deferred
from .data import Data, DataFiles, Error


__all__ = [
    'DatasetPixelBrightness'
]


class DatasetPixelBrightness(DatasetGrid):
    """
    Brightness on a grid of pixels: an image.

    Its configuration has the options of from_files: the files of its
    one data item (data, mask, error) and its world coordinates.

    Parameters
    ----------
    brightness : Data
        The image, of shape (ny, nx).
    step, rpix, rval : float or Sequence of float, optional
        The world coordinates of the grid (see Coords); their
        defaults are those of make_grid.
    rota : float, optional
        The rotation of the grid on the sky (see Coords).
    footprint : ndarray or Deferred, optional
        Where the instrument looked (see DatasetGrid).
    """

    # An image has no spectral axis
    ndim = 2
    spectral_axis = None
    sky_pixels = True

    # The axes of its blocks and windows (see resample_blocks and
    # screen_outliers)
    block_axes = ('x', 'y')

    config_constructors = ('from_files',)

    @staticmethod
    def type() -> str:
        return 'pixel_brightness'

    @staticmethod
    def type_title() -> str:
        return 'Pixel brightness (image)'

    @classmethod
    def from_files(
            cls,
            data: DataFile,
            mask: DataFile | None = None,
            error: DataFile | Error | None = None,
            unit: str | None = None,
            beam: Mapping[str, Any] | None = None,
            step: Step | None = None,
            rpix: Rpix | None = None,
            rval: Rval | None = None,
            rota: Rota | None = None,
            spatial_correlation: PSF | None = None,
            outliers: Outliers | None = None,
            error_kind: ErrorKind = 'sigma',
            mask_kind: MaskKind = 'valid',
            footprint: DataFile | None = None
    ) -> DatasetPixelBrightness:
        """
        Read the dataset from FITS files, with the world coordinates of
        the file of its values unless given.

        Parameters
        ----------
        data : str or tuple
            The file of the values: a filename, or a filename and the
            HDU.
        mask : str or tuple, optional
            The file of the mask.
        error : str or tuple or float, optional
            The file of the errors, or one error for all the values.
        unit : str, optional
            The unit of the values; by default, that of the header
            (see Data.from_files).
        beam : Mapping, optional
            The options of their beam (see Beam); by default, that of
            the header.
        step, rpix, rval : float or Sequence of float, optional
            The world coordinates of the grid (see Coords); by default,
            those of the header. Either rpix or rval can be given, and
            the other comes from the header (see coords_from_header).
        rota : float, optional
            The rotation of the grid on the sky; by default, that of the
            header.
        spatial_correlation : PSF, optional
            The correlation of the noise on the sky (see Data).
        outliers : Outliers, optional
            How the data are screened for outliers, which are masked
            (see screen_outliers).
        error_kind : ErrorKind, optional
            What the file of the errors holds: 'sigma' (standard
            deviations), 'variance' or 'inverse_variance'
            (see read_arrays).
        mask_kind : MaskKind, optional
            What the file of the mask marks with values other than 0:
            'valid' (by default) or 'invalid' values (see read_arrays).
        footprint : str or tuple, optional
            The file of where the instrument looked (see DatasetGrid).

        Returns
        -------
        DatasetPixelBrightness
            The dataset.
        """
        check_options(DatasetPixelBrightness.from_files, locals())
        files = DataFiles(
            data, mask, error, unit, beam,
            spatial_correlation=spatial_correlation, error_kind=error_kind,
            mask_kind=mask_kind)
        item, options, projection = _grids.read_item(
            cls, files, step, rpix, rval, rota, footprint=footprint)
        return cleaned(
            cls(item, **options).projected(projection), outliers)

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        return _grids.flatten_single_item(
            _grids.dump_grid_dataset(self, prefix, dump_path, overwrite),
            'brightness')

    def __init__(
            self,
            brightness: Data,
            step: Step | None = None,
            rpix: Rpix | None = None,
            rval: Rval | None = None,
            rota: Rota | None = None,
            footprint: np.ndarray | Deferred | None = None
    ):
        check_options(DatasetPixelBrightness.__init__, locals())
        super().__init__(
            dict(brightness=brightness), step, rpix, rval, rota,
            footprint=footprint)
