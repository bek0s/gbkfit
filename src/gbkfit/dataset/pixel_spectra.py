"""
The dataset of spectra on a grid of pixels: a spectral cube.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from gbkfit.config import ConfigProblem, DataFile, check_options
from gbkfit.grid import Rota, Rpix, Rval, SpectralAxis, Step
from gbkfit.instrument import LSF, PSF
from gbkfit.io import ErrorKind, MaskKind
from . import _grids
from ._continuum import has_continuum
from .base import DatasetGrid, Outliers, cleaned
from .deferred import Deferred
from .data import Data, DataFiles, Error


__all__ = [
    'DatasetPixelSpectra'
]


class DatasetPixelSpectra(DatasetGrid):
    """
    Spectra on a grid of pixels: a spectral cube.

    Its configuration has the options of from_files: the files of its
    one data item (data, mask, error) and its world coordinates.

    Parameters
    ----------
    spectra : Data
        The cube, of shape (nz, ny, nx): x, y and the spectral axis.
    step, rpix, rval : float or Sequence of float, optional
        The world coordinates of the axes on the sky (x and y;
        see Coords); their defaults are those of make_grid.
    rota : float, optional
        The rotation of the grid on the sky (see Coords).
    spectral : SpectralAxis, optional
        The spectral axis (see make_cube_grid): its world
        coordinates, the convention of its velocities, its rest and its
        medium; the data give its size.
    footprint : ndarray or Deferred, optional
        Where the instrument looked, of the shape of the cube or of its
        sky (see DatasetGrid).
    """

    # The axes of a spectral cube: x, y and the spectral axis
    ndim = 3
    spectral_axis = 2
    sky_pixels = True

    # The axes of its blocks and windows (see resample_blocks and
    # screen_outliers): of pixels and channels
    block_axes = ('x', 'y', 'the channels')

    config_constructors = ('from_files',)

    @staticmethod
    def type() -> str:
        return 'pixel_spectra'

    @staticmethod
    def type_title() -> str:
        return 'Pixel spectra (cube)'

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
            spectral: SpectralAxis | None = None,
            spatial_correlation: PSF | None = None,
            spectral_correlation: LSF | None = None,
            outliers: Outliers | None = None,
            mask_whole_spectra: bool = False,
            error_kind: ErrorKind = 'sigma',
            mask_kind: MaskKind = 'valid',
            footprint: DataFile | None = None
    ) -> DatasetPixelSpectra:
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
            The world coordinates of the axes on the sky (see Coords);
            by default, those of the header. Either rpix or rval can be
            given, and the other comes from the header
            (see coords_from_header).
        rota : float, optional
            The rotation of the grid on the sky; by default, that of the
            header.
        spectral : SpectralAxis, optional
            The world coordinates of the spectral axis, the convention
            of its velocities, its rest and its medium, given instead of
            those of the header (as those of the axes on the sky; the
            medium of the header, see coords_from_header); not its size,
            which the data give.
        spatial_correlation : PSF, optional
            The correlation of the noise on the sky (see Data).
        spectral_correlation : LSF, optional
            The correlation of the noise along the spectral axis; for
            Hanning-smoothed channels, two hanning convolved (see Data).
        outliers : Outliers, optional
            How the data are screened for outliers, which are masked
            (see screen_outliers).
        mask_whole_spectra : bool, optional
            Whether every spectrum with a masked value is masked whole,
            but for the channels masked in every spectrum
            (see mask_whole_spectra), after the outliers.
        error_kind : ErrorKind, optional
            What the file of the errors holds: 'sigma' (standard
            deviations), 'variance' or 'inverse_variance'
            (see read_arrays).
        mask_kind : MaskKind, optional
            What the file of the mask marks with values other than 0:
            'valid' (by default) or 'invalid' values (see read_arrays).
        footprint : str or tuple, optional
            The file of where the instrument looked (see DatasetGrid):
            of the shape of the cube, or of its sky.

        Returns
        -------
        DatasetPixelSpectra
            The dataset.
        """
        check_options(DatasetPixelSpectra.from_files, locals())
        files = DataFiles(
            data, mask, error, unit, beam, spatial_correlation,
            spectral_correlation, error_kind, mask_kind)
        item, options, projection = _grids.read_item(
            cls, files, step, rpix, rval, rota, spectral, footprint)
        return cleaned(
            cls(item, **options).projected(projection), outliers,
            mask_whole_spectra)

    def value_problems(self) -> list[ConfigProblem]:
        # The models of spectra have no continuum
        if not has_continuum(self['spectra'].data()):
            return []
        return [ConfigProblem(
            'warning', ['data'],
            'light at both ends of the spectra · subtract their continuum')]

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        return _grids.flatten_single_item(
            _grids.dump_grid_dataset(self, prefix, dump_path, overwrite),
            'spectra')

    def __init__(
            self,
            spectra: Data,
            step: Step | None = None,
            rpix: Rpix | None = None,
            rval: Rval | None = None,
            rota: Rota | None = None,
            spectral: SpectralAxis | None = None,
            footprint: np.ndarray | Deferred | None = None
    ):
        check_options(DatasetPixelSpectra.__init__, locals())
        super().__init__(
            dict(spectra=spectra), step, rpix, rval, rota, spectral,
            footprint)
