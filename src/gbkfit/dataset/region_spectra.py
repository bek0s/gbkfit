"""
The dataset of spectra in regions of the sky (e.g. fibres, apertures,
bins).
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from gbkfit.config import ConfigProblem, DataFile, InputError, check_options
from gbkfit.grid import Grid, SpectralAxis
from gbkfit.instrument import LSF
from gbkfit.io import ErrorKind, MaskKind, header_shape, write_spectra
from . import _grids, _noise, _outliers
from .base import Dataset, Outliers, cleaned
from .data import Data, DataFiles, Error, NoiseCorrelation, dump_items
from .regions import Regions, regions_parser


__all__ = [
    'DatasetRegionSpectra'
]


class DatasetRegionSpectra(Dataset):
    """
    Spectra in regions of the sky (e.g. fibres, apertures, bins), with
    the world coordinates of their spectral axis. The regions are those
    of Regions.

    Its configuration has the regions, and the options of from_files:
    the files of its one data item (data, mask, error) and the world
    coordinates of its spectral axis.

    Its noise can be correlated along the spectral axis (e.g. by the
    resampling of the spectra), not between regions, which are not
    pixels of the sky (see noise_correlation).

    Parameters
    ----------
    spectra : Data
        The spectra, of shape (nchannels, nregions).
    regions : Regions
        The regions.
    spectral : SpectralAxis, optional
        The spectral axis (see make_cube_grid): its world
        coordinates, the convention of its velocities, its rest and its
        medium; the data give its size.

    Raises
    ------
    InputError
        If the spectra are not of one region each, or not of the
        channels of the valid pixels of the regions (see Regions.valid).
    ValueError
        If the spectral axis has another number of channels.
    """

    ndim = 2

    # The velocity along FITS y
    spectral_axis = 1

    # The axes of its blocks of residuals (see resample_blocks): runs of
    # consecutive regions, in their order, so of 1 region unless their
    # order follows the sky (e.g. fibres in a row), and of channels. The
    # noise that neighbouring regions share (e.g. bins smaller than the
    # beam) is then not kept.
    block_axes = ('the regions', 'the channels')

    config_constructors = ('from_files',)

    @staticmethod
    def type() -> str:
        return 'region_spectra'

    @staticmethod
    def type_title() -> str:
        return 'Region spectra (bins, fibres)'

    @classmethod
    def from_files(
            cls,
            data: DataFile,
            regions: Regions,
            mask: DataFile | None = None,
            error: DataFile | Error | None = None,
            unit: str | None = None,
            beam: Mapping[str, Any] | None = None,
            spectral: SpectralAxis | None = None,
            spectral_correlation: LSF | None = None,
            outliers: Outliers | None = None,
            mask_whole_spectra: bool = False,
            error_kind: ErrorKind = 'sigma',
            mask_kind: MaskKind = 'valid'
    ) -> DatasetRegionSpectra:
        """
        Read the dataset from FITS files (the regions along x, the
        velocity along y), with the world coordinates of the spectral
        axis of the file of its values unless given.

        Parameters
        ----------
        data : str or tuple
            The file of the spectra: a filename, or a filename and the
            HDU.
        regions : Regions
            The regions.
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
        spectral : SpectralAxis, optional
            The world coordinates of the spectral axis, the convention
            of its velocities, its rest and its medium, given instead of
            those of the header (either rpix or rval can be given, and
            the other comes from the header; see coords_from_header);
            not its size, which the data give.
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

        Returns
        -------
        DatasetRegionSpectra
            The dataset.
        """
        check_options(DatasetRegionSpectra.from_files, locals())
        files = DataFiles(
            data, mask, error, unit, beam,
            spectral_correlation=spectral_correlation,
            error_kind=error_kind, mask_kind=mask_kind)
        spectra, options, _ = _grids.read_item(
            cls, files, spectral=spectral)
        dataset = cls(spectra, regions, options['spectral'])
        return cleaned(dataset, outliers, mask_whole_spectra)

    @classmethod
    def file_problems(
            cls, options: Mapping[str, Any]) -> list[ConfigProblem]:
        # Of the files of its one item, read as its spectral axis says,
        # and of the regions on them
        grid = None, None, options.get('spectral')
        reading = _grids.file_references(cls, *grid).reading
        files = _grids.item_files(options)
        problems, model = _grids.item_file_problems(
            cls, files, _grids.stated_options(None, *grid), reading)
        problems += _grids.missing_unit(files)
        if model is not None and len(header_shape(model)) == cls.ndim:
            problems += _grids.problems_of(
                _check_regions, options['regions'], header_shape(model))
        return problems

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        coords = self._spectral_grid.coords

        def write(filename: str, array: np.ndarray) -> None:
            write_spectra(filename, array, coords, overwrite=overwrite)
        info = dict(
            type=self.type(),
            regions=regions_parser.dump(
                self._regions, prefix=prefix, dump_path=dump_path,
                overwrite=overwrite),
            # The convention of the velocities is in the header of the
            # file
            spectral={
                key: value for key, value in SpectralAxis.of(
                    self._spectral_grid).dump().items()
                if key not in ('size', 'convention')})
        info |= dump_items(self, write, prefix, dump_path, overwrite)
        return _grids.flatten_single_item(info, 'spectra')

    def __init__(
            self,
            spectra: Data,
            regions: Regions,
            spectral: SpectralAxis | None = None
    ):
        check_options(DatasetRegionSpectra.__init__, locals())
        super().__init__(dict(spectra=spectra))
        _check_regions(regions, spectra.shape())
        self._regions = regions
        self._spectral_grid = _grids.cube_grid(
            (), spectra.shape()[0], None, None, None, None, spectral)

    def regions(self) -> Regions:
        """Return the regions."""
        return self._regions

    def spectral_grid(self) -> Grid:
        """Return the grid of the spectral axis (one axis)."""
        return self._spectral_grid

    def noise_correlation(self, key: str) -> NoiseCorrelation | None:
        """
        Return the correlation of the noise of a data item on the
        separations of its channels (see Dataset.noise_correlation).
        """
        return _noise.noise_correlation(
            key, self[key], self._spectral_grid)

    def screen_outliers(
            self, size: Sequence[float], nsigma: float
    ) -> DatasetRegionSpectra:
        """
        Return a copy of it with the outliers of its spectra masked
        (see Dataset.screen_outliers): of the values of the region and
        of the regions nearest it, by their centres
        (see Regions.centres), in a window of channels centred on each,
        of the size (number of nearest regions, channels).
        """
        return _outliers.screen_regions(
            self, size, nsigma, self._regions.centres(), channels=True)


def _check_regions(regions: Regions, shape: tuple[int, ...]) -> None:
    """
    Raise InputError, at the option of the regions, unless spectra of a
    shape (nchannels, nregions) are of the regions, one each, and of the
    channels of their valid pixels, if any (see Regions.valid).
    """
    nchannels, nregions = shape
    if nregions != regions.nregions():
        raise InputError(
            f"{regions.nregions()} regions · the spectra are of {nregions}",
            ['regions'])
    if regions.valid_channels() not in (None, nchannels):
        raise InputError(
            f"valid pixels of {regions.valid_channels()} channels · the "
            f"spectra have {nchannels}", ['regions', 'valid'])
