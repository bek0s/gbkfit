"""
The options of the kinds of observations on the sky: the types of their
oversampling, subpixels and median filter (those of their grids are
those of every grid on the sky, see gbkfit.grid.options), the
configuration of grids and of the options their data give, and checks of
options.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, TypeAlias

from annotated_types import Ge, Len
from pydantic import PositiveInt

from gbkfit.config import InputError, warn
from gbkfit.dataset import (
    Regions, RegionsBins, UVCoverage, regions_parser)
from gbkfit.grid import Grid, SpectralAxis, grid_options
from gbkfit.instrument import Instrument

if TYPE_CHECKING:
    from ..observation import DataProperties


# The options of the axes on the sky of the grid of an observation
# (see grid_options)
GRID_OPTIONS = ('size', 'step', 'rpix', 'rval', 'rota')

# How many times the model is oversampled along each axis of the data
# (see ObservationSky), of data of two axes (an image, moment maps,
# spectra along a slit, a dispersed image) or of three (a cube)
Oversampling2: TypeAlias = Annotated[Sequence[PositiveInt], Len(2, 2)]
Oversampling3: TypeAlias = Annotated[Sequence[PositiveInt], Len(3, 3)]

# How finely each pixel of the model is sampled on the sky
# (see ObservationSky)
Subpixels: TypeAlias = PositiveInt

# The size of a median filter (see check_median_size)
MedianSize: TypeAlias = Annotated[int, Ge(3)]


def dump_grid(grid: Grid) -> dict[str, Any]:
    """
    Return the configuration of the grid of an observation: its options
    (see grid_options), with its spectral axis dumped, if any.
    """
    options = grid_options(grid)
    if 'spectral' in options:
        options['spectral'] = options['spectral'].dump()
    return options


def in_files(value: Any) -> bool:
    """
    Return whether the value of an option of the kind of an observation
    on the sky that data give is in a file in its configuration (regions
    in bins, and a UV coverage; see config_value).
    """
    return isinstance(value, (RegionsBins, UVCoverage))


def config_value(
        value: Any, prefix: str | None, dump_path: bool, overwrite: bool
) -> Any:
    """
    Return the value of an option of the kind of an observation on the
    sky that data give (see ObservationSky.data_options) as a
    configuration: a spectral axis, regions and a UV coverage dumped
    (the files of those in files named with the prefix, which they need;
    see in_files and Regions.dump), a tuple as a list, and others as
    they are (numbers).
    """
    if isinstance(value, SpectralAxis):
        return value.dump()
    if isinstance(value, Regions):
        return regions_parser.dump(
            value, prefix=prefix, dump_path=dump_path, overwrite=overwrite)
    if isinstance(value, UVCoverage):
        return value.dump(prefix, dump_path, overwrite)
    if isinstance(value, tuple):
        return list(value)
    return value


def without_options_from_data(
        info: dict[str, Any], properties: DataProperties | None
) -> dict[str, Any]:
    """
    Return the options of the kind of an observation (info, as dumped)
    without those that the data it is made for gave
    (see DataProperties), if it is made for data.
    """
    if properties is None:
        return info
    return {k: v for k, v in info.items() if k not in properties.options}


def check_median_size(median_size: int | None) -> None:
    """
    Raise InputError unless the size of a median filter
    (see ModelCube.median_size) is an odd number of pixels (a window
    centred on each pixel), or None.
    """
    if median_size is not None and median_size % 2 != 1:
        raise InputError(
            f"must be an odd number of pixels; it is {median_size}",
            ['median_size'])


def warn_unsmoothed_weights(
        smooth_weights: bool, instrument: Instrument
) -> None:
    """
    Warn if the weights are to be smoothed, but the instrument has no
    PSF or LSF to smooth them with.
    """
    if (smooth_weights and instrument.psf() is None
            and instrument.lsf() is None):
        warn(
            "smooth_weights is true, but the instrument has no PSF or LSF "
            "to smooth the weights with")
