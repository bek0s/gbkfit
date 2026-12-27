"""
The formats of files of data. Each reads the arrays of its files, and
states what a file says of an array as a FITS header: its world
coordinates, unit and beam in the keywords of FITS, whatever the format
(see headers). gbkfit.io reads all formats alike through read_image,
read_header and read_channel_beams; it writes FITS files only
(see fits.write_image).

A format is a module with the functions read_image, read_header and
read_channel_beams (see fits and asdf). Another one is an entry of
gbkfit.config.DATA_FORMATS, a module of its own and an entry of
_MODULES.
"""

import importlib
from types import ModuleType

import astropy.io.fits
import astropy.table
import numpy as np

from gbkfit.config import DataFile, data_format, split_data_file
from ..headers import plane_header
from . import fits
from .fits import open_fits, write_image


__all__ = [
    'open_fits',
    'read_header',
    'read_image',
    'write_image'
]


# The modules of the formats other than FITS, by the names of the
# formats (see gbkfit.config.DATA_FORMATS), each imported when a file
# of it is read: their libraries are slow to import
_MODULES = dict(
    ASDF='asdf')


def read_image(file: DataFile) -> tuple[np.ndarray, astropy.io.fits.Header]:
    """
    Read the array of a file as the file stores it, and the FITS header
    of what the file states of it (see DataFile: by default, of a FITS
    file, its first HDU with an image; of an array of several images,
    the one that the file names, if it does).

    Parameters
    ----------
    file : DataFile
        The file.

    Returns
    -------
    np.ndarray
        The array.
    Header
        Its header.

    Raises
    ------
    OSError
        If the file cannot be read (e.g. it is missing).
    ValueError
        If the file has no such array (e.g. no such HDU, or one that is
        not an image), or the array no such image.
    """
    filename, key, plane = split_data_file(file)
    values, header = _format(filename).read_image(filename, key)
    if plane is None:
        return values, header
    header = plane_header(filename, header, plane)
    return values[plane], header


def read_header(file: DataFile) -> astropy.io.fits.Header:
    """
    Read the FITS header of what a file states of its array
    (see read_image), without the array where the format can.

    Parameters
    ----------
    file : DataFile
        The file.

    Returns
    -------
    Header
        The header.

    Raises
    ------
    OSError
        If the file cannot be read (e.g. it is missing).
    ValueError
        If the file has no such array (see read_image).
    """
    filename, key, plane = split_data_file(file)
    header = _format(filename).read_header(filename, key)
    return header if plane is None else plane_header(filename, header, plane)


def read_channel_beams(
        filename: str, header: astropy.io.fits.Header
) -> astropy.table.QTable | None:
    """
    Return the beams of the channels of a cube of a file, of the given
    header, if the file has a table of them (e.g. the table BEAMS of a
    cube of CASA, see casa_beam_table).
    """
    return _format(filename).read_channel_beams(filename, header)


def _format(filename: str) -> ModuleType:
    """Return the module of the format of a file."""
    name = _MODULES.get(data_format(filename).name)
    return fits if name is None else importlib.import_module(
        f'.{name}', __name__)
