"""
What is stated of the headers of files instead of what they say or
leave out (see statement_errors): of their spectral axis, its type,
unit and the convention of its velocities, and its rest and medium
(see SpectralReading); the steps and references of their axes; and the
unit of their values.
"""

from collections.abc import Collection

import astropy.io.fits

from gbkfit.config import InputError
from gbkfit.grid import make_rest
from .headers import data_unit
from .references import reference_errors
from .spectral import SpectralReading, given_medium, spectral_errors


__all__ = []


# The options of the steps and references of the axes on the sky
# (see blocks_reading)
_SKY_OPTIONS = (['step'], ['rpix'], ['rval'])


def statement_errors(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        *,
        spectral: SpectralReading = SpectralReading(),
        unit: str | None = None,
        stated: Collection[str] = ()
) -> list[InputError]:
    """
    Return the errors of what a header (of an array of the given shape,
    numpy order) needs stated, or of what is stated of it that is not
    valid, each at the path of what fixes it when stated: together, of
    each check that does not depend on another (see describe_fits). They
    are those of its world coordinates (see coordinate_errors), and of
    the unit of its values (see unit_errors).

    Parameters
    ----------
    source : str
        The file of the header, for messages.
    header : Header
        The header.
    shape : tuple of int
        The shape of the array (numpy order).
    spectral : SpectralReading, optional
        What is stated of its spectral axis.
    unit : str, optional
        The unit of its values (see data_unit).
    stated : Collection of str, optional
        The names of the steps and references stated instead of those
        of the header (see reference_errors).

    Returns
    -------
    list of InputError
        The errors.
    """
    return coordinate_errors(
        source, header, shape, spectral=spectral,
        stated=stated) + unit_errors(source, header, unit)


def coordinate_errors(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        *,
        spectral: SpectralReading = SpectralReading(),
        stated: Collection[str] = ()
) -> list[InputError]:
    """
    Return the errors of what the world coordinates of a header need
    stated, or of what is stated of them that is not valid
    (see statement_errors):

    - Its spectral axis: its type, its unit and the convention of its
      velocities, where its header does not say them
      (see spectral_errors); and the rest and the medium given, if they
      are not ones.
    - The steps and references of its axes that it leaves out
      (see reference_errors), but those stated (stated: their names,
      e.g. 'step' or 'spectral.rval').
    """
    errors = spectral_errors(
        source, header, shape, spectral.kind, spectral.convention,
        spectral.unit)
    try:
        make_rest(spectral.rest)
    except ValueError:
        errors.append(InputError(
            f"rest {spectral.rest!r} invalid", ['spectral', 'rest']))
    try:
        given_medium(spectral.medium)
    except InputError as e:
        errors.append(e)
    return errors + reference_errors(source, header, shape, stated)


def unit_errors(
        source: str,
        header: astropy.io.fits.Header,
        unit: str | None = None
) -> list[InputError]:
    """
    Return the error of the unit of the values of a header, if any
    (see data_unit): of the one given, or else of BUNIT.
    """
    try:
        data_unit(source, header, unit)
    except InputError as e:
        return [e]
    return []


def blocks_reading(error: InputError, sky: bool = False) -> bool:
    """
    Return whether an error of statement_errors leaves the world
    coordinates of its header unread (they would be read of what FITS
    takes for what is missing, or not at all): all but that of the unit
    of its values; of those of the axes on the sky alone (sky,
    see describe_fits), those of their steps and references.

    Parameters
    ----------
    error : InputError
        The error.
    sky : bool, optional
        Whether only the axes on the sky are read.

    Returns
    -------
    bool
        Whether it leaves the world coordinates unread.
    """
    if sky:
        return error.config_path in _SKY_OPTIONS
    return error.config_path != ['unit']
