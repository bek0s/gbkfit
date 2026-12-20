"""
Descriptions of FITS files of data from their headers alone
(see describe_fits): what each HDU holds, and what reading it refuses
or needs stated, so that the user can say what each holds before it is
read.
"""

import dataclasses
from collections.abc import Collection, Sequence

import astropy.io.fits
import astropy.units

import gbkfit.units
from gbkfit.config import ConfigProblem, InputError
from gbkfit.grid import Coords, Medium
from .arrays import ErrorKind
from .beams import Beam, header_beam
from .coords import coords_from_header
from .formats.fits import open_fits
from .headers import (
    data_unit, header_ctype, header_shape, header_unit, ignoring_wcs_fixes,
    parse_wcs)
from .orientation import model_axis_order, model_header
from .spectral import (
    SpectralReading, header_spectral_axis, missing_unit, spectral_quantity,
    velocity_is_ambiguous)
from .statements import blocks_reading, statement_errors


__all__ = [
    'HDUDescription',
    'describe_fits'
]


# The keywords of headers that state the noise of the values
# (see HDUDescription.rms), in order
_RMS_KEYS = ('RMS', 'NOISE')

# What an HDU of errors holds, as its header states it in the classes
# of HDUs of ESO's science data products, which others write too
# (e.g. MUSE, and MaNGA): HDUCLAS2 = 'ERROR', and HDUCLAS3 one of these
# (see HDUDescription.error_kind)
_ERROR_CLASSES = dict(
    RMSE='sigma',
    MSE='variance',
    INVMSE='inverse_variance')


@dataclasses.dataclass(frozen=True)
class HDUDescription:
    """
    What an HDU of a FITS file holds (see describe_fits).

    Attributes
    ----------
    index : int
        Its index in the file.
    name : str
        Its name (EXTNAME; 'PRIMARY' for the first).
    shape : tuple of int
        The number of pixels along each axis, in the order of the axes
        of the model (longitude, latitude, the other axes, then the
        spectral axis; see model_header), or in that of the file if its
        world coordinates are invalid; with its axes of length 1, which
        reading leaves out.
    axes : tuple of str
        The type of each axis (CTYPE, e.g. 'RA---SIN' or 'FREQ'; '' if
        none), in the order of shape.
    axis_units : tuple of str
        The unit of each axis as the header writes it (CUNIT, e.g. 'deg'
        or 'KMS', which is not one; '' if none), in the order of shape.
    unit : str or None
        The unit of its values: as given (see describe_fits), or else as
        the header writes it (BUNIT).
    beam : Beam or None
        Its beam (see header_beam).
    coords : Coords or None
        The world coordinates of its data in the model (see read_data);
        None if they cannot be read, or not without what is not stated
        (e.g. the convention of ambiguous velocities, or a missing
        CRPIXn).
    spectral_quantity : str or None
        What the values of its spectral axis are, as read
        (see spectral_quantity): 'wavelength', 'frequency' or
        'velocity'; None if it has no spectral axis that can be read.
    spectral_medium : Medium or None
        The medium of the wavelengths of its spectral axis, as its type
        says (None for the others).
    sky_step : tuple of float or None
        The size of its pixels on the sky (arcsec; x, then y), as coords
        gives it, also while its spectral axis cannot be read
        (e.g. velocities of no convention); None if the axes on the sky
        cannot be read.
    rms : float or None
        The noise of its values that the header states (keyword RMS or
        NOISE, in the unit of the values; e.g. that of the cubes of
        LVHIS), if any.
    ambiguous_velocity : bool
        Whether the header leaves it open whether the velocities of its
        spectral axis are radio or optical (an axis of the AIPS
        convention, e.g. VELO-LSR, without VELREF): their convention
        must be stated to read it (until then, a problem).
    problems : tuple of ConfigProblem
        What reading it refuses (errors) or reads as FITS says, but may
        not be meant (warnings: e.g. a spectral axis without a unit,
        read in SI units), each at the path of what fixes it when stated
        (e.g. ['spectral', 'unit'], see SpectralReading; [] if none),
        with its message (without the name of the file): of every check
        that does not wait for another together; of those that wait
        (e.g. the rest of an axis of frequencies, for the convention of
        its velocities), when it is stated.
    error_kind : ErrorKind or None
        What its values are, as errors, if its header states it
        (HDUCLAS2 = 'ERROR', and HDUCLAS3 'RMSE', 'MSE' or 'INVMSE'):
        'sigma' (standard deviations), 'variance' or 'inverse_variance'
        (see read_arrays); None if it does not.
    """
    index: int
    name: str
    shape: tuple[int, ...]
    axes: tuple[str, ...]
    axis_units: tuple[str, ...]
    unit: str | None
    beam: Beam | None
    coords: Coords | None
    spectral_quantity: str | None
    spectral_medium: Medium | None
    sky_step: tuple[float, float] | None
    rms: float | None
    ambiguous_velocity: bool
    problems: tuple[ConfigProblem, ...]
    error_kind: ErrorKind | None = None


def describe_fits(
        filename: str,
        *,
        spectral: SpectralReading = SpectralReading(),
        unit: str | None = None,
        stated: Collection[str] = ()
) -> list[HDUDescription]:
    """
    Describe the HDUs of a FITS file that hold an array (e.g. data,
    their errors and their mask), from their headers alone: their arrays
    are not read.

    Parameters
    ----------
    filename : str
        The name of the file.
    spectral : SpectralReading, optional
        How their spectral axes are read where the headers do not say,
        as read_data reads them (e.g. a rest, which turns axes of
        wavelengths or frequencies into velocities).
    unit : str, optional
        The unit of the values, which replaces that of the headers
        (BUNIT; see data_unit).
    stated : Collection of str, optional
        The names of the steps and references stated instead of those
        of the headers, which they need not have (see reference_errors;
        e.g. 'step', 'rpix' or 'spectral.rval').

    Returns
    -------
    list of HDUDescription
        The description of each HDU with an array, in the order of the
        file.

    Raises
    ------
    OSError
        If the file cannot be read as a FITS file.
    """
    # The file is read once: its headers are described as they are
    # read, each of its HDUs then in memory; a compressed file is read
    # from its start each time it is opened
    with open_fits(filename) as hdus:
        headers = [
            (index, hdu.name, hdu.header.copy())
            for index, hdu in enumerate(hdus)
            if hdu.is_image and hdu.header.get('NAXIS', 0) > 0]
        beams = 'BEAMS' in hdus
    return [
        _describe(filename, *header, spectral, unit, stated, beams)
        for header in headers]


def _describe(
        filename: str,
        index: int,
        name: str,
        header: astropy.io.fits.Header,
        spectral: SpectralReading,
        unit: str | None,
        stated: Collection[str],
        beams: bool
) -> HDUDescription:
    """
    Return the description of an HDU of a FITS file with an array, from
    its header (and the table of the beams of the file, if it has one:
    beams): its world coordinates as read_data reads them, of what is
    stated of its spectral axis (spectral), and its unit and beam as
    data_unit and header_beam do.

    Its problems are those of every check that does not wait for another
    (see statement_errors): each check waits only for what it needs. The
    world coordinates wait for what they need stated
    (see blocks_reading); those of the axes but the spectral one
    (e.g. of the sky) are read without what it needs too
    (see _sky_coords).
    """
    problems: list[ConfigProblem] = []

    def problem(
            error: ValueError | str,
            path: Sequence[str] | None = None,
            severity: str = 'error'
    ) -> None:
        # A message, or that of an error at its path unless one is
        # given; of this file, unnamed; once
        if not isinstance(error, str):
            if path is None:
                path = getattr(error, 'config_path', [])
            error = getattr(error, 'message', str(error))
        found = ConfigProblem(
            severity, list(path or []), error.removeprefix(f"{filename}: "))
        if found not in problems:
            problems.append(found)

    order = _model_order(filename, header)
    file_shape = header_shape(header)
    # World axes beyond those of the array are of length 1,
    # see model_header
    sizes = file_shape[::-1]
    sizes += (1,) * (len(order) - len(sizes))
    shape = tuple(sizes[axis] for axis in order)
    axes = tuple(
        header_ctype(header, axis + 1) for axis in order)
    axis_units = tuple(
        str(header.get(f'CUNIT{axis + 1}', '')).strip() for axis in order)
    errors = statement_errors(
        filename, header, file_shape, spectral=spectral, unit=unit,
        stated=stated)
    for error in errors:
        problem(error)
    coords = None
    if not any(map(blocks_reading, errors)):
        try:
            model, _ = model_header(
                filename, header, file_shape, spectral)
            coords = coords_from_header(
                filename, model, rest=spectral.rest,
                medium=spectral.medium)
        except ValueError as e:
            problem(e)
    sky_step = None
    if coords is not None:
        sky_step = coords.step[:2]
    # Of coordinates unread, those of the axes but the spectral one
    elif not any(blocks_reading(error, sky=True) for error in errors):
        try:
            sky_step = _sky_coords(filename, header, file_shape).step[:2]
        except ValueError as e:
            problem(e)
    if spectral.unit is None:
        try:
            missing = missing_unit(
                filename, header, file_shape, spectral.kind)
        except ValueError:
            # Of a type not given: a problem of the coordinates
            missing = None
        if missing is not None:
            problem(
                f"CUNIT{missing[0]} missing", ['spectral', 'unit'], 'warning')
    beam = None
    try:
        beam = header_beam(header, filename if beams else None)
    except ValueError as e:
        problem(e, ['beam'])
    try:
        values_unit = data_unit(filename, header, unit)
    except InputError:
        # A problem of the statements
        values_unit = None
    if values_unit is not None and beam is None and _per_beam(values_unit):
        said = (
            f"unit {unit}" if unit is not None
            else f"BUNIT {header_unit(header)}")
        problem(f"BMAJ, BMIN missing ({said})", ['beam'])
    rms = next(
        (float(header[key]) for key in _RMS_KEYS
         if isinstance(header.get(key), (int, float))
         and not isinstance(header.get(key), bool)), None)
    quantity, medium = spectral_quantity(
        filename, header, file_shape, spectral.kind) or (None, None)
    error_kind = None
    if str(header.get('HDUCLAS2', '')).strip().upper() == 'ERROR':
        error_kind = _ERROR_CLASSES.get(
            str(header.get('HDUCLAS3', '')).strip().upper())
    return HDUDescription(
        index=index, name=name, shape=shape, axes=axes,
        axis_units=axis_units,
        unit=unit if unit is not None else header_unit(header),
        beam=beam, coords=coords, spectral_quantity=quantity,
        spectral_medium=medium, sky_step=sky_step, rms=rms,
        ambiguous_velocity=velocity_is_ambiguous(header),
        problems=tuple(problems), error_kind=error_kind)


def _per_beam(unit: gbkfit.units.AnyUnit) -> bool:
    """
    Check whether a unit is of light per beam: not, if it is of no
    light (e.g. arcsec, of an array of coordinates, as MaNGA has).
    """
    try:
        return gbkfit.units.spatial_unit(unit) == astropy.units.beam
    except ValueError:
        return False


def _sky_coords(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...]
) -> Coords:
    """
    Return the world coordinates of a header (of an array of the given
    shape, numpy order) with its spectral axis, if any, read as a linear
    axis of no unit (LINEAR), which needs nothing stated: so that what
    the spectral axis needs hides neither the problems of the others
    (e.g. of the sky) nor the size of their pixels.

    Raises
    ------
    ValueError
        If the coordinates cannot be read.
    """
    axis = header_spectral_axis(header, shape)
    if axis is not None:
        header = header.copy()
        header[f'CTYPE{axis + 1}'] = 'LINEAR'
        header.remove(f'CUNIT{axis + 1}', ignore_missing=True)
    model, _ = model_header(source, header, shape)
    return coords_from_header(source, model)


def _model_order(
        source: str, header: astropy.io.fits.Header
) -> tuple[int, ...]:
    """
    Return the axes of the header in the order of the model
    (see model_axis_order), or in their own if its world coordinates are
    invalid (a problem reported with the coordinates).
    """
    try:
        # The fixes of astropy are reported with the coordinates
        with ignoring_wcs_fixes():
            return model_axis_order(parse_wcs(source, header))
    except ValueError:
        return tuple(range(len(header_shape(header))))
