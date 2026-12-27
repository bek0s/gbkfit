"""
The spectral axes of FITS headers: their types and the conventions of
their velocities (FITS WCS Paper III, and those of AIPS and MIRIAD),
their rests and the medium of their wavelengths, and their reading as
velocities of a rest. An axis whose type does not say what its values
are, one FITS does not define or none, is read as the type given
(see unstated_spectral_axis).

A rest wavelength is in the medium of the wavelengths of its axis, as
the model takes it (see VelocityConvention), and in vacuum in headers
(RESTWAV, as FITS defines it, whatever the medium of the axis): it is
turned from the one to the other where headers are read and written
(see _set_rest and _rest_in_medium).
"""

import dataclasses
from typing import Literal

import astropy.io.fits
import astropy.units as u
import astropy.wcs
import numpy as np

import gbkfit.units
from gbkfit.config import ConfigProblem, InputError, warn
from gbkfit.constants import C_KMS
from gbkfit.grid import (
    Coords, DopplerConvention, Medium, Rest, RestFrame, SpectralCoords,
    SpectralKind, VelocityConvention, air_refractive_index,
    light_speed_problem, make_convention, make_medium, make_rest,
    rest_frequency, spectral_unit, vacuum_wavelength)
from .headers import (
    CELESTIAL_PREFIXES, REST_KEYWORDS, TYPES_OF_A_REST, has_wcs,
    header_ctype, header_naxis, header_shape, ignoring_wcs_fixes, kept_axis,
    parse_wcs, plane_names)


__all__ = [
    'AIPS_CONVENTIONS',
    'SpectralReading',
    'log_velocity_axis',
    'spectral_points',
    'spectral_quantity',
    'unstated_spectral_axis'
]


# The spectral axis types that are velocities (FITS WCS Paper III)
_VELOCITY_TYPES = ('VRAD', 'VOPT', 'VELO')

# The conventions of the velocities of each type of spectral axis, and
# the types of the conventions (as written; log velocities are written
# as logarithmic wavelengths, or without a rest wavelength as a linear
# axis of the type VLOG, which FITS does not define)
_CONVENTIONS_OF_TYPES = dict(
    VRAD=DopplerConvention.RADIO,
    VOPT=DopplerConvention.OPTICAL,
    VELO=DopplerConvention.RELATIVISTIC,
    VLOG=DopplerConvention.LOG)
_TYPES_OF_CONVENTIONS = {
    convention: type_ for type_, convention in _CONVENTIONS_OF_TYPES.items()}

# The types of spectral axes of logarithmic wavelengths (FITS WCS Paper
# III) by the medium of their wavelengths, and the medium of each
_LOG_TYPES = {
    Medium.VACUUM: 'WAVE-LOG',
    Medium.AIR: 'AWAV-LOG'}
_MEDIUMS_OF_LOG_TYPES = {type_: medium for medium, type_ in _LOG_TYPES.items()}

# The medium of the wavelengths of the types of axes of wavelengths
# (see _type_medium)
_MEDIUMS_OF_TYPES = dict(
    WAVE=Medium.VACUUM,
    AWAV=Medium.AIR)

# The values of the header keyword AIRORVAC of each medium of
# wavelengths, as make_medium names them, and the medium of each
_HEADER_MEDIUMS = {
    Medium.VACUUM: 'vac',
    Medium.AIR: 'air'}
_MEDIUMS_OF_HEADER = {
    value: medium for medium, value in _HEADER_MEDIUMS.items()}

# The type (CTYPE) of the spectral axis of each kind (FITS 4.0, Table
# 25, and WCS Paper III)
_TYPES_OF_KINDS = {
    SpectralKind.WAVELENGTH: 'WAVE',
    SpectralKind.AIR_WAVELENGTH: 'AWAV',
    SpectralKind.LOG_WAVELENGTH: 'WAVE-LOG',
    SpectralKind.LOG_AIR_WAVELENGTH: 'AWAV-LOG',
    SpectralKind.FREQUENCY: 'FREQ',
    SpectralKind.RADIO_VELOCITY: 'VRAD',
    SpectralKind.OPTICAL_VELOCITY: 'VOPT'}

# The value of SPECSYS of each rest frame (FITS WCS Paper III), and the
# rest frame of each
_SPECSYS_OF_FRAMES = {
    RestFrame.TOPOCENTRIC: 'TOPOCENT',
    RestFrame.GEOCENTRIC: 'GEOCENTR',
    RestFrame.BARYCENTRIC: 'BARYCENT',
    RestFrame.HELIOCENTRIC: 'HELIOCEN',
    RestFrame.LSRK: 'LSRK',
    RestFrame.LSRD: 'LSRD',
    RestFrame.GALACTOCENTRIC: 'GALACTOC',
    RestFrame.LOCAL_GROUP: 'LOCALGRP',
    RestFrame.CMB_DIPOLE: 'CMBDIPOL',
    RestFrame.SOURCE: 'SOURCE'}
_FRAMES_OF_SPECSYS = {
    value: frame for frame, value in _SPECSYS_OF_FRAMES.items()}

# The frames of the velocity axes of the AIPS convention (VELO-LSR, ...)
# and their codes in VELREF, which adds 256 for radio velocities
_AIPS_FRAMES = dict(
    LSR=1,
    HEL=2,
    OBS=3)

# The conventions that the velocities of an AIPS axis without VELREF can
# be of (see _with_velocity_convention)
AIPS_CONVENTIONS = (DopplerConvention.RADIO, DopplerConvention.OPTICAL)

_KM_S = u.km / u.s

# The units of spectral axes: of wavelengths, frequencies and velocities
SPECTRAL_UNITS = (u.m, u.Hz, _KM_S)

# The quantities of the values of the spectral axes that FITS defines
# (FITS 4.0, Table 25) whose values have a unit, by the first four
# letters of their types (CTYPE); and the types of axes that are not
# spectral, of positions or of polarisations, which FITS does not define
# as spectral either
_QUANTITIES_OF_TYPES = dict(
    FREQ='frequency',
    WAVE='wavelength',
    AWAV='wavelength',
    VRAD='velocity',
    VOPT='velocity',
    VELO='velocity',
    FELO='velocity')
_OTHER_TYPES = ('LINEAR', 'OFFSET', 'STOKES', 'VLOG')

# The units FITS reads the values of a spectral axis of each kind in,
# without a unit (SI; FITS WCS Paper III, Table 1), and those of each
_SI_UNITS = dict(
    velocity='m/s',
    wavelength='m',
    frequency='Hz')
_QUANTITY_UNITS = dict(
    velocity=u.m / u.s,
    wavelength=u.m,
    frequency=u.Hz)


@dataclasses.dataclass(frozen=True)
class SpectralReading:
    """
    How the spectral axis of a header is read where the header does not
    say (see model_header): what is given of it instead.

    Attributes
    ----------
    rest : str or Quantity, optional
        The rest of the spectral axis (see make_rest), which turns an
        axis of wavelengths or frequencies into velocities.
    convention : DopplerConvention, optional
        The convention of velocities that the header leaves ambiguous,
        'radio' or 'optical': of an axis of the AIPS convention
        (e.g. VELO-LSR) without VELREF, which AIPS and astropy read as
        optical, but MIRIAD writes radio.
    kind : SpectralKind, optional
        What the values of an axis are whose type does not say, one FITS
        does not define or none (see unstated_spectral_axis).
    unit : str, optional
        The unit of an axis whose header gives none or one that is not
        valid.
    medium : Medium, optional
        The medium of the wavelengths of an axis of optical velocities
        and of their rest, if AIRORVAC does not state it: 'vacuum' (by
        default) or 'air'.
    """
    rest: Rest = None
    convention: DopplerConvention | None = None
    kind: SpectralKind | None = None
    unit: str | None = None
    medium: Medium | None = None


def unstated_spectral_axis(
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None = None
) -> tuple[int, str | None] | None:
    """
    Return the spectral axis of a header whose type (CTYPE) does not say
    what its values are, and that type: one of a type FITS does not
    define (e.g. 2 and 'WAVELENGTH', in Angstrom, as CALIFA writes the
    spectral axis of its cubes), or one of none (e.g. 2 and None: CTYPE3
    left out); None if no axis is one. Such an axis is read as the kind
    given (see SpectralReading), and refused without one.

    FITS defines the spectral types (FITS 4.0, Table 25); any other is a
    name alone (e.g. 'WAVELENGTH' says neither air or vacuum, nor linear
    or logarithmic), and an axis of none is "a linear, undefined axis"
    (FITS 4.0, Sect. 8.2): astropy and wcslib read both as axes of no
    kind, whose values the model would take as velocities in km/s.

    - An axis of a type FITS does not define is spectral if its unit is
      one of a spectral axis (of wavelengths, frequencies or
      velocities), or, of a header with no spectral axis of a type FITS
      defines, if it has no unit or one that is not valid (as 'VELOCITY'
      with no unit). Others are positions, as they are read (e.g. LINEAR
      or OFFSET, of positions along a slit, in angles or of no unit),
      and VLOG is GBKFIT's own (its log velocities without a rest,
      see _CONVENTIONS_OF_TYPES).
    - An axis of no type is spectral if it is the only one of the array,
      the header gives its others theirs, and none of them is spectral
      (e.g. the third axis of a cube of RA and Dec); an array none of
      whose axes has a type (e.g. of a simulation, of pixels alone) is
      read as it is.

    Axes of length 1 of an array of the given shape (numpy order), or
    beyond its axes, which reading leaves out, are not looked at.

    Parameters
    ----------
    header : Header
        The header.
    shape : tuple of int, optional
        The shape of its array (numpy order).

    Returns
    -------
    tuple of int and str or None, or None
        The axis (FITS order, from 0) and its type (None: it has none).
    """
    if not has_wcs(header):
        return None
    # The axes of the sky are known by their types alone: a header whose
    # others have none (e.g. of a map) needs no world coordinates, which
    # are slow to read (a file may have tens of maps)
    types = {
        axis: header_ctype(header, axis + 1).upper()
        for axis in range(header_naxis(header))
        if shape is None or kept_axis(shape, axis)}
    others = [
        axis for axis, ctype in types.items()
        if not ctype.startswith(CELESTIAL_PREFIXES)]
    if not any(types[axis] for axis in others):
        return (
            (others[0], None) if len(others) == 1 and len(types) > 1
            else None)
    try:
        with ignoring_wcs_fixes():
            wcs = astropy.wcs.WCS(header)
    except ValueError:
        # The errors of astropy's WCS: the world coordinates are
        # reported as invalid where they are read, see parse_wcs
        return None
    typed, untyped, unknown = [], [], []
    for axis in range(wcs.naxis):
        if shape is not None and not kept_axis(shape, axis):
            continue
        ctype = str(wcs.wcs.ctype[axis]).strip()
        if not ctype:
            untyped.append(axis)
            continue
        typed.append(axis)
        if (wcs.wcs.axis_types[axis] != 0 or ctype in _CONVENTIONS_OF_TYPES
                or ctype.upper() in _OTHER_TYPES):
            continue
        unit = _axis_unit(header, axis)
        if unit is None:
            unknown.append((axis, ctype))
        elif any(unit.is_equivalent(of) for of in SPECTRAL_UNITS):
            return axis, ctype
    # A spectral axis of a type FITS defines, of a length above 1
    if wcs.wcs.spec in typed:
        return None
    if unknown:
        return unknown[0]
    if len(untyped) == 1 and typed:
        return untyped[0], None
    return None


def header_spectral_axis(
        header: astropy.io.fits.Header, shape: tuple[int, ...]
) -> int | None:
    """
    Return the spectral axis of a header (FITS order, from 0): of its
    type, or of a type FITS does not define, or of none
    (see unstated_spectral_axis); None if it has none.
    """
    axis = _spectral_axis_index(header, shape)
    if axis is None:
        found = unstated_spectral_axis(header, shape)
        axis = None if found is None else found[0]
    return axis


def spectral_quantity(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        kind: SpectralKind | None = None
) -> tuple[str, Medium | None] | None:
    """
    Return what the values of the spectral axis of a header (of an array
    of the given shape, numpy order) are, as they are read: by its type,
    or by the kind given if its type does not say
    (see unstated_spectral_axis).

    Parameters
    ----------
    source : str
        The name of the file of the header, for messages.
    header : Header
        The header.
    shape : tuple of int
        The shape of its array (numpy order).
    kind : SpectralKind, optional
        The kind of an axis whose type does not say.

    Returns
    -------
    tuple of str and Medium or None, or None
        The quantity of its values ('wavelength', 'frequency' or
        'velocity') and the medium of its wavelengths (None for the
        others); None if it has no spectral axis, or one that cannot be
        read as one (e.g. of a type FITS does not define, without a
        kind).
    """
    try:
        header = _with_spectral_kind(source, header, shape, kind)
    except InputError:
        return None
    axis = _spectral_axis_index(header, shape)
    if axis is None:
        return None
    ctype = header_ctype(header, axis + 1)
    quantity = _QUANTITIES_OF_TYPES.get(ctype[:4])
    return None if quantity is None else (quantity, _type_medium(ctype))


def warn_of_missing_unit(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None,
        kind: SpectralKind | None,
        unit: str | None
) -> None:
    """
    Warn if the spectral axis of a header (of the type given, if its own
    does not say; see _spectral_axis_index) has no unit (CUNIT) and none
    is given: FITS reads its values in SI units (e.g. m/s), which may
    not be those they were written in. The header is that of the file
    (once read, its world coordinates have the SI unit written in).
    """
    found = (
        None if unit is not None
        else missing_unit(source, header, shape, kind))
    if found is not None:
        n, si = found
        warn(f"{source}: CUNIT{n} missing: read in {si} (FITS default)")


def missing_unit(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None,
        kind: SpectralKind | None
) -> tuple[int, str] | None:
    """
    Return the spectral axis (FITS order, from 1) of a header (of the
    type given, if its own does not say; see _spectral_axis_index) that
    has no unit (CUNIT), and the unit FITS reads it in (SI); None if it
    has one, or there is no such axis.
    """
    header = _with_spectral_kind(source, header, shape, kind)
    axis = _spectral_axis_index(header, shape)
    if axis is None or str(header.get(f'CUNIT{axis + 1}', '')).strip():
        return None
    quantity = _QUANTITIES_OF_TYPES.get(
        header_ctype(header, axis + 1).upper()[:4])
    return axis + 1, _SI_UNITS[quantity] if quantity else 'SI units'


def faster_than_light(
        source: str,
        header: astropy.io.fits.Header,
        model: astropy.io.fits.Header,
        kind: SpectralKind | None
) -> ConfigProblem | None:
    """
    Return the problem of a spectral axis of velocities that reach the
    speed of light, at the option of its unit (see light_speed_problem);
    None if they do not, or it is not an axis of velocities.

    Those of an axis of wavelengths or frequencies are not looked at:
    they are of the rest, not of a unit, and the optical velocities of a
    line of a distant galaxy, from its rest at redshift 0, are that
    large.

    Parameters
    ----------
    source : str
        The name of the file of the header, for messages.
    header : Header
        The header of the file.
    model : Header
        The same in the orientation of the model (see model_header).
    kind : SpectralKind, optional
        The kind of an axis whose type does not say.
    """
    quantity = spectral_quantity(source, header, header_shape(header), kind)
    if quantity is None or quantity[0] != 'velocity':
        return None
    wcs = parse_wcs(source, model)
    if wcs.wcs.spec < 0:
        return None
    channels = model.get(f'NAXIS{wcs.wcs.spec + 1}', 1)
    velocities = spectral_points(wcs, channels).to_value(_KM_S)
    convention = _CONVENTIONS_OF_TYPES[wcs.wcs.ctype[wcs.wcs.spec][:4]]
    found = light_speed_problem(
        velocities, VelocityConvention(convention=convention))
    if found is None:
        return None
    severity, message = found
    return ConfigProblem(severity, ['spectral', 'unit'], message)


def spectral_values(
        source: str,
        header: astropy.io.fits.Header,
        kind: SpectralKind | None
) -> tuple[float, float] | None:
    """
    Return the first and the last value of the spectral axis of a header
    (of the type given, if its own does not say), as the header writes
    them: numbers in its unit, or of no unit if it has none. None if
    there is no such axis, or it cannot be read.
    """
    shape = header_shape(header)
    try:
        header = _with_spectral_kind(source, header, shape, kind)
        axis = _spectral_axis_index(header, shape)
        if axis is None:
            return None
        # Read without a unit, the values are the numbers written
        header = header.copy()
        header.remove(f'CUNIT{axis + 1}', ignore_missing=True)
        with ignoring_wcs_fixes():
            points = spectral_points(
                parse_wcs(source, header), header[f'NAXIS{axis + 1}'])
    except ValueError:
        return None
    return None if points is None else (
        float(points.value[0]), float(points.value[-1]))


def spectral_points(wcs: astropy.wcs.WCS, n: int) -> u.Quantity | None:
    """
    Return the points of the first n pixels of the spectral axis of
    world coordinates (e.g. of parse_wcs), in the unit of the axis.

    Parameters
    ----------
    wcs : WCS
        The world coordinates.
    n : int
        The number of pixels.

    Returns
    -------
    Quantity or None
        The points, or None if there is no spectral axis.
    """
    if wcs.wcs.spec < 0:
        return None
    spectral = wcs.sub([wcs.wcs.spec + 1])
    return u.Quantity(
        spectral.pixel_to_world_values(np.arange(n)), spectral.wcs.cunit[0])


def velocity_is_ambiguous(header: astropy.io.fits.Header) -> bool:
    """
    Check whether the velocities of the spectral axis of a header may
    be radio or optical: an axis of the AIPS convention (VELO-LSR,
    VELO-HEL or VELO-OBS) without the keyword VELREF that states which
    (see _with_velocity_convention).

    Parameters
    ----------
    header : Header
        The header.

    Returns
    -------
    bool
        Whether its velocities may be radio or optical.
    """
    return _aips_frame(header) is not None and 'VELREF' not in header


def stated_header(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        kind: SpectralKind | None,
        convention: DopplerConvention | None,
        spectral_unit: str | None = None,
        *,
        unstated: Literal['refuse', 'keep'] = 'refuse'
) -> astropy.io.fits.Header:
    """
    Return a header (of an array of the given shape, numpy order) whose
    spectral axis states what its values are: of the type given, if its
    own does not say (see _with_spectral_kind), then in the unit given,
    if any (see _with_spectral_unit), and of the convention of
    velocities given, if the header leaves it ambiguous
    (see _with_velocity_convention); with a warning if AIRORVAC
    contradicts its type (see _check_header_medium). A type or a
    convention that the header needs and is not given is refused; or, of
    a header to look at (unstated 'keep'), what is given alone is
    stated, and the rest left as the header has it, as is a header
    without a spectral axis (e.g. of the errors of a cube, without world
    coordinates).
    """
    if unstated == 'keep':
        if kind is not None:
            header = _with_spectral_kind(
                source, header, shape, kind)
        if _spectral_axis_index(header, shape) is None:
            return header
        header = _with_spectral_unit(source, header, shape, spectral_unit)
        # A type or a unit given must fit the axis, as of data
        if kind is not None or spectral_unit is not None:
            _check_spectral_unit(source, header, shape)
        if convention is not None:
            header = _with_velocity_convention(source, header, convention)
        return header
    header = _with_spectral_kind(source, header, shape, kind)
    header = _with_spectral_unit(source, header, shape, spectral_unit)
    _check_spectral_unit(source, header, shape)
    _check_header_medium(source, header)
    return _with_velocity_convention(source, header, convention)


def spectral_errors(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...],
        kind: SpectralKind | None,
        convention: DopplerConvention | None,
        spectral_unit: str | None
) -> list[InputError]:
    """
    Return the errors of what the spectral axis of a header needs stated
    (see stated_header), each as it raises it, of those that do not
    depend on one another: its type; its unit (of the type, once it has
    one); and the convention of its velocities.
    """
    errors = []
    try:
        typed = _with_spectral_kind(source, header, shape, kind)
    except ValueError as e:
        errors.append(e)
    else:
        try:
            united = _with_spectral_unit(source, typed, shape, spectral_unit)
            _check_spectral_unit(source, united, shape)
        except ValueError as e:
            errors.append(e)
    try:
        _with_velocity_convention(source, header, convention)
    except ValueError as e:
        errors.append(e)
    return errors


def axis_of_rest(
        source: str,
        header: astropy.io.fits.Header,
        wcs: astropy.wcs.WCS,
        shape: tuple[int, ...],
        rest: Rest,
        medium: str | None
) -> tuple[astropy.wcs.WCS, dict[str, str]]:
    """
    Return the world coordinates of a header (of an array of the given
    shape, numpy order, with an axis for each of theirs) with the
    spectral axis in velocities of a rest (see _velocity_axis; an axis
    of one pixel takes the rest alone, see _with_flat_axis_rest), and
    the cards that the header then takes: the medium of the wavelengths
    of an axis of wavelengths, or of optical velocities of a medium
    stated or given, of a rest or not (AIRORVAC). The rest is that
    given, else that of the header for an axis that needs one to be
    read as velocities (see _header_rest_of_axis). The medium of an
    axis of optical velocities is that AIRORVAC states, or the given
    one (see _stated_medium).
    """
    if wcs.wcs.spec < 0:
        return wcs, {}
    flat = shape[len(shape) - 1 - wcs.wcs.spec] == 1
    if rest is None and not flat:
        rest = _header_rest_of_axis(wcs)
    stated = _stated_medium(source, header, medium)
    if rest is None:
        optical = wcs.wcs.ctype[wcs.wcs.spec].startswith('VOPT')
        wavelengths = stated if optical else None
    elif flat:
        wcs, wavelengths = _with_flat_axis_rest(wcs, rest, stated)
    else:
        wcs, wavelengths = _velocity_axis(source, wcs, rest, stated)
    if wavelengths is None:
        return wcs, {}
    return wcs, {'AIRORVAC': _HEADER_MEDIUMS[wavelengths]}


def with_stated_rest(
        header: astropy.io.fits.Header, rest: Rest
) -> astropy.io.fits.Header:
    """
    Return the header with the rest given as its own (RESTFRQ), if it
    states none and has a spectral axis that wcslib reads only of a rest
    (see TYPES_OF_A_REST; the rest of its velocities, as of FELO-HEL);
    else as it is.
    """
    if rest is None or any(
            isinstance(header.get(key), (int, float)) and header[key] > 0
            for key in REST_KEYWORDS):
        return header
    ctypes = [
        header_ctype(header, n) for n in range(1, header_naxis(header) + 1)]
    if not any(map(TYPES_OF_A_REST.fullmatch, ctypes)):
        return header
    header = header.copy()
    header['RESTFRQ'] = make_rest(rest).to_value(u.Hz, u.spectral())
    return header


def log_velocity_axis(
        source: str, wcs: astropy.wcs.WCS
) -> tuple[astropy.wcs.WCS, Medium | None]:
    """
    Return the world coordinates with a spectral axis of logarithmic
    wavelengths (WAVE-LOG in vacuum, AWAV-LOG in air: w = S exp(x / S)
    of the intermediate coordinate x, S at the reference pixel) as the
    linear axis of their log velocities c ln(w / rest) (km/s; as VOPT,
    of the rest), exactly, and the medium of its wavelengths if it was
    one ('vacuum' or 'air'), or else None; others unchanged. The rest is
    that of the WCS (RESTWAV, in vacuum: in the medium of the axis,
    see _rest_in_medium).

    Parameters
    ----------
    source : str
        Where they are from, for the errors (e.g. the file).
    wcs : WCS
        The world coordinates.

    Returns
    -------
    tuple of WCS and Medium or None
        Those with the axis of velocities, and the medium.

    Raises
    ------
    ValueError
        If an axis of logarithmic wavelengths has no rest wavelength.
    """
    spec = wcs.wcs.spec
    if spec < 0 or wcs.wcs.ctype[spec] not in _MEDIUMS_OF_LOG_TYPES:
        return wcs, None
    log_medium = _MEDIUMS_OF_LOG_TYPES[wcs.wcs.ctype[spec]]
    header_rest = _header_rest(wcs)
    if header_rest is None:
        raise InputError(
            f"{source}: {wcs.wcs.ctype[spec]} axis: rest missing",
            ['spectral', 'rest'])
    vacuum = header_rest.to_value(u.m, u.spectral())
    rest = _rest_in_medium(vacuum * u.m, log_medium)
    wcs = wcs.deepcopy()
    unit = u.Unit(str(wcs.wcs.cunit[spec]) or 'm')
    crval = float(wcs.wcs.crval[spec])
    _scale_axis(wcs, spec, C_KMS / crval)
    wcs.wcs.crval[spec] = C_KMS * np.log(crval / rest.to_value(unit))
    wcs.wcs.ctype[spec] = 'VOPT'
    wcs.wcs.cunit[spec] = 'km/s'
    _set_rest(wcs, wavelength=vacuum)
    wcs.wcs.set()
    return wcs, log_medium


def spectral_terms(
        source: str,
        header: astropy.io.fits.Header,
        wcs: astropy.wcs.WCS,
        rest: Rest,
        medium: str | None,
        log_medium: Medium | None
) -> SpectralCoords | None:
    """
    Return what the velocities of the world coordinates of a header in
    the orientation of the model are (see SpectralCoords, and
    coords_from_header), None if nothing is known: the rest given, or
    that of the header (RESTWAV, in vacuum, in the medium of the axis);
    the medium given, or that the header states (log_medium: that of the
    type of an axis of logarithmic wavelengths, see log_velocity_axis;
    or AIRORVAC), in vacuum by default; the convention of the type of
    the axis, or 'log'; and the frame of SPECSYS (see _frame).

    Raises
    ------
    ValueError
        If the medium is not valid or not the one the header states.
    """
    given = make_rest(rest)
    rest = _spectral_rest(wcs, given)
    wavelengths = make_medium(medium, rest)
    if wavelengths is not None:
        # The medium the header states: that of the type of an axis of
        # logarithmic wavelengths (FITS), or AIRORVAC (which
        # model_header writes from the type of an axis of wavelengths)
        stated = log_medium or _header_medium(source, header)
        if medium is None:
            wavelengths = stated or wavelengths
        elif stated is not None and wavelengths != stated:
            raise _medium_contradiction(source, wavelengths, stated)
    if given is None:
        # The rest of the header, RESTWAV, is in vacuum
        rest = _rest_in_medium(rest, wavelengths)
    convention = (
        DopplerConvention.LOG if log_medium else _spectral_convention(wcs))
    known = SpectralCoords(
        rest, wavelengths, convention, _frame(source, wcs))
    return None if known == SpectralCoords() else known


def specsys(frame: RestFrame) -> str:
    """Return the value of SPECSYS of a rest frame (see RestFrame)."""
    return _SPECSYS_OF_FRAMES[frame]


def given_medium(medium: str | None) -> Medium | None:
    """
    Return the medium given ('vacuum' or 'air'), if any.

    Raises
    ------
    ValueError
        If it is not one of those.
    """
    if medium is None:
        return None
    if medium not in Medium:
        raise InputError(
            f"the medium must be one of {[m.value for m in Medium]}; it is "
            f"'{medium}'", ['spectral', 'medium'])
    return Medium(medium)


def read_as_velocities(ctype: str) -> bool:
    """
    Check whether a spectral axis of a type (CTYPE) is read as
    velocities: velocities (see _VELOCITY_TYPES), and logarithmic
    wavelengths, as log velocities (see log_velocity_axis).
    """
    return ctype[:4] in _VELOCITY_TYPES or ctype in _MEDIUMS_OF_LOG_TYPES


def velocity_scale(source: str, wcs: astropy.wcs.WCS) -> float:
    """
    Return the factor from the unit of the spectral axis of world
    coordinates in the orientation of the model to km/s.

    Raises
    ------
    ValueError
        If the axis is not of velocities (a rest, given or of the
        header, turns one of wavelengths or frequencies into velocities,
        see model_header), or is not linear in velocity.
    """
    ctype = wcs.wcs.ctype[wcs.wcs.spec]
    if ctype[:4] not in _VELOCITY_TYPES or _needs_rest(ctype):
        raise InputError(
            f"{source}: {ctype} axis: rest missing", ['spectral', 'rest'])
    if not _is_linear_type(ctype):
        raise InputError(f"{source}: {ctype} axis: not linear in velocity")
    return u.Unit(wcs.wcs.cunit[wcs.wcs.spec]).to(_KM_S)


def velocity_axis_keywords(
        coords: Coords,
        n: int,
        index: int | None = None
) -> dict[str, float | str]:
    """
    Return the header keywords of the spectral axis, FITS axis n, whose
    world coordinates are those of axis index of coords (by default
    n - 1): velocities of the type of their convention (VOPT, VRAD or
    VELO; that of the rest by default), with the rest, if any, and the
    logarithmic wavelengths (WAVE-LOG, or AWAV-LOG in air) of log
    velocities of a rest wavelength (without one, VLOG,
    see _CONVENTIONS_OF_TYPES). A rest wavelength is written in vacuum
    (RESTWAV), whatever the medium of the axis (AIRORVAC).
    """
    index = n - 1 if index is None else index
    spectral = coords.spectral or SpectralCoords()
    rest = spectral.rest
    medium = make_medium(spectral.medium, rest)
    convention = (
        make_convention(spectral.convention, rest)
        or DopplerConvention.RELATIVISTIC)
    vacuum = None if medium is None else (
        vacuum_wavelength(rest.to_value(u.m)) if medium == Medium.AIR
        else rest.to_value(u.m))
    if convention == DopplerConvention.LOG and rest is not None:
        crval = rest.to_value(u.m) * np.exp(coords.rval[index] / C_KMS)
        return {
            f'CTYPE{n}': _LOG_TYPES[medium], f'CUNIT{n}': 'm',
            f'CDELT{n}': coords.step[index] * crval / C_KMS,
            f'CRPIX{n}': coords.rpix[index] + 1, f'CRVAL{n}': crval,
            'RESTWAV': vacuum, 'AIRORVAC': _HEADER_MEDIUMS[medium]}
    header = {
        f'CTYPE{n}': _TYPES_OF_CONVENTIONS[convention], f'CUNIT{n}': 'km/s',
        f'CDELT{n}': coords.step[index],
        f'CRPIX{n}': coords.rpix[index] + 1,
        f'CRVAL{n}': coords.rval[index]}
    if rest is not None and rest.unit.is_equivalent(u.m):
        header.update({
            'RESTWAV': vacuum,
            'AIRORVAC': _HEADER_MEDIUMS[medium]})
    elif rest is not None:
        header.update(RESTFRQ=rest.to_value(u.Hz))
    return header


def _spectral_axis_index(
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None = None
) -> int | None:
    """
    Return the axis (FITS order, from 0) of a header that is spectral by
    its type alone (CTYPE): of a kind FITS defines (e.g. FREQ, WAVE-LOG,
    or VELO-HEL as AIPS writes), or of a type it does not define that is
    not a position or a polarisation (e.g. 'WAVELENGTH', as CALIFA
    writes); None if no axis is one. Its unit is not looked at, so that
    a spectral axis without one, or with one that is not valid, is found
    (see _with_spectral_unit); axes of length 1 of an array of the given
    shape (numpy order) are not.

    Parameters
    ----------
    header : Header
        The header.
    shape : tuple of int, optional
        The shape of the array (numpy order).

    Returns
    -------
    int or None
        The spectral axis, if any.
    """
    for axis in range(header_naxis(header)):
        ctype = header_ctype(header, axis + 1).upper()
        if shape is not None and not kept_axis(shape, axis):
            continue
        if (not ctype or ctype in _OTHER_TYPES
                or ctype.startswith(CELESTIAL_PREFIXES)):
            continue
        return axis
    return None


def _axis_unit(
        header: astropy.io.fits.Header, axis: int
) -> gbkfit.units.AnyUnit | None:
    """
    Return the unit of an axis (FITS order, from 0) of a header (CUNIT),
    or None if it has none, or one that is not a unit.
    """
    given = str(header.get(f'CUNIT{axis + 1}', '')).strip()
    if not given:
        return None
    try:
        return gbkfit.units.parse_unit(given)
    except ValueError:
        return None


def _with_spectral_unit(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None,
        unit: str | None
) -> astropy.io.fits.Header:
    """
    Return the header with the unit of its spectral axis (CUNIT;
    see _spectral_axis_index) replaced by the unit given
    (see SpectralReading), or as it is if none is given: for
    an axis whose header gives no unit, and whose values FITS then reads
    in SI units (m/s, m or Hz), or one that is not valid.

    Raises
    ------
    ValueError
        If the unit is not one of velocities, wavelengths or
        frequencies, or the header has no spectral axis (of the option
        spectral.unit).
    """
    if unit is None:
        return header
    try:
        unit = spectral_unit(unit)
    except ValueError as e:
        raise InputError(str(e), ['spectral', 'unit']) from None
    axis = _spectral_axis_index(header, shape)
    if axis is None:
        raise InputError(
            f"{source}: no spectral axis for the unit {unit!r}",
            ['spectral', 'unit'])
    header = header.copy()
    header[f'CUNIT{axis + 1}'] = unit
    return header


def _with_spectral_kind(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None,
        spectral_kind: str | None
) -> astropy.io.fits.Header:
    """
    Return the header with the type of its spectral axis whose type does
    not say what its values are, one FITS does not define or none
    (see unstated_spectral_axis), replaced by that of the kind given, or
    as it is if it has no such axis.

    Such an axis cannot be read without its kind: a name
    (e.g. 'WAVELENGTH') does not say whether its values are wavelengths
    in vacuum or in air, linear or logarithmic, and nothing in the
    header has to; and no type says nothing at all. The kind is given,
    never taken from a name, or from a unit.

    Parameters
    ----------
    source : str
        The name of the file of the header, for messages.
    header : Header
        The header.
    shape : tuple of int, optional
        The shape of its array (numpy order;
        see unstated_spectral_axis).
    spectral_kind : str, optional
        The kind the axis is read as (see SpectralKind;
        e.g. 'air_wavelength' for linear wavelengths in air).

    Raises
    ------
    ValueError
        If the kind given is not one of SpectralKind, or the header has
        an axis whose type does not say what its values are and no kind
        is given (of an array of several images by name, which are not
        channels: that one of them is to be chosen, see plane_names).
    """
    if spectral_kind is not None and spectral_kind not in SpectralKind:
        raise InputError(
            f"the kind of the spectral axis must be one of "
            f"{[kind.value for kind in SpectralKind]}; it is "
            f"'{spectral_kind}'", ['spectral', 'kind'])
    found = unstated_spectral_axis(header, shape)
    if found is None:
        return header
    axis, ctype = found
    if spectral_kind is None:
        planes = plane_names(header)
        if any(planes):
            raise InputError(
                f"{source}: {len(planes)} planes, not channels · choose one",
                ['data', 'plane'])
        n = axis + 1
        said = (
            f"CTYPE{n} missing" if ctype is None
            else f"CTYPE{n} {ctype!r} not FITS")
        raise InputError(f"{source}: {said}", ['spectral', 'kind'])
    header = header.copy()
    header[f'CTYPE{axis + 1}'] = _TYPES_OF_KINDS[spectral_kind]
    return header


def _with_velocity_convention(
        source: str,
        header: astropy.io.fits.Header,
        convention: DopplerConvention | None
) -> astropy.io.fits.Header:
    """
    Return the header with the convention of the velocities of its
    spectral axis stated, if it is one of the AIPS convention (VELO-LSR,
    VELO-HEL or VELO-OBS) without the keyword VELREF that states it.

    Such an axis is ambiguous: AIPS takes its velocities as optical, and
    so does astropy (wcslib), but MIRIAD writes them radio
    ("VELO means radio velocity (VRAD), and FELO is optical velocity",
    MIRIAD, velsw; e.g. the cubes of LVHIS). Taking the wrong one is off
    by 2 vsys / c in the widths of the lines, and by the frequency of
    the lines. Its convention ('radio' or 'optical') must be given: the
    header gets it as VELREF (the code of the frame, plus 256 for radio
    velocities), as AIPS defines it.

    Parameters
    ----------
    source : str
        The name of the file of the header, for messages.
    header : Header
        The header.
    convention : DopplerConvention, optional
        The convention of the velocities of an axis of the AIPS
        convention without VELREF: 'radio' or 'optical'; ignored for
        other axes.

    Returns
    -------
    Header
        The header (a copy, with VELREF, if its axis is of the AIPS
        convention without it).

    Raises
    ------
    ValueError
        If the axis is of the AIPS convention without VELREF, and the
        convention is not given, or is not 'radio' or 'optical'.
    """
    if not velocity_is_ambiguous(header):
        return header
    frame = _aips_frame(header)
    if convention is None:
        raise InputError(
            f"{source}: VELREF missing", ['spectral', 'convention'])
    if convention not in AIPS_CONVENTIONS:
        raise InputError(
            f"the convention of velocities must be "
            f"{' or '.join(AIPS_CONVENTIONS)}; it is '{convention}'",
            ['spectral', 'convention'])
    header = header.copy()
    radio = 256 if convention == 'radio' else 0
    header['VELREF'] = _AIPS_FRAMES[frame] + radio
    return header


def _check_spectral_unit(
        source: str,
        header: astropy.io.fits.Header,
        shape: tuple[int, ...] | None
) -> None:
    """
    Raise ValueError (of the option spectral.unit) if the unit the
    header gives its spectral axis (see _spectral_axis_index) is not a
    unit, or not one of its type (e.g. Angstrom of velocities, VRAD).
    """
    axis = _spectral_axis_index(header, shape)
    if axis is None:
        return
    n = axis + 1
    given = str(header.get(f'CUNIT{n}', '')).strip()
    if not given:
        return
    unit = _axis_unit(header, axis)
    if unit is None:
        raise InputError(
            f"{source}: CUNIT{n} {given!r} invalid", ['spectral', 'unit'])
    ctype = header_ctype(header, n)
    quantity = _QUANTITIES_OF_TYPES.get(ctype.upper()[:4])
    if (quantity is not None
            and not unit.is_equivalent(_QUANTITY_UNITS[quantity])):
        raise InputError(
            f"{source}: CUNIT{n} {given!r} not of {ctype}",
            ['spectral', 'unit'])


def _aips_frame(header: astropy.io.fits.Header) -> str | None:
    """
    Return the frame of the spectral axis of the AIPS convention of a
    header (e.g. 'HEL'), if it has one.
    """
    # An axis of one pixel (e.g. that left in a moment map) has no
    # velocities to read
    ctypes = [
        header_ctype(header, n)
        for n in range(1, header.get('NAXIS', 0) + 1)
        if header.get(f'NAXIS{n}', 1) > 1]
    return next((
        ctype[5:].strip() for ctype in ctypes
        if ctype[:5] == 'VELO-' and ctype[5:].strip() in _AIPS_FRAMES), None)


def _needs_rest(ctype: str) -> bool:
    """
    Check whether a spectral axis of a type (CTYPE) is read as
    velocities only of a rest: linear wavelengths (WAVE, AWAV) or
    frequencies (FREQ), and optical velocities linear in frequency
    (VOPT-F2W, FELO of AIPS; see _radio_axis_of_optical).
    """
    return ctype in ('WAVE', 'AWAV', 'FREQ', 'VOPT-F2W')


def _header_rest(wcs: astropy.wcs.WCS) -> u.Quantity | None:
    """
    Return the rest that the header of world coordinates states for
    their spectral axis (RESTWAV, in vacuum, or RESTFRQ; also their old
    forms, RESTWAVE and RESTFREQ), or None: of a header that states
    both, the frequency for an axis of frequencies or radio velocities
    (FREQ, VRAD) and the wavelength for others.
    """
    code = wcs.wcs.ctype[wcs.wcs.spec][:4]
    wavelength = wcs.wcs.restwav * u.m
    frequency = wcs.wcs.restfrq * u.Hz
    candidates = (
        (frequency, wavelength) if code in ('FREQ', 'VRAD')
        else (wavelength, frequency))
    return next((value for value in candidates if value.value > 0), None)


def _header_rest_of_axis(wcs: astropy.wcs.WCS) -> u.Quantity | None:
    """
    Return the rest of the header of world coordinates
    (see _header_rest) if their spectral axis needs one to be read as
    velocities (see _needs_rest), as a rest given is
    (see _velocity_axis): a wavelength of an axis of wavelengths in
    their medium (in air for AWAV; RESTWAV is in vacuum,
    see _rest_in_medium); else None.
    """
    ctype = wcs.wcs.ctype[wcs.wcs.spec]
    rest = _header_rest(wcs) if _needs_rest(ctype) else None
    medium = _type_medium(ctype)
    if rest is None or medium is None:
        return rest
    return _rest_in_medium(rest.to(u.m, u.spectral()), medium)


def _radio_axis_of_optical(
        wcs: astropy.wcs.WCS, rest_frequency: float
) -> None:
    """
    Turn a spectral axis of optical velocities v linear in frequency
    (VOPT-F2W, as wcslib reads FELO of AIPS) into the radio velocities
    of the same frequencies (VRAD, km/s), of its rest (RESTFRQ, Hz), in
    place.

    It is exact: the frequencies f are linear in the pixels,
    f0 / (1 + v / c) at the reference pixel, so that the radio
    velocities c (1 - f / f0) are too, v / (1 + v / c) there, and the
    steps (dv / dx at the reference pixel, as FITS defines them) are
    divided by (1 + v / c)^2.
    """
    spec = wcs.wcs.spec
    to_km_s = u.Unit(str(wcs.wcs.cunit[spec]) or 'm/s').to(_KM_S)
    velocity = wcs.wcs.crval[spec] * to_km_s
    factor = 1 + velocity / C_KMS
    wcs.wcs.ctype[spec] = 'VRAD'
    wcs.wcs.cunit[spec] = 'km/s'
    wcs.wcs.crval[spec] = velocity / factor
    _scale_axis(wcs, spec, to_km_s / factor ** 2)
    _set_rest(wcs, frequency=rest_frequency)
    wcs.wcs.set()


def _velocity_axis(
        source: str,
        wcs: astropy.wcs.WCS,
        rest: Rest,
        medium: str | None = None
) -> tuple[astropy.wcs.WCS, str | None]:
    """
    Return world coordinates with the spectral axis in velocities of a
    rest (in the medium of the wavelengths of the axis), and the medium
    of its wavelengths ('vacuum' or 'air', see make_medium), if it is of
    wavelengths, or of optical velocities of a medium given
    (see model_header). The medium of the wavelengths of an axis of
    optical velocities (VOPT) is that given (that its header states,
    AIRORVAC), in vacuum by default. An axis of optical
    velocities linear in frequency (VOPT-F2W) is read as the radio
    velocities of the same frequencies (see _radio_axis_of_optical), of
    the rest of its header, or of the rest given if it has none.

    Raises
    ------
    ValueError
        If the spectral axis is not linear in its coordinate (but for
        logarithmic wavelengths and VOPT-F2W), has relativistic
        velocities (VELO) of another rest (see _relativistic_axis), or
        is not of wavelengths, frequencies, or optical, radio or
        relativistic velocities.
    """
    rest = make_rest(rest)
    spec = wcs.wcs.spec
    wcs = wcs.deepcopy()
    rest_wavelength = rest.to_value(u.m, u.spectral())
    rest_frequency = rest.to_value(u.Hz, u.spectral())
    if wcs.wcs.ctype[spec] == 'VOPT-F2W':
        own = _header_rest(wcs)
        _radio_axis_of_optical(
            wcs, rest_frequency if own is None
            else own.to_value(u.Hz, u.spectral()))
    ctype = wcs.wcs.ctype[spec]
    code = ctype[:4]
    if ctype in _MEDIUMS_OF_LOG_TYPES:
        # Read as the log velocities of the rest
        # (see coords_from_header)
        log_medium = _MEDIUMS_OF_LOG_TYPES[ctype]
        _set_rest(wcs, wavelength=rest_wavelength, medium=log_medium)
        wcs.wcs.set()
        return wcs, log_medium
    if not _is_linear_type(ctype):
        raise InputError(
            f"{source}: the spectral axis ({ctype}) is not linear in its "
            f"coordinate")
    if code == 'VELO':
        return _relativistic_axis(source, wcs, rest, medium)
    if code not in ('WAVE', 'AWAV', 'FREQ', 'VOPT', 'VRAD'):
        raise InputError(
            f"{source}: the spectral axis ({ctype}) is not a wavelength, "
            f"frequency, or optical or radio velocity")
    # The axis becomes the velocities v = crval + scale x (km/s) of the
    # rest, x its intermediate world coordinate, exactly: all are linear
    # in the pixels
    crval = wcs.wcs.crval[spec]
    unit = u.Unit(str(wcs.wcs.cunit[spec]) or '1')
    wavelengths = None
    if code in ('WAVE', 'AWAV'):
        crval, scale = _optical_velocities(crval, unit, rest_wavelength)
        code, wavelengths = 'VOPT', 'air' if code == 'AWAV' else 'vacuum'
    elif code == 'FREQ':
        crval, scale = _radio_velocities(crval, unit, rest_frequency)
        code = 'VRAD'
    else:
        # The rest of the axis, if any, in the medium of its
        # wavelengths
        current = _rest_in_medium(_spectral_rest(wcs, None), medium)
        crval, scale = (None, None) if current is None else _velocities_of(
            code, crval, unit, current.value / (
                rest_wavelength if code == 'VOPT' else rest_frequency))
    if crval is not None:
        wcs.wcs.ctype[spec] = code
        wcs.wcs.cunit[spec] = 'km/s'
        wcs.wcs.crval[spec] = crval
        _scale_axis(wcs, spec, scale)
    if code == 'VOPT':
        # Of optical velocities, the medium given, if any
        wavelengths = wavelengths or medium
        _set_rest(wcs, wavelength=rest_wavelength, medium=wavelengths)
    else:
        _set_rest(wcs, frequency=rest_frequency)
    wcs.wcs.set()
    return wcs, wavelengths


def _relativistic_axis(
        source: str,
        wcs: astropy.wcs.WCS,
        rest: u.Quantity,
        medium: str | None
) -> tuple[astropy.wcs.WCS, str | None]:
    """
    Return world coordinates (a copy of their own) with their axis of
    relativistic velocities (VELO) of a rest, as _velocity_axis, and
    the medium of a rest wavelength (that given, if any). The velocities
    are left as they are: of the rest of the header, if any, which must
    be the same line (the relativistic velocities of another rest are
    not linear in these).

    Raises
    ------
    ValueError
        If the header has another rest.
    """
    wavelengths = medium if rest.unit.is_equivalent(u.m) else None
    own = _header_rest(wcs)
    if own is not None and not np.isclose(
            rest_frequency(own, None), rest_frequency(rest, wavelengths),
            rtol=1e-9, atol=0):
        raise InputError(
            f"{source}: VELO axis of the rest {own:.10g}: give that rest "
            f"(its relativistic velocities are not linear in those of "
            f"another)", ['spectral', 'rest'])
    _set_rest_of_kind(wcs, rest, wavelengths)
    wcs.wcs.set()
    return wcs, wavelengths


def _optical_velocities(
        crval: float, unit: u.UnitBase, rest_wavelength: float
) -> tuple[float, float]:
    """
    Return the optical velocities c (w / rest - 1) of a linear axis of
    wavelengths w (of a value crval at its reference pixel, in a unit)
    as those of a linear axis: its value at the reference pixel (km/s),
    and the factor of its steps.
    """
    ratio = unit.to(u.m) / rest_wavelength
    return C_KMS * (crval * ratio - 1), C_KMS * ratio


def _radio_velocities(
        crval: float, unit: u.UnitBase, rest_frequency: float
) -> tuple[float, float]:
    """
    Return the radio velocities c (1 - f / rest) of a linear axis of
    frequencies f as those of a linear axis (see _optical_velocities).
    """
    ratio = unit.to(u.Hz) / rest_frequency
    return C_KMS * (1 - crval * ratio), -C_KMS * ratio


def _velocities_of(
        kind: str, crval: float, unit: u.UnitBase, ratio: float
) -> tuple[float, float]:
    """
    Return the velocities of a linear axis of optical (VOPT) or radio
    (VRAD) velocities v of another rest as those of this one, of the
    ratio of the rests (the other over this one: of the wavelengths for
    optical velocities, of the frequencies for radio ones):
    c (r (1 + v / c) - 1) or c (1 - r (1 - v / c)), as those of a linear
    axis (see _optical_velocities).
    """
    if kind == 'VOPT':
        crval = C_KMS * (ratio - 1) + ratio * crval * unit.to(_KM_S)
    else:
        crval = C_KMS * (1 - ratio) + ratio * crval * unit.to(_KM_S)
    return crval, ratio * unit.to(_KM_S)


def _with_flat_axis_rest(
        wcs: astropy.wcs.WCS, rest: Rest, medium: str | None = None
) -> tuple[astropy.wcs.WCS, str | None]:
    """
    Return world coordinates with the rest of a spectral axis of one
    pixel (e.g. that of a moment map, which reading leaves out,
    see model_header), as _velocity_axis gives it to other axes, and the
    medium of its wavelengths, if it is of wavelengths, or of optical
    or relativistic velocities of a medium given. An axis of one pixel
    has no velocities to read: a rest is no error whatever its type, and
    one of a type that takes none is left as it is. The medium of an
    axis of optical velocities is that given (see _velocity_axis), and
    relativistic velocities take the rest as it is.
    """
    rest = make_rest(rest)
    spec = wcs.wcs.spec
    wcs = wcs.deepcopy()
    ctype = wcs.wcs.ctype[spec]
    code = ctype[:4]
    wavelengths = _type_medium(ctype) or (medium if code == 'VOPT' else None)
    if wavelengths is not None or code == 'VOPT':
        _set_rest(
            wcs, wavelength=rest.to_value(u.m, u.spectral()),
            medium=wavelengths)
    elif code in ('FREQ', 'VRAD'):
        _set_rest(wcs, frequency=rest.to_value(u.Hz, u.spectral()))
    elif code == 'VELO':
        wavelengths = medium if rest.unit.is_equivalent(u.m) else None
        _set_rest_of_kind(wcs, rest, wavelengths)
    wcs.wcs.set()
    return wcs, wavelengths


def _spectral_convention(wcs: astropy.wcs.WCS) -> DopplerConvention | None:
    """
    Return the convention of the velocities of the spectral axis
    (see Coords) of its type: radio (VRAD), optical (VOPT), relativistic
    (VELO) or log (VLOG, a linear axis for FITS); None without one.
    """
    types = [ctype[:4] for ctype in wcs.wcs.ctype]
    if wcs.wcs.spec >= 0:
        types = [types[wcs.wcs.spec]]
    return next(
        (_CONVENTIONS_OF_TYPES[t] for t in types
         if t in _CONVENTIONS_OF_TYPES), None)


def _spectral_rest(
        wcs: astropy.wcs.WCS, rest: u.Quantity | None
) -> u.Quantity | None:
    """
    Return the rest of the spectral axis (see Coords): that given (rest,
    if not None), or that of the WCS (RESTWAV or RESTFRQ), as a
    wavelength for optical velocities (VOPT) and as a frequency for
    radio velocities (VRAD); of the kind it is for relativistic
    velocities (VELO) and an axis without a spectral type.
    """
    if wcs.wcs.spec < 0:
        return rest
    code = wcs.wcs.ctype[wcs.wcs.spec][:4]
    if rest is None:
        # Of a WCS with both, that of the convention of the axis
        rest = _header_rest(wcs)
    if rest is None or code == 'VELO':
        return rest
    unit = u.m if code == 'VOPT' else u.Hz
    return rest.to(unit, u.spectral())


def _frame(source: str, wcs: astropy.wcs.WCS) -> RestFrame | None:
    """
    Return the rest frame of the velocities of a WCS (see RestFrame, of
    its SPECSYS), if it gives one of FITS; a warning says when it gives
    another (see warn), which is left out.
    """
    system = wcs.wcs.specsys.strip().upper()
    if system and system not in _FRAMES_OF_SPECSYS:
        warn(
            f"{source}: SPECSYS is {system!r}, not a frame of FITS "
            f"({', '.join(_FRAMES_OF_SPECSYS)}); it is left out")
    return _FRAMES_OF_SPECSYS.get(system)


def _header_medium(
        source: str,
        header: astropy.io.fits.Header
) -> Medium | None:
    """
    Return the medium of the wavelengths of a header (its keyword
    AIRORVAC, in any case, see make_medium), if it has one.
    """
    value = header.get('AIRORVAC')
    if value is None:
        return None
    medium = _MEDIUMS_OF_HEADER.get(str(value).strip().lower())
    if medium is None:
        raise InputError(
            f"{source}: AIRORVAC must be one of {list(_MEDIUMS_OF_HEADER)}; "
            f"it is {value!r}")
    return medium


def _stated_medium(
        source: str,
        header: astropy.io.fits.Header,
        medium: str | None = None
) -> Medium | None:
    """
    Return the medium of the wavelengths of optical velocities of a
    header and of their rest: that its keyword AIRORVAC states
    (see _header_medium), else the given one ('vacuum' or 'air'), if
    any.

    Raises
    ------
    ValueError
        If the given medium is not one of those, or is not the one that
        AIRORVAC states.
    """
    stated = _header_medium(source, header)
    given = given_medium(medium)
    if given is None or given == stated:
        return stated
    if stated is not None:
        raise _medium_contradiction(source, given, stated)
    return given


def _medium_contradiction(source: str, given: str, stated: str) -> ValueError:
    """
    Return the error of a medium of wavelengths given for a header that
    states another.
    """
    return InputError(
        f"{source}: the medium of the wavelengths given ({given}) is not "
        f"the one the header states ({stated}); leave it out",
        ['spectral', 'medium'])


def _type_medium(ctype: str) -> Medium | None:
    """
    Return the medium of the wavelengths of a spectral axis of a type
    (CTYPE), as FITS defines it: 'air' for AWAV (and AWAV-LOG), 'vacuum'
    for WAVE (and WAVE-LOG); None for others.
    """
    return _MEDIUMS_OF_TYPES.get(ctype[:4])


def _check_header_medium(source: str, header: astropy.io.fits.Header) -> None:
    """
    Warn if AIRORVAC contradicts the medium of the wavelengths that the
    type of the spectral axis of a header states (see _type_medium): the
    type is what FITS defines, so that it is the one read.
    """
    stated = _header_medium(source, header)
    for n in range(1, header.get('NAXIS', 0) + 1):
        ctype = header_ctype(header, n)
        medium = _type_medium(ctype)
        if stated is not None and medium is not None and medium != stated:
            warn(
                f"{source}: AIRORVAC says its wavelengths are in {stated}, "
                f"but the type of its spectral axis, {ctype}, says {medium} "
                f"(FITS): they are read as in {medium}")


def _is_linear_type(ctype: str) -> bool:
    """
    Check whether a spectral axis type (CTYPE) is linear in its
    coordinate: it has no algorithm code (e.g. not WAVE-LOG or
    VRAD-F2V).
    """
    return not ctype[4:].strip('-').strip()


def _scale_axis(wcs: astropy.wcs.WCS, axis: int, factor: float) -> None:
    """
    Scale the steps of a world axis of a WCS by a factor (its row of CD,
    or its CDELT), in place.
    """
    if wcs.wcs.has_cd():
        cd = wcs.wcs.cd.copy()
        cd[axis, :] *= factor
        wcs.wcs.cd = cd
    else:
        wcs.wcs.cdelt[axis] *= factor


def _rest_in_medium(
        rest: u.Quantity | None, medium: str | None
) -> u.Quantity | None:
    """
    Return a rest of a header (RESTWAV, in vacuum, or RESTFRQ) in the
    medium of the wavelengths of its axis: a rest wavelength in air for
    wavelengths in air (see air_refractive_index), in m; others as they
    are.
    """
    if (rest is None or medium != 'air'
            or rest.unit.physical_type == 'frequency'):
        return rest
    vacuum = rest.to_value(u.m)
    return vacuum / air_refractive_index(vacuum) * u.m


def _set_rest(
        wcs: astropy.wcs.WCS,
        wavelength: float = 0.0,
        frequency: float = 0.0,
        medium: str | None = None
) -> None:
    """
    Set the rest of the spectral axis of a WCS, in place: a wavelength
    (m, in the medium of the wavelengths of the axis, given) as RESTWAV,
    in vacuum, or a frequency (Hz) as RESTFRQ; the other 0 (none).
    """
    if wavelength and medium == 'air':
        wavelength = vacuum_wavelength(wavelength)
    wcs.wcs.restwav, wcs.wcs.restfrq = wavelength, frequency


def _set_rest_of_kind(
        wcs: astropy.wcs.WCS, rest: u.Quantity, medium: str | None
) -> None:
    """
    Set the rest of the spectral axis of a WCS to a rest as it is (see
    _set_rest): a wavelength (in the medium given) or a frequency.
    """
    if rest.unit.is_equivalent(u.m):
        _set_rest(wcs, wavelength=rest.to_value(u.m), medium=medium)
    else:
        _set_rest(wcs, frequency=rest.to_value(u.Hz))
