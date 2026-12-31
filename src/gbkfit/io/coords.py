"""
The world coordinates of the model (see Coords) of headers and WCSs in
its orientation (see model_header): steps in arcsec and km/s, the
reference pixel and its world position in ICRS, the rotation of the
pixel grid on the sky, and the rest, medium, convention and frame of the
spectral axis.
"""

from collections.abc import Sequence

import astropy.coordinates
import astropy.io.fits
import astropy.units as u
import astropy.wcs
import astropy.wcs.utils
import numpy as np

from gbkfit.config import InputError
from gbkfit.grid import Coords, Rest, SkyProjection, per_axis
from .headers import centre_missing_crpix, header_shape, parse_wcs
from .orientation import model_axis_flips, model_axis_order
from .spectral import log_velocity_axis, spectral_terms, velocity_scale


__all__ = [
    'coords_from_header'
]


# How small a coupling of axes is taken as none, relative to the largest
# step of its world axis: rounding left by the tools that compute the
# matrices of headers (e.g. 1e-17). Over 1e5 pixels it is still 1e-5 of
# a pixel.
_COUPLING_TOLERANCE = 1e-10

# How skewed the pixel grid may be on the sky, as the cosine of the
# angle of its axes (0 if they are perpendicular): rounding left by the
# tools that compute the matrices of headers
_SKEW_TOLERANCE = 1e-6

# The keywords of the celestial axes of a header that do not depend on
# its pixels (see SkyProjection), by how they start
_PROJECTION_KEYWORDS = (
    'CTYPE', 'CUNIT', 'CRVAL', 'PV', 'LONPOLE', 'LATPOLE', 'RADESYS',
    'EQUINOX')

# How far (in pixels) a reference pixel and its position on the sky,
# both given, may be apart in the header, for its projection to hold
_REFERENCE_TOLERANCE = 1e-3


def coords_from_header(
        source: str,
        header: astropy.io.fits.Header,
        *,
        rpix: float | Sequence[float | None] | None = None,
        rval: float | Sequence[float | None] | None = None,
        rest: Rest = None,
        medium: str | None = None,
        spectral_axis: int | None = None
) -> Coords:
    """
    Return the world coordinates of the model (see Coords) of a header
    in its orientation (see model_header).

    The reference pixel (rpix, CRPIX - 1) or its world position there
    (rval, CRVAL) can be given instead of those of the header, for each
    axis, and the other is computed from the header (the axes are
    uncoupled, but the celestial ones, which take the same one: both or
    neither are given). The celestial positions are of ICRS: the RA and
    Dec of the reference pixel, given or of the header (of another
    frame, e.g. Galactic or FK4, turned into ICRS). The rotation of the
    pixel grid (rota) is the position angle of its +y axis at the
    reference pixel, from north of ICRS there, whatever the projection
    and the frame of the header (on the sky, it changes away from the
    reference pixel, by a hair only within fields of a degree or so).

    The rest of the spectral axis is that of the header (RESTWAV or
    RESTFRQ), or rest, if given, and the convention of its velocities
    that of its type: radio (VRAD), optical (VOPT), relativistic (VELO)
    or log (VLOG). A spectral axis of logarithmic wavelengths w
    (WAVE-LOG) is the linear axis of their log velocities c ln(w / rest)
    in km/s, of the convention 'log'. The wavelengths of a spectral
    axis of optical velocities are in vacuum (FITS), or in the medium of
    the keyword AIRORVAC ('air' or 'vac') of the header, or in the given
    medium.

    Parameters
    ----------
    source : str
        The name of the file of the header, for messages.
    header : Header
        The header.
    rpix, rval : float or Sequence[float or None], optional
        The reference pixel or its world position, in the units of the
        model (of the celestial axes, the RA and Dec of ICRS, in
        degrees): a value for each axis (None: not given) or one for
        all.
    rest : str or Quantity, optional
        The rest of the spectral axis (see make_rest): that of the
        header, after model_header gave it, or of a spectral axis that
        the header does not have (e.g. of data without world
        coordinates).
    medium : str, optional
        The medium of the wavelengths of the spectral axis, if its
        header does not state it (by the type of the axis, e.g. AWAV, or
        by AIRORVAC; see make_medium).
    spectral_axis : int, optional
        The index (FITS order, from 0) that the spectral axis (if any)
        must have.

    Returns
    -------
    Coords
        The world coordinates, with the projection of the header, unless
        both a reference pixel and a position that is not its own in the
        header are given.

    Raises
    ------
    ValueError
        If the world coordinates are invalid, or ones the model cannot
        represent: a skewed pixel grid, celestial axes coupled to other
        axes, or a spectral axis that is not of velocities or is not
        linear in velocity; if the axes are not in the orientation of
        the model; if the reference of only one of the celestial axes is
        given; if the spectral axis is not at spectral_axis; or if the
        medium is not valid or not the one the header states.
    """
    # A header without world coordinates has its reference pixels at the
    # centres (see centre_missing_crpix)
    wcs = parse_wcs(
        source, centre_missing_crpix(header, header_shape(header)))
    wcs, log_medium = log_velocity_axis(source, wcs)
    spec = wcs.wcs.spec
    if spectral_axis is not None and spec >= 0 and spec != spectral_axis:
        raise InputError(
            f"{source}: the spectral axis must be the axis "
            f"{spectral_axis + 1}; it is the axis {spec + 1}")
    step, rpix, rval, rota = _grid_of_wcs(source, wcs, rpix=rpix, rval=rval)
    coords = Coords(
        step, rpix, rval, rota,
        spectral_terms(source, header, wcs, rest, medium, log_medium))
    return coords._replace(projection=_projection(source, wcs, coords))


def _grid_of_wcs(
        source: str,
        wcs: astropy.wcs.WCS,
        *,
        rpix: float | Sequence[float | None] | None = None,
        rval: float | Sequence[float | None] | None = None
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float]:
    """
    Return the steps, the reference pixel, its world position and the
    rotation of the grid (see Coords) of a WCS in the orientation of the
    model, with the references given (see coords_from_header).
    """
    naxis = wcs.naxis
    if model_axis_order(wcs) != tuple(range(naxis)) or model_axis_flips(wcs):
        raise InputError(
            f"{source}: the axes of the world coordinates are not in the "
            f"orientation of the model (see model_header)")
    lng, lat = wcs.wcs.lng, wcs.wcs.lat
    # The linear transformation from pixels to intermediate world
    # coordinates: a row for each world axis, a column for each pixel
    # axis
    linear = wcs.pixel_scale_matrix
    # The factor from the world units of each axis to model units
    scale = [_axis_scale(source, wcs, axis) for axis in range(naxis)]
    if lng >= 0:
        _check_unskewed(source, linear)
    _check_uncoupled(source, wcs, linear)
    step = [
        np.hypot(*linear[:, axis][[lng, lat]]) * 3600
        if axis in (lng, lat)
        else linear[axis, axis] * scale[axis]
        for axis in range(naxis)]
    # NaN where not given: an axis takes the other one of the WCS, at
    # the values of the header on the other axes, which do not change it
    rpix, rval = _per_axis('rpix', rpix, naxis), _per_axis('rval', rval, naxis)
    given_rpix, given_rval = ~np.isnan(rpix), ~np.isnan(rval)
    native = rval.copy()
    if lng >= 0:
        _check_celestial_pairs(source, rpix, rval, lng, lat)
        if given_rval[lng]:
            # A given position is of ICRS; the WCS is of its own frame
            native[lng], native[lat] = _from_icrs(
                source, wcs, rval[lng], rval[lat])
    header_rpix = wcs.wcs.crpix - 1
    header_rval = np.multiply(wcs.wcs.crval, scale)
    pixel = np.where(given_rpix, rpix, header_rpix)
    world = np.where(given_rval, np.divide(native, scale), wcs.wcs.crval)
    rval_at_rpix = np.ravel(wcs.pixel_to_world_values(*pixel)) * scale
    rpix_at_rval = np.ravel(wcs.world_to_pixel_values(*world))
    # Each given, or else of the other given, or else of the header
    rpix = np.where(
        given_rpix, rpix,
        np.where(given_rval, rpix_at_rval, header_rpix)).tolist()
    rval = np.where(
        given_rval, rval,
        np.where(given_rpix, rval_at_rpix, header_rval)).tolist()
    rota = 0.0
    if lng >= 0:
        ra, dec, rota = _sky_reference(source, wcs, rpix)
        if not given_rval[lng]:
            rval[lng], rval[lat] = ra, dec
    return (
        tuple(float(x) for x in step), tuple(float(x) for x in rpix),
        tuple(float(x) for x in rval), float(rota))


def _projection(
        source: str, wcs: astropy.wcs.WCS, coords: Coords
) -> SkyProjection | None:
    """
    Return the projection of a WCS on the pixels of the world
    coordinates found for it (see _grid_of_wcs). None without celestial
    axes, or if the reference pixel is elsewhere on the sky in the WCS
    (see coords_from_header).
    """
    if wcs.wcs.lng < 0:
        return None
    # They are the first two axes, in the orientation of the model
    step, rpix = np.array(coords.step[:2]), np.array(coords.rpix[:2])
    ra, dec, _ = _sky_reference(source, wcs, list(coords.rpix))
    offset = np.hypot(
        ((coords.rval[0] - ra + 180) % 360 - 180) * np.cos(np.radians(dec)),
        coords.rval[1] - dec) * 3600
    if offset > _REFERENCE_TOLERANCE * step.min():
        return None
    keywords = tuple(
        (key, value) for key, value in wcs.celestial.to_header().items()
        if key.startswith(_PROJECTION_KEYWORDS))
    centre = (wcs.wcs.crpix[:2] - 1 - rpix) * step
    matrix = wcs.pixel_scale_matrix[:2, :2] / step
    return SkyProjection(
        keywords, tuple(centre.tolist()),
        tuple(tuple(row) for row in matrix.tolist()))


def _per_axis(
        option: str, value: float | Sequence[float | None] | None, naxis: int
) -> np.ndarray:
    """
    Return a value given for each of naxis axes, or one for all
    (see coords_from_header), as floats: NaN where it is not given.

    Raise ValueError if it has neither one value nor one for each axis.
    """
    if value is None:
        return np.full(naxis, np.nan)
    return np.array(
        [np.nan if x is None else x for x in per_axis(option, value, naxis)],
        float)


def _axis_scale(source: str, wcs: astropy.wcs.WCS, axis: int) -> float:
    """
    Return the factor from the world units of an axis to model units:
    celestial axes stay in degrees (only their steps become arcsec),
    velocity axes become km/s, other axes in units of angle (e.g. the
    position along a slit, OFFSET) become arcsec, and the other axes
    keep their units.
    """
    if axis != wcs.wcs.spec:
        unit = u.Unit(wcs.wcs.cunit[axis])
        celestial = axis in (wcs.wcs.lng, wcs.wcs.lat)
        if not celestial and unit.physical_type == 'angle':
            return unit.to(u.arcsec)
        return 1.0
    return velocity_scale(source, wcs)


def _check_unskewed(source: str, linear: np.ndarray) -> None:
    """
    Raise ValueError if the pixel grid is skewed on the sky: its axes,
    of the linear transformation of the celestial axes (the first two),
    are not perpendicular.
    """
    column_x, column_y = linear[:2, :2].T
    cosine = column_x @ column_y / np.hypot(*column_x) / np.hypot(*column_y)
    if abs(cosine) > _SKEW_TOLERANCE:
        raise InputError(
            f"{source}: the pixel grid is skewed (its axes are not "
            f"perpendicular on the sky), which the model does not support")


def _check_celestial_pairs(
        source: str,
        rpix: np.ndarray,
        rval: np.ndarray,
        lng: int,
        lat: int
) -> None:
    """
    Raise ValueError if the reference pixel, or its value, is given for
    one of the celestial axes alone (NaN: not given): on the sky, either
    axis of a pixel depends on both.
    """
    for name, values in (('rpix', rpix), ('rval', rval)):
        if np.isnan(values[lng]) != np.isnan(values[lat]):
            raise InputError(
                f"{source}: the reference of the celestial axes ({name}) "
                f"must be given for both of them or for neither; it is for "
                f"one")


def _celestial_frame(
        source: str, wcs: astropy.wcs.WCS
) -> astropy.coordinates.BaseCoordinateFrame:
    """Return the celestial frame of a WCS, or raise ValueError."""
    try:
        return astropy.wcs.utils.wcs_to_celestial_frame(wcs)
    except ValueError as e:
        raise InputError(
            f"{source}: the celestial frame of the world coordinates is "
            f"not known: {e}") from None


def _from_icrs(
        source: str, wcs: astropy.wcs.WCS, ra: float, dec: float
) -> tuple[float, float]:
    """
    Return the celestial position (degrees) in the frame of a WCS of a
    position of ICRS.
    """
    frame = _celestial_frame(source, wcs)
    if isinstance(frame, astropy.coordinates.ICRS):
        return ra, dec
    sky = astropy.coordinates.SkyCoord(
        ra, dec, unit='deg', frame='icrs').transform_to(frame)
    return float(sky.spherical.lon.deg), float(sky.spherical.lat.deg)


def _sky_reference(
        source: str, wcs: astropy.wcs.WCS, rpix: list[float]
) -> tuple[float, float, float]:
    """
    Return the RA and Dec (degrees, of ICRS) of the reference pixel of a
    WCS (rpix, from 0, of each axis), and the position angle (degrees,
    north of ICRS through east) of the +y pixel axis there: the mean of
    the directions to the pixels half a pixel along it on each side,
    which leaves out the first order of the curve of the axis on the
    sky.
    """
    frame = _celestial_frame(source, wcs)
    lng, lat = wcs.wcs.lng, wcs.wcs.lat
    half = np.zeros(wcs.naxis)
    half[lat] = 0.5

    def sky(pixel: np.ndarray) -> astropy.coordinates.SkyCoord:
        world = np.ravel(wcs.pixel_to_world_values(*pixel))
        return astropy.coordinates.SkyCoord(
            world[lng], world[lat], unit='deg', frame=frame).icrs
    centre = sky(np.asarray(rpix))
    ahead = centre.position_angle(sky(np.add(rpix, half))).deg
    behind = centre.position_angle(sky(np.subtract(rpix, half))).deg - 180
    rota = ahead + ((behind - ahead + 180) % 360 - 180) / 2
    return (
        float(centre.ra.deg), float(centre.dec.deg),
        float((rota + 180) % 360 - 180))


def _check_uncoupled(
        source: str,
        wcs: astropy.wcs.WCS,
        linear: np.ndarray
) -> None:
    """
    Raise ValueError if a pixel axis other than the celestial pair is
    rotated into another world axis (e.g. velocity varying along x),
    beyond rounding (see _COUPLING_TOLERANCE).
    """
    celestial = {wcs.wcs.lng, wcs.wcs.lat} - {-1}
    coupled = linear.copy()
    for i in celestial:
        for j in celestial:
            coupled[i, j] = 0
    np.fill_diagonal(coupled, 0)
    scale = np.abs(linear).max(axis=1, keepdims=True)
    if np.any(np.abs(coupled) > _COUPLING_TOLERANCE * scale):
        raise InputError(
            f"{source}: the world coordinates couple axes that the model "
            f"keeps independent (e.g. the velocity varies along a spatial "
            f"axis)")
