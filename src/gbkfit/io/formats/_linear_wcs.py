"""
The FITS header of a linear grid that stands for world coordinates of
any kind (of the APE 14 interface of astropy, e.g. the gwcs of an ASDF
file), when they are those of a grid the model represents
(see linear_header).
"""

import astropy.coordinates
import astropy.io.fits
import astropy.units as u
import astropy.wcs
import astropy.wcs.utils
import numpy as np
from astropy.wcs.wcsapi import BaseHighLevelWCS, BaseLowLevelWCS

import gbkfit.units
from gbkfit.config import InputError
from ..spectral import SPECTRAL_UNITS


__all__ = [
    'linear_header'
]


# How far (in pixels) world coordinates of any kind may be from those of
# the grid of the header that stands for them
_LINEAR_TOLERANCE = 1e-3

# The FITS types of axes of velocities of their physical types of
# APE 14, as astropy maps them
_VELOCITY_TYPES = {
    'spect.dopplerVeloc': 'VELO',
    'spect.dopplerVeloc.radio': 'VRAD',
    'spect.dopplerVeloc.opt': 'VOPT',
}


def linear_header(
        source: str,
        wcs: BaseLowLevelWCS | BaseHighLevelWCS,
        shape: tuple[int, ...]
) -> astropy.io.fits.Header:
    """
    Return the FITS header of world coordinates of any kind (of the
    APE 14 interface of astropy, e.g. the gwcs of an ASDF file) of an
    array, if they are those of a grid that the model represents:
    celestial axes of a grid on the plane tangent to the sky, and a
    spectral axis linear in wavelength, frequency or velocity, or in the
    logarithm of the wavelength (WAVE-LOG).

    The header is that of the grid at the centre of the array, and must
    give the pixels of the world coordinates within 1e-3 pixels at its
    corners, the centres of its edges and its centre.

    Parameters
    ----------
    source : str
        The name of the file of the world coordinates, for messages.
    wcs : BaseLowLevelWCS or BaseHighLevelWCS
        The world coordinates.
    shape : tuple of int
        The shape of the array (numpy order).

    Returns
    -------
    Header
        The header.

    Raises
    ------
    ValueError
        If the world coordinates are not of the axes of the array, have
        axes that are not celestial or spectral, or couple the spectral
        axis to others, or are not those of such a grid
        (e.g. distortions, or a spectral axis linear in none of those):
        the array must then be resampled first; or the physical type of
        a spectral axis of velocities does not say their convention.
    """
    low = getattr(wcs, 'low_level_wcs', wcs)
    n = len(shape)
    if low.pixel_n_dim != n or low.world_n_dim != n:
        raise InputError(
            f"{source}: the world coordinates have {low.pixel_n_dim} pixel "
            f"and {low.world_n_dim} world axes; the array has {n}")
    sizes = shape[::-1]
    centre = np.array([(size - 1) / 2 for size in sizes])
    components = low.world_axis_object_components
    classes = low.world_axis_object_classes
    sky = [
        j for j, (key, *_) in enumerate(components)
        if classes[key][0] is astropy.coordinates.SkyCoord]
    linear = astropy.wcs.WCS(naxis=n)
    ctype, cunit = [''] * n, [''] * n
    crval, cd = np.zeros(n), np.zeros((n, n))
    # The world axis of each pixel axis
    axes = [-1] * n
    for j in range(n):
        if j not in sky:
            k = _spectral_pixel_axis(source, low, j)
            axes[k] = j
            ctype[k], cunit[k], crval[k], cd[k, k] = _linear_spectral_axis(
                source, low, j, k, centre, sizes[k])
    if sky:
        pixels, world, plane, steps = _tangent_axes(source, low, sky, centre)
        for i, k in enumerate(pixels):
            axes[k] = world[i]
            ctype[k], cunit[k] = plane.wcs.ctype[i], 'deg'
            crval[k] = plane.wcs.crval[i]
        cd[np.ix_(pixels, pixels)] = steps
        linear.wcs.radesys = plane.wcs.radesys
        linear.wcs.equinox = plane.wcs.equinox
    linear.wcs.ctype = ctype
    linear.wcs.cunit = cunit
    linear.wcs.crval = crval
    linear.wcs.crpix = centre + 1
    linear.wcs.cd = cd
    linear.wcs.set()
    if not _gives_pixels(linear, low, axes, sizes):
        raise InputError(
            f"{source}: the world coordinates are not those of a grid the "
            f"model represents (e.g. they have distortions, or a spectral "
            f"axis linear in none of wavelength, frequency, velocity or log "
            f"wavelength): resample the data first")
    return linear.to_header()


def _spectral_pixel_axis(
        source: str, low: BaseLowLevelWCS, axis: int
) -> int:
    """
    Return the pixel axis along which a world axis of APE 14 coordinates
    varies, which must be one, and the world axis spectral.
    """
    unit = u.Unit(low.world_axis_units[axis])
    if not any(unit.is_equivalent(x) for x in SPECTRAL_UNITS):
        raise InputError(
            f"{source}: the world axis "
            f"{low.world_axis_physical_types[axis]!r} is neither celestial "
            f"nor spectral")
    pixels = np.flatnonzero(low.axis_correlation_matrix[axis])
    if len(pixels) != 1:
        raise InputError(
            f"{source}: the spectral axis varies along more than one pixel "
            f"axis")
    return int(pixels[0])


def _tangent_axes(
        source: str,
        low: BaseLowLevelWCS,
        sky: list[int],
        centre: np.ndarray
) -> tuple[list[int], list[int], astropy.wcs.WCS, np.ndarray]:
    """
    Return the celestial axes of APE 14 coordinates (their world axes
    sky) as those of a grid on the plane tangent to the sky at the
    centre pixel: their two pixel axes, their world axes (longitude and
    latitude), the coordinates of the plane, whose pixels are degrees of
    it, and the steps of the pixel axes on it (by columns).
    """
    correlation = np.asarray(low.axis_correlation_matrix)
    pixels = [int(k) for k in np.flatnonzero(correlation[sky].any(axis=0))]
    if len(sky) != 2 or len(pixels) != 2:
        raise InputError(
            f"{source}: the celestial axes must be two, of two pixel axes")
    components = low.world_axis_object_components
    lon, lat = sorted(sky, key=lambda j: components[j][1])
    frame = low.world_axis_object_classes[components[lon][0]][2]['frame']
    plane = astropy.wcs.utils.celestial_frame_to_wcs(frame, projection='TAN')
    world = _world_values(low, centre)
    plane.wcs.crval = world[lon], world[lat]
    plane.wcs.crpix = 1, 1
    plane.wcs.cdelt = 1, 1
    plane.wcs.set()
    steps = np.zeros((2, 2))
    for i, k in enumerate(pixels):
        half = np.zeros_like(centre)
        half[k] = 0.5
        ends = [_world_values(low, centre + sign * half) for sign in (1, -1)]
        plus, minus = (
            plane.wcs_world2pix([[end[lon], end[lat]]], 0)[0] for end in ends)
        steps[:, i] = plus - minus
    return pixels, [lon, lat], plane, steps


def _gives_pixels(
        linear: astropy.wcs.WCS,
        low: BaseLowLevelWCS,
        axes: list[int],
        sizes: tuple[int, ...]
) -> bool:
    """
    Check whether linear coordinates give the pixels of APE 14 ones
    (whose world axis of each pixel axis is axes) at the corners, the
    centres of the edges and the centre of an array of the given sizes.
    """
    points = np.array(np.meshgrid(*[
        [0, (size - 1) / 2, size - 1] for size in sizes]))
    points = points.reshape(len(sizes), -1)
    world = _world_values(low, points)
    # In the units of the header
    values = [
        world[axis] * u.Unit(low.world_axis_units[axis]).to(unit)
        for axis, unit in zip(axes, linear.world_axis_units)]
    pixels = np.array(linear.world_to_pixel_values(*values))
    return np.allclose(
        pixels.reshape(points.shape), points, rtol=0, atol=_LINEAR_TOLERANCE)


def _world_values(
        low: BaseLowLevelWCS, pixels: np.ndarray
) -> list[np.ndarray]:
    """Return the values of each world axis of APE 14 coordinates."""
    values = low.pixel_to_world_values(*pixels)
    if low.world_n_dim == 1:
        values = [values]
    return [np.asarray(value, dtype=float) for value in values]


def _linear_spectral_axis(
        source: str,
        low: BaseLowLevelWCS,
        axis: int,
        pixel: int,
        centre: np.ndarray,
        size: int
) -> tuple[str, str, float, float]:
    """
    Return the type, unit, value at the centre and step (CTYPE, CUNIT,
    CRVAL and CDELT) of the spectral axis of APE 14 coordinates (world
    axis axis, along the pixel axis pixel), of the kind it is the most
    linear in (see linear_header; e.g. a short axis of log wavelengths
    is nearly linear in wavelength too); its step at the centre for an
    axis of one pixel.
    """
    unit = u.Unit(low.world_axis_units[axis])
    if size > 1:
        points = np.repeat(centre[:, None], size, axis=1)
        points[pixel] = np.arange(size)
        values = _world_values(low, points)[axis]
    else:
        half = np.zeros_like(centre)
        half[pixel] = 0.5
        values = np.array([
            _world_values(low, centre + sign * half)[axis][()]
            for sign in (-1, 1)])
    if unit.is_equivalent(u.m):
        kinds = [('WAVE', values), ('WAVE-LOG', np.log(values))]
    elif unit.is_equivalent(u.Hz):
        kinds = [('FREQ', values)]
    else:
        physical = low.world_axis_physical_types[axis]
        kind = _VELOCITY_TYPES.get(physical)
        if kind is None:
            raise InputError(
                f"{source}: the physical type of its spectral axis of "
                f"velocities, {physical!r}, does not say their convention: "
                f"it must be one of {list(_VELOCITY_TYPES)}")
        kinds = [(kind, values)]
    x = np.arange(len(values)) - (len(values) - 1) / 2
    lines = []
    for kind, y in kinds:
        step, middle = np.polyfit(x, y, 1)
        # The largest distance from the line, in pixels
        distance = np.max(np.abs(y - (middle + step * x))) / abs(step)
        lines.append((distance, kind, step, middle))
    distance, kind, step, middle = min(lines)
    if not distance <= _LINEAR_TOLERANCE:
        raise InputError(
            f"{source}: the spectral axis is linear in none of "
            f"{', '.join(kind for kind, _ in kinds)}: resample the data "
            f"first")
    if kind == 'WAVE-LOG':
        # w = S exp(x / S), with S at the reference pixel
        middle = np.exp(middle)
        step *= middle
    return kind, gbkfit.units.format_unit(unit), float(middle), float(step)
