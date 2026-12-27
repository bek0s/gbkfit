"""
The checks of the options of an observation on the sky
(see ObservationSky): the convention of the velocities of its model, its
offsets, its flux scale, the unit of its model without data, the
sampling of its PSF by the pixels of its model, the beams of its data
against its PSF, and its place and its line against those of its data.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import astropy.units
import numpy as np
from astropy.coordinates import SkyCoord

import gbkfit.units
from gbkfit.config import InputError, config_path, describe_typed_class, warn
from gbkfit.dataset import Dataset
from gbkfit.grid import SpectralAxis, VelocityConvention
from gbkfit.instrument import PSF, Instrument
from gbkfit.io import Beam
from ._data_units import LightUnit

if TYPE_CHECKING:
    from .base import ObservationSky


# The spread (rms along x or y, in pixels of the model) below which a
# PSF sampled at the centres of the pixels of the model is too narrow
# for them: it then smooths the model too little (e.g. a Gaussian of
# 0.4 pixel acts as one of 0.28, with 92% of a point in its pixel for
# 79%)
_MIN_PSF_SPREAD = 0.55


def light_unit(
        unit: str,
        observation: ObservationSky,
        instrument: Instrument
) -> tuple[LightUnit, Beam | None]:
    """
    Return the unit of the light of the model of an observation without
    data, as given (see ObservationSky: unit; data it is made for give
    theirs), and its beam: for a unit per beam, that of the PSF of its
    instrument (see _psf_beam), of each channel of the spectral axis of
    the observation for a PSF that varies; else None.

    Raises
    ------
    ValueError
        If the unit is not a unit, or a unit per beam has no PSF, or one
        without a beam.
    """
    unit = gbkfit.units.parse_unit(unit)
    if gbkfit.units.spatial_unit(unit) != astropy.units.beam:
        return LightUnit(unit), None
    psf = instrument.psf()
    if psf is None:
        raise ValueError(
            f"a unit per beam ({gbkfit.units.format_unit(unit)}) takes the "
            f"beam of the PSF of the instrument, which has none")
    if not psf.varies():
        beam = psf.beam()
        return LightUnit(unit, beam.area()), beam
    velocities, convention = channel_velocities(observation)
    beams = [channel.beam() for channel in psf.at(velocities, convention)]
    beam = Beam(
        np.array([b.bmaj for b in beams]), np.array([b.bmin for b in beams]),
        np.array([b.bpa for b in beams]), velocities)
    return LightUnit(unit, beam.area(), velocities), beam


def check_psf_sampling(observation: ObservationSky, psf: PSF | None) -> None:
    """
    Warn, at the option oversampling (see warn), if the PSF of an
    observation (of each channel, for a PSF that varies), sampled at the
    centres of the pixels of its model
    (see ObservationSky.model_sky_sampling), is narrower than
    _MIN_PSF_SPREAD pixel along x or y: it then smooths the model too
    little. The warning gives the oversampling that resolves it: its
    entries on the sky (see ObservationSky.sky_oversampling) raised by
    the least factor that does.

    Raises
    ------
    ValueError
        If the PSF varies along the spectral axis of an observation
        without one.
    """
    if psf is None:
        return
    pixels, oversampling = observation.model_sky_sampling()
    psfs = psf.at(*channel_velocities(observation)) if psf.varies() else [psf]

    def spread(factor: int) -> float:
        step = tuple(s / (n * factor) for s, n in zip(pixels, oversampling))
        return _psf_spread(psfs, step, observation.rota())

    if spread(1) >= _MIN_PSF_SPREAD:
        return
    factor = _least_factor(lambda f: spread(f) >= _MIN_PSF_SPREAD)
    needed = [
        n * factor if i in observation.sky_oversampling else n
        for i, n in enumerate(observation.oversampling())]
    width = min(min(each.beam()[:2]) for each in psfs)
    pixel = max(s / n for s, n in zip(pixels, oversampling))
    with config_path('oversampling'):
        warn(
            f"PSF of {width:.3g} arcsec (FWHM) too narrow for the pixels of "
            f"the model, of {pixel:.3g} · check the PSF, or raise the "
            f"oversampling to {needed}")


def _psf_spread(
        psfs: Sequence[PSF], step: tuple[float, ...], rota: float
) -> float:
    """
    Return the least spread (rms, in pixels) of PSFs sampled at the
    centres of pixels of a step (x, y; arcsec) and a rotation, along x
    or y.
    """
    spread = math.inf
    for psf in psfs:
        image = np.asarray(psf.asarray(step, rota=rota), dtype=float)
        for profile in (image.sum(axis=0), image.sum(axis=1)):
            total = profile.sum()
            if not total > 0:
                continue
            x = np.arange(len(profile))
            mean = profile @ x / total
            spread = min(spread, math.sqrt(profile @ (x - mean) ** 2 / total))
    return spread


def _least_factor(passes: Callable[[int], bool]) -> int:
    """
    Return the least factor above 1 that passes a test that fails at 1
    and passes from some factor on: doubled until it passes, then
    bisected.
    """
    low, high = 1, 2
    while not passes(high):
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if passes(middle) else (middle, high)
    return high


def channel_velocities(
        observation: ObservationSky
) -> tuple[astropy.units.Quantity, VelocityConvention]:
    """
    Return the velocities of the channels of the spectral axis of an
    observation, and their convention.

    Raises
    ------
    ValueError
        If it has no spectral axis (for a PSF that varies along one).
    """
    spectral = observation.spectral()
    if spectral is None:
        raise ValueError(
            "a PSF that varies along the spectral axis needs an observation "
            "with one")
    velocities = (
        spectral.rval() + spectral.step()
        * (np.arange(spectral.size()) - spectral.rpix())
    ) * astropy.units.km / astropy.units.s
    return velocities, VelocityConvention(
        spectral.rest(), spectral.medium(), spectral.convention())


def check_convention(spectral: SpectralAxis) -> None:
    """
    Raise InputError unless the convention of the velocities of the
    spectral axis of the model of an observation is known: given, or
    that of its rest. No convention is right for all data (radio for HI,
    optical for lines of ionised gas, log for the stars of pPXF; at
    5000 km/s, rotations differ by 3.4% between radio and optical
    velocities, and by 1.7% between either and log ones), so the model
    must say which.
    """
    if spectral.convention() is None and spectral.rest() is None:
        raise InputError(
            "the velocities need their convention: 'radio' for HI, "
            "'optical' for lines of ionised gas, 'log' for the stars of "
            "pPXF, or 'relativistic' (or that of a rest)",
            ['spectral', 'convention'])


def check_offsets(
        offsets: Mapping[str, bool] | None, name: str | None
) -> dict[str, bool]:
    """
    Return the offsets of the frame of an observation (see Observation),
    those it fits, or raise ValueError if they are not position and
    velocity, true or false, or it has some but no name.
    """
    if offsets is None:
        return {}
    if (not isinstance(offsets, Mapping)
            or not set(offsets) <= {'position', 'velocity'}
            or not all(isinstance(v, bool) for v in offsets.values())):
        raise InputError(
            f"these are 'position' and 'velocity', true or false; they are "
            f"{offsets!r}", ['offsets'])
    fitted = {key: True for key, value in offsets.items() if value}
    if fitted and name is None:
        raise InputError(
            "an observation with offsets needs a name, which names their "
            "parameters (e.g. '{name}_dx')", ['name'])
    return fitted


def check_flux_scale(
        flux_scale: str | None,
        observation: ObservationSky,
        name: str | None
) -> None:
    """
    Raise InputError unless a flux scale is one of an observation
    (see ObservationSky.flux_scale_kinds), and the observation has a
    name.
    """
    if flux_scale is None:
        return
    kinds = observation.flux_scale_kinds()
    desc = describe_typed_class(observation.__class__, 'observation')
    if not kinds:
        raise InputError(
            f"{desc} has no data of light (e.g. velocities only): it takes "
            f"no flux scale", ['flux_scale'])
    if flux_scale not in kinds:
        raise InputError(
            f"{desc} takes one of {list(kinds)}; not {flux_scale!r}",
            ['flux_scale'])
    if name is None:
        raise InputError(
            "an observation with a flux scale needs a name, which names its "
            "parameter ('{name}_flux_scale')", ['name'])


def has_correlated_noise(dataset: Dataset) -> bool:
    """Return whether the noise of an item of the data is correlated."""
    return any(
        item.spatial_correlation() is not None
        or item.spectral_correlation() is not None
        for item in dataset.values())


def check_beams(
        beams: Mapping[str, Beam | None],
        instrument: Instrument,
        observation: ObservationSky
) -> None:
    """
    Warn (see warn) if an item of the data has a beam (beams: that of
    each item, by name, or None), and the PSF of the instrument is not
    that beam: the data, of a radio interferometer, are smoothed by
    their beam, a Gaussian, and their light per beam is per it, but the
    PSF smooths the model otherwise. A cube of a beam for each channel
    is checked against the PSF at the point of each (see PSF.at).
    """
    psf = instrument.psf()
    for key, beam in beams.items():
        if beam is None:
            continue
        if beam.spectral is None:
            if psf is not None and psf.varies():
                warn(
                    f"the data ({key}) have one beam, {_beam_text(beam)}, "
                    f"but the PSF of the instrument varies along the "
                    f"spectral axis: the model is smoothed by the PSF, and "
                    f"its light per beam is per beam of the data")
            elif not _is_beam(psf, beam):
                warn(
                    f"the data ({key}) have the beam {_beam_text(beam)}, "
                    f"but the PSF of the instrument is {_psf_text(psf)}: the "
                    f"model is smoothed by the PSF, and its light per beam is "
                    f"per beam of the data")
            continue
        # A beam for each channel, against the PSF at the point of each
        channel_beams = [
            Beam(*values) for values in zip(beam.bmaj, beam.bmin, beam.bpa)]
        psfs = [None] * len(channel_beams)
        if psf is not None:
            try:
                psfs = psf.at(
                    beam.spectral,
                    VelocityConvention.of(observation.grid().coords.spectral))
            except ValueError:
                # Points of the PSF that the spectral axis cannot
                # place; the model says so
                continue
        differ = [
            i for i, (x, y) in enumerate(zip(psfs, channel_beams))
            if not _is_beam(x, y)]
        if differ:
            i = differ[0]
            warn(
                f"the data ({key}) have a beam for each channel, but the PSF "
                f"of the instrument is another at {len(differ)} of their "
                f"{len(channel_beams)} channels: e.g. at "
                f"{gbkfit.units.format_quantity(beam.spectral[i])}, the beam "
                f"{_beam_text(channel_beams[i])} and the PSF "
                f"{_psf_text(psfs[i])}; the model is smoothed by the PSF, "
                f"and its light per beam is per beam of the data")


def _is_beam(psf: PSF | None, beam: Beam) -> bool:
    """
    Return whether a PSF is a beam (of one channel): a Gaussian of its
    axes, and of its angle unless it is round.
    """
    own = None if psf is None else psf.exact_beam()
    if own is None:
        return False
    return bool(np.allclose(
        (beam.bmaj, beam.bmin), (own.bmaj, own.bmin), rtol=1e-3, atol=0)
        and (np.isclose(beam.bmaj, beam.bmin, rtol=1e-3)
             or abs((beam.bpa - own.bpa + 90) % 180 - 90) < 0.1))


def _beam_text(beam: Beam) -> str:
    """A beam (of one channel), in messages."""
    return f"{beam.bmaj:g} x {beam.bmin:g} arcsec at {beam.bpa:g} deg"


def _psf_text(psf: PSF | None) -> str:
    """A PSF, in messages: its beam, if it is a Gaussian."""
    if psf is None:
        return "none (a point)"
    if (own := psf.exact_beam()) is not None:
        return f"the beam {_beam_text(own)}"
    return f"of type {psf.type()!r}, not a Gaussian"


def warn_other_field(
        given: Mapping[str, Any], own: Mapping[str, Any]
) -> None:
    """
    Warn, at its option, of the place on the sky given to an observation
    that is made for data of another, of which its field has nothing
    (e.g. that of another galaxy): the rest of its options, its PSF and
    its LSF, are then likely not of these data either.

    Parameters
    ----------
    given : Mapping
        The options of the grid as given (see GRID_OPTIONS).
    own : Mapping
        Those of the observation, of its data.
    """
    places = [options.get('rval') for options in (given, own)]
    # (0, 0: the place of data that do not say theirs)
    if any(np.size(place) != 2 or not np.any(place) for place in places):
        return
    there, here = (SkyCoord(*place, unit='deg') for place in places)
    away = there.separation(here).to_value('arcsec')
    if away > _reach(given) + _reach(own):
        with config_path('rval'):
            warn(f"{_angle(away)} from the data, another field · check its "
                 f"PSF and LSF, or leave its place out")


def _reach(options: Mapping[str, Any]) -> float:
    """
    Return how far the field of a grid goes from its reference pixel
    (arcsec), of its options; 0 without a size.
    """
    if options.get('size') is None:
        return 0.0
    size = np.broadcast_to(options['size'], 2)
    step = np.broadcast_to(
        1.0 if options.get('step') is None else options['step'], 2)
    rpix = size / 2 - 0.5 if options.get('rpix') is None \
        else np.broadcast_to(options['rpix'], 2)
    return float(np.hypot(*(
        np.maximum(np.abs(rpix), np.abs(size - 1 - rpix)) * np.abs(step))))


def _angle(arcsec: float) -> str:
    """Return an angle on the sky in words, of its size."""
    for unit, size in (('deg', 3600), ('arcmin', 60)):
        if arcsec >= size:
            return f"{arcsec / size:.3g} {unit}"
    return f"{arcsec:.3g} arcsec"


def warn_other_line(
        given: SpectralAxis | None, own: SpectralAxis | None
) -> None:
    """
    Warn, at its option, of the rest of the spectral axis given to an
    observation that is made for data of another line (see
    warn_other_field).
    """
    rests = [None if axis is None else axis.rest() for axis in (given, own)]
    if any(rest is None for rest in rests):
        return
    there, here = (
        rest.to_value(astropy.units.um, astropy.units.spectral())
        for rest in rests)
    # (more than a line in air is from the same in vacuum)
    if abs(there / here - 1) > 1e-3:
        with config_path('spectral', 'rest'):
            warn(f"{there:.6g} um, but the data are at {here:.6g} um, "
                 f"another line · check its PSF and LSF, or leave it out")
