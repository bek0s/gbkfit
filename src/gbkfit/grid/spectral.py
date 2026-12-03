"""
The spectral axes of grids: their channels, of velocities of a
convention, and what light is at each velocity: the rest wavelength or
frequency that the velocities refer to, the medium of the wavelengths,
and the rest frame.
"""

import dataclasses
import enum
import typing
from collections.abc import Callable
from typing import Annotated, Any, TypeAlias

import astropy.constants
import astropy.units
import numpy as np
import numpy.typing as npt
from annotated_types import Gt
from pydantic import PositiveInt

import gbkfit.units
from gbkfit.config import (
    BasicParser, LabelledEnum, QuantityOrText, Serializable, Unit,
    UnitKinds, check_options, plain_values)
from gbkfit.constants import C_KMS, C_MS

if typing.TYPE_CHECKING:
    from .coords import Grid, SpectralCoords


__all__ = [
    'DopplerConvention',
    'Medium',
    'Rest',
    'RestFrame',
    'RestValue',
    'SpectralAxis',
    'SpectralKind',
    'VelocityConvention',
    'air_refractive_index',
    'doppler',
    'make_convention',
    'make_frame',
    'make_medium',
    'make_rest',
    'rest_of_convention',
    'spectral_axis_parser',
    'spectral_unit',
    'vacuum_wavelength'
]


_KMS = astropy.units.km / astropy.units.s


class DopplerConvention(LabelledEnum):
    """
    The velocity conventions of spectral axes (see VelocityConvention).
    """
    OPTICAL = 'optical', 'Optical'
    LOG = 'log', 'Logarithmic (as pPXF)'
    RADIO = 'radio', 'Radio'
    RELATIVISTIC = 'relativistic', 'Relativistic'


class Medium(LabelledEnum):
    """The media of the wavelengths of spectral axes."""
    VACUUM = 'vacuum', 'Vacuum'
    AIR = 'air', 'Air'


class RestFrame(LabelledEnum):
    """The rest frames of spectral axes."""
    TOPOCENTRIC = 'topocentric', 'Topocentric (observer)'
    GEOCENTRIC = 'geocentric', 'Geocentric'
    BARYCENTRIC = 'barycentric', 'Barycentric'
    HELIOCENTRIC = 'heliocentric', 'Heliocentric'
    LSRK = 'lsrk', 'Kinematic LSR (LSRK)'
    LSRD = 'lsrd', 'Dynamical LSR (LSRD)'
    GALACTOCENTRIC = 'galactocentric', 'Galactocentric'
    LOCAL_GROUP = 'local_group', 'Local Group'
    CMB_DIPOLE = 'cmb_dipole', 'CMB dipole'
    SOURCE = 'source', 'Rest frame of the source'


class SpectralKind(LabelledEnum):
    """The kinds of the spectral axes of data: what their values are."""
    WAVELENGTH = 'wavelength', 'Wavelengths in vacuum'
    AIR_WAVELENGTH = 'air_wavelength', 'Wavelengths in air'
    LOG_WAVELENGTH = 'log_wavelength', 'Logarithmic wavelengths in vacuum'
    LOG_AIR_WAVELENGTH = 'log_air_wavelength', 'Logarithmic wavelengths in air'
    FREQUENCY = 'frequency', 'Frequencies'
    RADIO_VELOCITY = 'radio_velocity', 'Radio velocities'
    OPTICAL_VELOCITY = 'optical_velocity', 'Optical velocities'


# A rest wavelength or frequency, e.g. '6562.8 Angstrom' (see make_rest)
RestValue: TypeAlias = Annotated[QuantityOrText, UnitKinds(
    wavelength=('Angstrom', 'nm', 'um', 'm'),
    frequency=('Hz', 'MHz', 'GHz'))]

# The rest of a spectral axis, if any
Rest: TypeAlias = RestValue | None


def make_rest(value: Rest) -> astropy.units.Quantity | None:
    """
    Make the rest wavelength or frequency of a spectral axis.

    Parameters
    ----------
    value : str or Quantity or None
        The rest, with units (e.g. '6562.8 Angstrom',
        '1420.405752 MHz').

    Returns
    -------
    Quantity or None
        The rest, in m or Hz, or None for None.

    Raises
    ------
    ValueError
        If the value is not a positive wavelength or frequency.
    """
    if value is None:
        return None
    error = ValueError(
        f"the rest of a spectral axis must be a positive wavelength or "
        f"frequency with units (e.g. '6562.8 Angstrom'); it is {value!r}")
    try:
        rest = gbkfit.units.parse_quantity(value) if isinstance(value, str) \
            else astropy.units.Quantity(value)
    except (TypeError, ValueError) as e:
        raise error from e
    for unit in (astropy.units.m, astropy.units.Hz):
        if rest.unit.is_equivalent(unit) and rest.isscalar and rest.value > 0:
            return rest.to(unit)
    raise error


def make_convention(
        convention: str | None, rest: astropy.units.Quantity | None
) -> DopplerConvention | None:
    """
    Make the convention of the velocities of a spectral axis of the
    given rest (see make_rest and VelocityConvention).

    The conventions of each rest:

    - a rest wavelength w0: 'optical', c (w / w0 - 1), the default, or
      'log', c ln(w / w0) (exactly linear on an axis uniform in ln w,
      as FITS WAVE-LOG);
    - a rest frequency f0: 'radio', c (1 - f / f0);
    - no rest: any of DopplerConvention, each of which maps velocities
      to 1 + z by itself; none if not given (relativistic too, or an
      axis that is not spectral).

    Parameters
    ----------
    convention : str or None
        The convention, if given.
    rest : Quantity or None
        The rest of the spectral axis.

    Returns
    -------
    DopplerConvention or None
        The convention.

    Raises
    ------
    ValueError
        If the convention is not one of those of the rest.
    """
    if rest is None:
        allowed, default = (None, *DopplerConvention), None
    elif rest.unit.is_equivalent(astropy.units.m):
        allowed = (DopplerConvention.OPTICAL, DopplerConvention.LOG)
        default = DopplerConvention.OPTICAL
    else:
        allowed = (DopplerConvention.RADIO,)
        default = DopplerConvention.RADIO
    convention = default if convention is None else convention
    if convention not in allowed:
        of = 'without a rest' if rest is None else f"of the rest {rest}"
        raise ValueError(
            f"the convention of the velocities {of} must be one of "
            f"{[c.value for c in allowed if c is not None]}; it is "
            f"'{convention}'")
    return None if convention is None else DopplerConvention(convention)


def make_medium(
        medium: str | None, rest: astropy.units.Quantity | None
) -> Medium | None:
    """
    Make the medium of the wavelengths of a spectral axis of optical
    velocities, those of the given rest (see make_rest).

    Parameters
    ----------
    medium : str or None
        One of Medium; vacuum by default.
    rest : Quantity or None
        The rest of the spectral axis.

    Returns
    -------
    Medium or None
        The medium, or None without a rest wavelength.

    Raises
    ------
    ValueError
        If the medium is not one of those, or there is a medium without
        a rest wavelength.
    """
    if rest is None or rest.unit != astropy.units.m:
        if medium is not None:
            raise ValueError(
                f"only the wavelengths of a rest wavelength have a medium; "
                f"the rest is {rest}")
        return None
    if medium is None:
        return Medium.VACUUM
    if medium not in Medium:
        raise ValueError(
            f"the medium must be one of {[m.value for m in Medium]}; it is "
            f"{medium!r}")
    return Medium(medium)


def make_frame(frame: str | None) -> RestFrame | None:
    """
    Make the rest frame of the velocities of a spectral axis.

    Parameters
    ----------
    frame : str or None
        One of RestFrame, if known.

    Returns
    -------
    RestFrame or None
        The rest frame, if known.

    Raises
    ------
    ValueError
        If the frame is not one of RestFrame.
    """
    if frame is None:
        return None
    if frame not in RestFrame:
        raise ValueError(
            f"the rest frame must be one of {[f.value for f in RestFrame]}; "
            f"it is {frame!r}")
    return RestFrame(frame)


def doppler(velocity: float | np.ndarray) -> float | np.ndarray:
    """
    Return the Doppler factor of a radial velocity: the 1 + z of its
    light, sqrt((1 + v / c) / (1 - v / c)).

    Parameters
    ----------
    velocity : float or ndarray
        The radial velocity (km/s, relativistic).

    Returns
    -------
    float or ndarray
        The Doppler factor.
    """
    beta = velocity / C_KMS
    return np.sqrt((1 + beta) / (1 - beta))


def air_refractive_index(wavelength: float) -> float:
    """
    Return the refractive index of standard air at a wavelength in
    vacuum (m), as the IAU adopted it (Morton 2000, ApJS 130, 403, eq.
    8; from Edlen 1966 and Birch & Downs 1994): air wavelengths are
    those in vacuum over it.

    Parameters
    ----------
    wavelength : float
        The wavelength in vacuum (m).

    Returns
    -------
    float
        The refractive index.

    Raises
    ------
    ValueError
        Below 2000 Angstrom, where air wavelengths are not used.
    """
    if not wavelength >= 2e-7:
        raise ValueError(
            f"wavelengths in air are used above 2000 Angstrom only; a line "
            f"is at {wavelength * 1e10:.1f} Angstrom (in vacuum)")
    # The wavenumber (1 / um), squared
    s2 = (1e-6 / wavelength) ** 2
    return 1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2)


def vacuum_wavelength(air: float) -> float:
    """
    Return the wavelength in vacuum of one in air.

    It is the inverse of dividing by air_refractive_index, by fixed
    point (the refractive index of air changes by about 1e-9 between the
    two, so that three steps leave rounding).

    Parameters
    ----------
    air : float
        The wavelength in air (m).

    Returns
    -------
    float
        The wavelength in vacuum (m).

    Raises
    ------
    ValueError
        Below 2000 Angstrom (see air_refractive_index).
    """
    vacuum = air
    for _ in range(3):
        vacuum = air * air_refractive_index(vacuum)
    return vacuum


def rest_of_convention(
        rest: astropy.units.Quantity | None,
        medium: str | None,
        convention: str
) -> tuple[astropy.units.Quantity | None, Medium | None]:
    """
    Return the rest of a line for velocities of a convention
    (see make_convention), and the medium of its wavelength: a rest
    wavelength for optical or log velocities (c / f0 in vacuum, of a
    rest frequency f0), a rest frequency for radio ones (c over the rest
    wavelength in vacuum), and none for relativistic ones, which have no
    rest.

    Parameters
    ----------
    rest : Quantity or None
        The rest (see make_rest).
    medium : str or None
        The medium of the wavelength of a rest wavelength
        (see make_medium).
    convention : str
        The convention.

    Returns
    -------
    Quantity or None
        The rest, in m or Hz.
    Medium or None
        The medium of its wavelength, or None for a frequency or no
        rest.
    """
    if rest is None or convention == DopplerConvention.RELATIVISTIC:
        return None, None
    is_wavelength = rest.unit.is_equivalent(astropy.units.m)
    if convention == DopplerConvention.RADIO:
        if not is_wavelength:
            return rest, None
        wavelength = rest.to_value(astropy.units.m)
        if medium == Medium.AIR:
            wavelength = vacuum_wavelength(wavelength)
        return (wavelength * astropy.units.m).to(
            astropy.units.Hz, astropy.units.spectral()), None
    if is_wavelength:
        return rest, None if medium is None else Medium(medium)
    return rest.to(astropy.units.m, astropy.units.spectral()), Medium.VACUUM


# A function of a rest wavelength or frequency (Quantity) to the astropy
# equivalency of velocities and wavelengths or frequencies
_RestEquivalency: TypeAlias = Callable[
    [astropy.units.Quantity], astropy.units.Equivalency]


def _log_equivalency(
        rest: astropy.units.Quantity
) -> astropy.units.Equivalency:
    """
    Return the astropy equivalency of log velocities (km/s; v = c ln D)
    and wavelengths or frequencies, of a rest wavelength or frequency.
    """
    wavelength = rest.to_value(astropy.units.m, astropy.units.spectral())
    return astropy.units.Equivalency([
        (_KMS, astropy.units.m,
         lambda v: wavelength * np.exp(v / C_KMS),
         lambda w: C_KMS * np.log(w / wavelength)),
        (_KMS, astropy.units.Hz,
         lambda v: C_MS / (wavelength * np.exp(v / C_KMS)),
         lambda f: C_KMS * np.log(C_MS / (f * wavelength)))],
        'doppler_log')


@dataclasses.dataclass(frozen=True)
class _Formulas:
    """
    The formulas of a convention of velocities (see VelocityConvention):
    the 1 + z of the light at velocities of the axis (factor, D(v);
    km/s), the velocities of light of 1 + z (velocity, v(D)), d ln D /
    dv (log_slope; 1 / (km/s)), and the astropy equivalency of a rest
    (equivalency).
    """
    factor: Callable[[np.ndarray], np.ndarray]
    velocity: Callable[[np.ndarray], np.ndarray]
    log_slope: Callable[[np.ndarray], np.ndarray]
    equivalency: _RestEquivalency


# The formulas of each convention (those of relativistic are also those
# of none; relativistic velocities have no rest)
_FORMULAS = {
    DopplerConvention.OPTICAL: _Formulas(
        factor=lambda v: 1 + v / C_KMS,
        velocity=lambda d: C_KMS * (d - 1),
        log_slope=lambda v: 1 / (C_KMS + v),
        equivalency=astropy.units.doppler_optical),
    DopplerConvention.LOG: _Formulas(
        factor=lambda v: np.exp(v / C_KMS),
        velocity=lambda d: C_KMS * np.log(d),
        log_slope=lambda v: np.full_like(v, 1 / C_KMS),
        equivalency=_log_equivalency),
    DopplerConvention.RADIO: _Formulas(
        factor=lambda v: 1 / (1 - v / C_KMS),
        velocity=lambda d: C_KMS * (1 - 1 / d),
        log_slope=lambda v: 1 / (C_KMS - v),
        equivalency=astropy.units.doppler_radio),
    DopplerConvention.RELATIVISTIC: _Formulas(
        factor=doppler,
        velocity=lambda d: C_KMS * (d ** 2 - 1) / (d ** 2 + 1),
        log_slope=lambda v: 1 / (C_KMS * (1 - (v / C_KMS) ** 2)),
        equivalency=astropy.units.doppler_relativistic)}


class VelocityConvention:
    """
    The convention of the velocities of a spectral axis, with the rest
    they refer to and the medium of its wavelengths
    (see SpectralCoords): which light is at each velocity. A velocity v
    of the axis is that of light of 1 + z = D (its wavelength over the
    rest wavelength, or the rest frequency over its frequency), by the
    convention:

    - 'optical' (of a rest wavelength, if any): v = c (D - 1);
    - 'log' (of a rest wavelength, if any; an axis uniform in ln w, as
      FITS WAVE-LOG and pPXF): v = c ln D;
    - 'radio' (of a rest frequency, if any): v = c (1 - 1 / D);
    - 'relativistic' or none (without a rest): v = c (D^2 - 1) /
      (D^2 + 1).

    None needs the rest to map velocities to D; wavelengths and
    frequencies do (e.g. of lines of other rests).

    The wavelengths of the axis and of its rest are in its medium, its
    frequencies in vacuum: the refractive index of air is taken at the
    rest wavelength (it changes by about 1e-8 across 1000 km/s).

    Parameters
    ----------
    rest : Quantity, optional
        The rest wavelength or frequency (see make_rest).
    medium : str, optional
        The medium of the wavelengths of a rest wavelength
        (see make_medium).
    convention : str, optional
        The convention of the velocities of the rest
        (see make_convention).

    Raises
    ------
    ValueError
        If the convention or the medium is not one of those of the rest.
    """

    @classmethod
    def of(cls, spectral: SpectralCoords | None) -> VelocityConvention:
        """
        Return the convention of velocities (of none known, without a
        rest).

        Parameters
        ----------
        spectral : SpectralCoords or None
            What the velocities are (see Coords), if known.

        Returns
        -------
        VelocityConvention
            The convention.
        """
        if spectral is None:
            return cls()
        return cls(spectral.rest, spectral.medium, spectral.convention)

    def __init__(
            self,
            rest: astropy.units.Quantity | None = None,
            medium: str | None = None,
            convention: str | None = None
    ):
        self._name = make_convention(convention, rest)
        self._medium = make_medium(medium, rest)
        self._rest = rest
        self._formulas = _FORMULAS[
            self._name or DopplerConvention.RELATIVISTIC]
        # The rest frequency (Hz, in vacuum), and the rest wavelength
        # (m, in the medium; of a rest frequency, in vacuum)
        self._rest_frequency = self._rest_wavelength = None
        if rest is not None:
            self._rest_frequency = rest.to_value(
                astropy.units.Hz, astropy.units.spectral())
            self._rest_wavelength = rest.to_value(
                astropy.units.m, astropy.units.spectral())
            if self._medium == Medium.AIR:
                self._rest_frequency /= air_refractive_index(
                    self._rest_wavelength)

    def __eq__(self, other: object) -> bool:
        # A convention is its value: its name, its medium and the light
        # of its rest
        return isinstance(other, VelocityConvention) \
            and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        rest = None if self._rest is None \
            else gbkfit.units.format_quantity(self._rest)
        medium = None if self._medium is None else self._medium.value
        name = None if self._name is None else self._name.value
        return (
            f"VelocityConvention(rest={rest!r}, medium={medium!r}, "
            f"convention={name!r})")

    def _key(
            self
    ) -> tuple[DopplerConvention | None, Medium | None, float | None]:
        """Return what makes it the convention it is."""
        return self._name, self._medium, self._rest_frequency

    def name(self) -> DopplerConvention | None:
        """
        Return its name, if given (None: relativistic too).
        """
        return self._name

    def rest(self) -> astropy.units.Quantity | None:
        """Return the rest of the velocities, if any."""
        return self._rest

    def factor(self, velocity: npt.ArrayLike) -> np.ndarray:
        """
        Return the 1 + z of the light at velocities of the axis.

        Parameters
        ----------
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The 1 + z of each.
        """
        return self._formulas.factor(np.asarray(velocity, dtype=float))

    def velocity(self, factor: npt.ArrayLike) -> np.ndarray:
        """
        Return the velocities of the axis of light of 1 + z.

        Parameters
        ----------
        factor : array_like
            The 1 + z of the light.

        Returns
        -------
        ndarray
            The velocities of the axis (km/s).
        """
        return self._formulas.velocity(np.asarray(factor, dtype=float))

    def log_slope(self, velocity: npt.ArrayLike) -> np.ndarray:
        """
        Return d ln D / dv at velocities of the axis: the relative
        change of the wavelength (or of the frequency, with the sign
        changed) per km/s of the axis.

        Parameters
        ----------
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The slope at each (1 / (km/s)).
        """
        return self._formulas.log_slope(np.asarray(velocity, dtype=float))

    def stretch(self, velocity: npt.ArrayLike) -> np.ndarray:
        """
        Return the km/s of the axis that a km/s of motion (in the frame
        of the light) spans at velocities of the axis: 1 + v / c
        (optical), 1 (log), 1 - v / c (radio), or 1 - (v / c)^2
        (relativistic).

        Parameters
        ----------
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The stretch at each.
        """
        return 1 / (C_KMS * self.log_slope(velocity))

    def span(
            self, width: astropy.units.Quantity, velocity: npt.ArrayLike
    ) -> np.ndarray:
        """
        Return the km/s of the axis that a width of the light (e.g. of
        an LSF) spans at velocities of the axis.

        The width is in km/s of the light (c dw / w at its wavelength w;
        c / R for a resolving power R), or in a unit of wavelength or of
        frequency (e.g. Angstrom, or kHz; any unit of the spectrum, of
        the light there). Either is a relative width of the light, dw /
        w (or df / f), which spans dw / w / log_slope km/s of the axis:
        the same along an axis of optical velocities for a width in
        wavelength, of radio velocities for one in frequency, and of log
        velocities for one in km/s.

        Parameters
        ----------
        width : Quantity
            The width.
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The km/s of the axis.

        Raises
        ------
        ValueError
            If the width is not in km/s or in a unit of the spectrum, or
            is in a unit of the spectrum and the axis has no rest.
        """
        v = np.asarray(velocity, dtype=float)
        unit = width.unit
        if unit.is_equivalent(_KMS):
            relative = width.to_value(_KMS) / C_KMS
        elif unit.is_equivalent(astropy.units.m, astropy.units.spectral()):
            # The light at the velocities, in the unit of the width
            # (e.g. its frequency, for a width in kHz)
            light = (self.wavelength(v) * astropy.units.m).to_value(
                unit, astropy.units.spectral())
            relative = width.value / light
        else:
            raise ValueError(
                f"a width of the light is in km/s, or in a unit of "
                f"wavelength or of frequency; it is in '{unit}'")
        return relative / self.log_slope(v)

    def frequency(self, velocity: npt.ArrayLike) -> np.ndarray:
        """
        Return the frequencies (Hz, in vacuum) at velocities of the
        axis.

        Parameters
        ----------
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The frequencies.

        Raises
        ------
        ValueError
            If the axis has no rest.
        """
        return self._require_rest(self._rest_frequency) \
            / self.factor(velocity)

    def wavelength(self, velocity: npt.ArrayLike) -> np.ndarray:
        """
        Return the wavelengths (m; in the medium of a rest wavelength,
        in vacuum of a rest frequency) at velocities of the axis.

        Parameters
        ----------
        velocity : array_like
            The velocities of the axis (km/s).

        Returns
        -------
        ndarray
            The wavelengths.

        Raises
        ------
        ValueError
            If the axis has no rest.
        """
        return self._require_rest(self._rest_wavelength) \
            * self.factor(velocity)

    def velocity_at(self, frequency: npt.ArrayLike) -> np.ndarray:
        """
        Return the velocities of the axis (km/s) at frequencies (Hz, in
        vacuum).

        Parameters
        ----------
        frequency : array_like
            The frequencies (Hz).

        Returns
        -------
        ndarray
            The velocities.

        Raises
        ------
        ValueError
            If the axis has no rest.
        """
        return self.velocity(
            self._require_rest(self._rest_frequency)
            / np.asarray(frequency, dtype=float))

    def equivalency(self) -> astropy.units.Equivalency:
        """
        Return the astropy equivalency between the velocities of the
        axis and wavelengths or frequencies (those of the rest, ignoring
        the medium: e.g. the points of a table of a varying PSF).

        Returns
        -------
        Equivalency
            The equivalency.

        Raises
        ------
        ValueError
            If the axis has no rest.
        """
        return self._formulas.equivalency(self._require_rest(self._rest))

    def _require_rest[T](self, value: T) -> T:
        """Return a value of the rest, or raise if the axis has none."""
        if self._rest is None:
            raise ValueError(
                "velocities and wavelengths or frequencies are converted "
                "with the rest of the spectral axis (its option rest, or "
                "that of the data), which is not given")
        return value


def spectral_unit(unit: str) -> str:
    """
    Return a unit of a spectral axis (see SpectralAxis, option unit) as
    gbkfit writes units (see gbkfit.units.format_unit; e.g. 'km s-1'
    for 'km/s').

    Parameters
    ----------
    unit : str
        The unit.

    Returns
    -------
    str
        The text of the unit.

    Raises
    ------
    ValueError
        If it is not a unit of velocities, wavelengths or frequencies.
    """
    parsed = gbkfit.units.parse_unit(unit)
    if not any(parsed.is_equivalent(of) for of in (
            _KMS, astropy.units.m, astropy.units.Hz)):
        raise ValueError(
            f"the unit of a spectral axis is of velocities, wavelengths or "
            f"frequencies (e.g. 'km/s', 'Angstrom' or 'MHz'); it is "
            f"{unit!r}")
    return gbkfit.units.format_unit(parsed)


class SpectralAxis(Serializable):
    """
    The spectral axis of an observation or of data: its channels, of
    velocities (km/s) of a convention, and what light is at each
    velocity (see VelocityConvention). The options not given are those
    of the data, or the defaults of the observation.

    Parameters
    ----------
    size : int, optional
        The number of channels.
    step : float, optional
        The width of the channels (km/s).
    rpix : float, optional
        The reference channel (from 0); by default, the centre.
    rval : float, optional
        The velocity at the reference channel (km/s).
    convention : DopplerConvention, optional
        The convention of the velocities (see make_convention); that of
        the rest by default.
    rest : str or Quantity, optional
        The rest wavelength or frequency of the velocities
        (see make_rest): where the wavelengths or frequencies of the
        channels are needed (e.g. of lines of other rests, or of the
        medium air).
    medium : Medium, optional
        The medium of the wavelengths of a rest wavelength
        (see make_medium).
    frame : RestFrame, optional
        The rest frame of the velocities: velocities of one galaxy in
        two frames differ (by up to some 30 km/s), which a joint fit of
        them must know.
    kind : SpectralKind, optional
        What the values of the spectral axis of data are
        (e.g. 'air_wavelength', linear wavelengths in air), where their
        file does not say (e.g. a FITS header of CTYPE3 = 'WAVELENGTH',
        which FITS does not define, as CALIFA writes): data whose file
        does not say are not read without it.
    unit : str, optional
        The unit of the spectral axis of data, where their file gives
        none or one that is not valid (e.g. 'KMS'): e.g. 'km/s' or
        'Angstrom'.

    Raises
    ------
    ValueError
        If size is not a positive integer, step is not positive, or the
        rest, the medium, the convention, the frame or the kind is not
        valid.
    """

    config_titles = dict(
        size='Channels',
        step='Channel width',
        rpix='Reference channel',
        rval='Reference velocity',
        convention='Velocity convention',
        rest='Rest',
        medium='Medium',
        frame='Rest frame',
        kind='Axis kind',
        unit='Spectral unit')

    @classmethod
    def of(cls, grid: Grid) -> SpectralAxis:
        """
        Return the spectral axis of a grid.

        Parameters
        ----------
        grid : Grid
            The grid.

        Returns
        -------
        SpectralAxis
            Its spectral axis.

        Raises
        ------
        ValueError
            If the grid has no spectral axis.
        """
        axis = grid.spectral()
        coords = axis.coords
        known = {} if coords.spectral is None else dict(
            convention=coords.spectral.convention,
            rest=coords.spectral.rest, medium=coords.spectral.medium,
            frame=coords.spectral.frame)
        return cls(
            size=axis.size[0], step=coords.step[0], rpix=coords.rpix[0],
            rval=coords.rval[0], **known)

    def dump(self) -> dict[str, Any]:
        options = dict(
            size=self._size, step=self._step, rpix=self._rpix,
            rval=self._rval, convention=self._convention,
            rest=None if self._rest is None
            else gbkfit.units.format_quantity(self._rest),
            medium=self._medium, frame=self._frame, kind=self._kind,
            unit=self._unit)
        return plain_values(
            {k: v for k, v in options.items() if v is not None})

    def __init__(
            self,
            size: PositiveInt | None = None,
            step: Annotated[float, Gt(0), Unit('km/s')] | None = None,
            rpix: float | None = None,
            rval: Annotated[float, Unit('km/s')] | None = None,
            convention: DopplerConvention | None = None,
            rest: Rest = None,
            medium: Medium | None = None,
            frame: RestFrame | None = None,
            kind: SpectralKind | None = None,
            unit: str | None = None
    ):
        check_options(SpectralAxis.__init__, locals())
        self._rest = make_rest(rest)
        # The medium and the convention are checked against the rest,
        # and kept as given (not with the defaults of the rest)
        make_medium(medium, self._rest)
        make_convention(convention, self._rest)
        self._size = None if size is None else int(size)
        self._step = None if step is None else float(step)
        self._rpix = None if rpix is None else float(rpix)
        self._rval = None if rval is None else float(rval)
        self._convention = _member(DopplerConvention, convention)
        self._medium = _member(Medium, medium)
        self._frame = _member(RestFrame, frame)
        self._kind = _member(SpectralKind, kind)
        self._unit = None if unit is None else spectral_unit(unit)

    def __eq__(self, other: object) -> bool:
        # An axis is its options, those given
        return isinstance(other, SpectralAxis) and self.dump() == other.dump()

    def __hash__(self) -> int:
        return hash(tuple(self.dump().items()))

    def size(self) -> int | None:
        """Return the number of channels, if given."""
        return self._size

    def step(self) -> float | None:
        """Return the width of the channels (km/s), if given."""
        return self._step

    def rpix(self) -> float | None:
        """Return the reference channel, if given."""
        return self._rpix

    def rval(self) -> float | None:
        """
        Return the velocity at the reference channel (km/s), if given.
        """
        return self._rval

    def convention(self) -> DopplerConvention | None:
        """Return the convention of the velocities, if given."""
        return self._convention

    def rest(self) -> astropy.units.Quantity | None:
        """Return the rest of the velocities (m or Hz), if given."""
        return self._rest

    def medium(self) -> Medium | None:
        """Return the medium of the wavelengths, if given."""
        return self._medium

    def frame(self) -> RestFrame | None:
        """Return the rest frame of the velocities, if given."""
        return self._frame

    def kind(self) -> SpectralKind | None:
        """
        Return what the values of the spectral axis of data are, where
        their file does not say (see SpectralKind), if given.
        """
        return self._kind

    def unit(self) -> str | None:
        """
        Return the unit of the spectral axis of data, where their file
        gives none or one that is not valid, if given.
        """
        return self._unit

    def given(self) -> tuple[str, ...]:
        """Return the names of its options that are given."""
        return tuple(self.dump())

    def replaced(self, other: SpectralAxis) -> SpectralAxis:
        """Return it with the options that another one gives instead."""
        return SpectralAxis(**self.dump() | other.dump())


def _member[E: enum.Enum](enum_type: type[E], value: Any) -> E | None:
    """Return the member of an enum of a value, or None for None."""
    return None if value is None else enum_type(value)


spectral_axis_parser = BasicParser(SpectralAxis)
