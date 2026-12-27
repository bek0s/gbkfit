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
from typing import Annotated, Any, Literal, TypeAlias

import astropy.units
import numpy as np
import numpy.typing as npt
from annotated_types import Gt
from pydantic import PositiveInt

import gbkfit.units
from gbkfit.config import (
    BasicParser, LabelledEnum, QuantityOrText, Serializable, Unit,
    UnitKinds, check_options, config_path, plain_values)
from gbkfit.constants import C_KMS, C_MS

if typing.TYPE_CHECKING:
    from .coords import Grid, SpectralCoords


__all__ = [
    'AIR_MIN_WAVELENGTH',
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
    'light_speed_problem',
    'make_convention',
    'make_frame',
    'make_medium',
    'make_rest',
    'rest_frequency',
    'rest_of_convention',
    'spectral_axis_parser',
    'spectral_unit',
    'vacuum_wavelength'
]


_KMS = astropy.units.km / astropy.units.s

# The least wavelength (m) given in air: below it, wavelengths are in
# vacuum (see air_refractive_index)
AIR_MIN_WAVELENGTH = 2e-7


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
    - 'relativistic' (of a rest wavelength or frequency, if any, as
      FITS VELO), or none (without a rest): v = c (D^2 - 1) / (D^2 + 1).

    No convention needs the rest to map velocities to D; wavelengths and
    frequencies need it (e.g. of lines of other rests).

    The systemic velocities of the components of a model are
    relativistic whatever the convention of the axis, as the redshift
    of their galaxy (see LinePlacement): one at vsys = 1000 km/s is at
    998.34 km/s of a radio axis and 1001.67 km/s of an optical one.

    The wavelengths of the axis and of its rest are in its medium, its
    frequencies in vacuum: the refractive index of air is taken at the
    rest wavelength (it changes by some 3e-8 to 8e-8 across 1000 km/s).

    Parameters
    ----------
    rest : str or Quantity, optional
        The rest wavelength or frequency (see make_rest).
    medium : Medium, optional
        The medium of the wavelengths of a rest wavelength
        (see make_medium).
    convention : DopplerConvention, optional
        The convention of the velocities of the rest
        (see make_convention).

    Raises
    ------
    ValueError
        If the rest is not a positive wavelength or frequency, the
        convention or the medium is not one of those of the rest, or a
        rest wavelength in air is below 2000 Angstrom.

    References
    ----------
    Greisen, E. W., et al. 2006, A&A, 446, 747 (the conventions, and
        WAVE-LOG)
    Cappellari, M. 2017, MNRAS, 466, 798 (log velocities, as pPXF)
    """

    @classmethod
    def of(cls, spectral: SpectralCoords | None) -> VelocityConvention:
        """
        Return the convention of velocities: of what they are, or
        relativistic without a rest if that is not known.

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
            rest: Rest = None,
            medium: Medium | None = None,
            convention: DopplerConvention | None = None
    ):
        rest = make_rest(rest)
        self._name = make_convention(convention, rest)
        self._medium = make_medium(medium, rest)
        self._rest = rest
        self._formulas = _FORMULAS[
            self._name or DopplerConvention.RELATIVISTIC]
        # The rest frequency (Hz, in vacuum), and the rest wavelength
        # (m, in the medium; of a rest frequency, in vacuum)
        self._rest_frequency = self._rest_wavelength = None
        if rest is not None:
            self._rest_frequency = rest_frequency(rest, self._medium)
            self._rest_wavelength = rest.to_value(
                astropy.units.m, astropy.units.spectral())

    def __eq__(self, other: object) -> bool:
        # A convention is its value: its name, its medium and the light
        # of its rest
        return (
            isinstance(other, VelocityConvention)
            and self._key() == other._key())

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        rest = (
            None if self._rest is None
            else gbkfit.units.format_quantity(self._rest))
        medium = None if self._medium is None else self._medium.value
        name = None if self._name is None else self._name.value
        return (
            f"VelocityConvention(rest={rest!r}, medium={medium!r}, "
            f"convention={name!r})")

    def _key(
            self
    ) -> tuple[DopplerConvention | None, Medium | None, float | None]:
        """
        Return what makes it the convention it is: the rest frequency
        to 12 digits, the same of a rest in any unit.
        """
        frequency = (
            None if self._rest_frequency is None
            else float(f'{self._rest_frequency:.12g}'))
        return self._name, self._medium, frequency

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
        c / R for a resolving power R), or in a unit of the spectrum
        (e.g. Angstrom, of the wavelength in the medium of the axis, or
        kHz, of the frequency). Either is a relative width of the light,
        dw / w or df / f, which spans (dw / w) / log_slope km/s of the
        axis: the same along an axis of optical velocities for a width
        in wavelength, of radio velocities for one in frequency, and of
        log velocities for one in km/s.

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
        elif unit.is_equivalent(astropy.units.m):
            # The wavelength of the light at the velocities, in the
            # medium of the axis and in the unit of the width
            light = (self.wavelength(v) * astropy.units.m).to_value(unit)
            relative = width.value / light
        elif unit.is_equivalent(astropy.units.Hz, astropy.units.spectral()):
            # Its frequency (or energy, or wavenumber), of the light in
            # vacuum
            light = (self.frequency(v) * astropy.units.Hz).to_value(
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
        return (
            self._require_rest(self._rest_frequency) / self.factor(velocity))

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
        return (
            self._require_rest(self._rest_wavelength) * self.factor(velocity))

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
        axis (km/s) and wavelengths (in its medium) or frequencies (in
        vacuum), e.g. of the points of a table of a varying PSF.

        Returns
        -------
        Equivalency
            The equivalency.

        Raises
        ------
        ValueError
            If the axis has no rest.
        """
        rest_wavelength = self._require_rest(self._rest_wavelength)
        return astropy.units.Equivalency([
            (_KMS, astropy.units.m, self.wavelength,
             lambda w: self.velocity(w / rest_wavelength)),
            (_KMS, astropy.units.Hz, self.frequency, self.velocity_at)],
            f'doppler_{self._name.value}')

    def _require_rest[T](self, value: T) -> T:
        """Return a value of the rest, or raise if the axis has none."""
        if self._rest is None:
            raise ValueError(
                "velocities and wavelengths or frequencies are converted "
                "with the rest of the spectral axis (its option rest, or "
                "that of the data), which is not given")
        return value


class SpectralAxis(Serializable):
    """
    The spectral axis of an observation or of data: its channels, of
    velocities (km/s) of a convention, and what light is at each
    velocity (see VelocityConvention). The options not given are those
    of the data, if any, or defaults.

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
        the rest by default. Systemic velocities are relativistic
        whatever it is (see VelocityConvention).
    rest : str or Quantity, optional
        The rest wavelength or frequency of the velocities
        (see make_rest): where the wavelengths or frequencies of the
        channels are needed (e.g. of lines of other rests, or of the
        medium air).
    medium : Medium, optional
        The medium of the wavelengths of a rest wavelength
        (see make_medium).
    frame : RestFrame, optional
        The rest frame of the velocities: those of one galaxy in two
        frames differ (topocentric and barycentric ones by up to some
        30 km/s, galactocentric ones by some 230 km/s).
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
        valid (the medium and the convention for a rest, if given).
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
        # The medium and the convention are checked against the rest
        # (each at its option), and kept as given (not with the defaults
        # of the rest); a medium without a rest is of the rest of the
        # data
        if self._rest is not None:
            with config_path('medium'):
                make_medium(medium, self._rest)
        with config_path('convention'):
            make_convention(convention, self._rest)
        self._size = None if size is None else int(size)
        self._step = None if step is None else float(step)
        self._rpix = None if rpix is None else float(rpix)
        self._rval = None if rval is None else float(rval)
        self._convention = _member(DopplerConvention, convention)
        self._medium = _member(Medium, medium)
        self._frame = make_frame(frame)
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


spectral_axis_parser = BasicParser(SpectralAxis)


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
        The rest, in the unit given, or None for None.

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
        rest = (
            gbkfit.units.parse_quantity(value) if isinstance(value, str)
            else astropy.units.Quantity(value))
    except (TypeError, ValueError) as e:
        raise error from e
    for unit in (astropy.units.m, astropy.units.Hz):
        if rest.unit.is_equivalent(unit) and rest.isscalar and rest.value > 0:
            return rest
    raise error


def make_convention(
        convention: str | None, rest: astropy.units.Quantity | None
) -> DopplerConvention | None:
    """
    Make the convention of the velocities of a spectral axis of the
    given rest (see make_rest and VelocityConvention).

    The conventions of each rest:

    - a rest wavelength w0: 'optical', c (w / w0 - 1), the default,
      'log', c ln(w / w0) (exactly linear on an axis uniform in ln w,
      as FITS WAVE-LOG), or 'relativistic', c (D^2 - 1) / (D^2 + 1)
      of D = w / w0 (as FITS VELO);
    - a rest frequency f0: 'radio', c (1 - f / f0), the default, or
      'relativistic', of D = f0 / f;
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
        allowed = (
            DopplerConvention.OPTICAL, DopplerConvention.LOG,
            DopplerConvention.RELATIVISTIC)
        default = DopplerConvention.OPTICAL
    else:
        allowed = (DopplerConvention.RADIO, DopplerConvention.RELATIVISTIC)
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
    Make the medium of the wavelengths of a spectral axis of a rest
    wavelength, and of the rest (see make_rest).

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
    if rest is None or not rest.unit.is_equivalent(astropy.units.m):
        if medium is not None:
            of = 'no rest' if rest is None else f"the rest {rest}"
            raise ValueError(
                f"only the wavelengths of a rest wavelength have a medium; "
                f"the axis has {of}")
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


def doppler[T: (float, np.ndarray)](velocity: T) -> T:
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


def light_speed_problem(
        velocities: npt.ArrayLike,
        convention: DopplerConvention | None
) -> tuple[Literal['error', 'warning'], str] | None:
    """
    Return the problem of velocities of an axis that reach the speed of
    light, which a wrong unit gives (e.g. km/s of values in m/s): an
    error if no light has them (radio and relativistic velocities stay
    below it), or a warning (optical and log velocities, which are
    beyond it from 1 + z = 2 and 2.7).

    Parameters
    ----------
    velocities : array_like
        The velocities (km/s).
    convention : DopplerConvention or None
        Their convention (see VelocityConvention).

    Returns
    -------
    tuple of str and str, or None
        The severity and the message; None if all are below it.
    """
    velocities = np.ravel(velocities)
    fastest = velocities[np.argmax(np.abs(velocities))]
    if abs(fastest) < C_KMS:
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = VelocityConvention(convention=convention).factor(fastest)
    severity = 'warning' if 0 < factor < np.inf else 'error'
    return severity, f"velocities to {fastest:.0f} km/s: faster than light"


def air_refractive_index(wavelength: float) -> float:
    """
    Return the refractive index of standard air at a wavelength in
    vacuum (m), as the IAU adopted it (Morton 2000, eq. 8; from Edlen
    1966 and Birch & Downs 1994): air wavelengths are those in vacuum
    over it.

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

    References
    ----------
    Morton, D. C. 2000, ApJS, 130, 403
    Edlen, B. 1966, Metrologia, 2, 71
    Birch, K. P., & Downs, M. J. 1994, Metrologia, 31, 315
    """
    if not wavelength >= AIR_MIN_WAVELENGTH:
        raise ValueError(
            f"wavelengths in air are used above 2000 Angstrom only; this "
            f"one is {wavelength * 1e10:.1f} Angstrom")
    # The wavenumber (1 / um), squared
    s2 = (1e-6 / wavelength) ** 2
    return 1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2)


def vacuum_wavelength(air: float) -> float:
    """
    Return the wavelength in vacuum of one in air.

    It is the inverse of dividing by air_refractive_index, by fixed
    point (the refractive index of air changes by up to some 4e-8
    between the two, so that three steps leave rounding).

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

    References
    ----------
    Morton, D. C. 2000, ApJS, 130, 403
    """
    vacuum = air
    for _ in range(3):
        vacuum = air * air_refractive_index(vacuum)
    return vacuum


def rest_frequency(
        rest: astropy.units.Quantity, medium: Medium | None
) -> float:
    """
    Return the frequency in vacuum of a rest wavelength in a medium, or
    of a rest frequency.

    Parameters
    ----------
    rest : Quantity
        The rest (see make_rest).
    medium : Medium or None
        The medium of a rest wavelength (see make_medium); None is
        vacuum.

    Returns
    -------
    float
        The frequency (Hz).

    Raises
    ------
    ValueError
        If the rest is in air below 2000 Angstrom.
    """
    if medium == Medium.AIR:
        return C_MS / vacuum_wavelength(rest.to_value(astropy.units.m))
    return rest.to_value(astropy.units.Hz, astropy.units.spectral())


def rest_of_convention(
        rest: astropy.units.Quantity | None,
        medium: Medium | None,
        convention: DopplerConvention
) -> tuple[astropy.units.Quantity | None, Medium | None]:
    """
    Return the rest of a line for velocities of a convention
    (see make_convention), and the medium of its wavelength: a rest
    wavelength for optical or log velocities (c / f0 in vacuum, of a
    rest frequency f0), a rest frequency for radio ones (c over the rest
    wavelength in vacuum), and the rest as it is for relativistic ones
    (which take either).

    Parameters
    ----------
    rest : Quantity or None
        The rest (see make_rest).
    medium : Medium or None
        The medium of the wavelength of a rest wavelength
        (see make_medium).
    convention : DopplerConvention
        The convention.

    Returns
    -------
    Quantity or None
        The rest, in m or Hz.
    Medium or None
        The medium of its wavelength: that given of a rest wavelength,
        vacuum of one of a rest frequency; None for a frequency or no
        rest.
    """
    if rest is None:
        return None, None
    if convention == DopplerConvention.RADIO:
        return rest_frequency(rest, medium) * astropy.units.Hz, None
    if rest.unit.is_equivalent(astropy.units.m):
        return rest, None if medium is None else Medium(medium)
    if convention == DopplerConvention.RELATIVISTIC:
        return rest, None
    return rest.to(astropy.units.m, astropy.units.spectral()), Medium.VACUUM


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


@dataclasses.dataclass(frozen=True)
class _Formulas:
    """
    The formulas of a convention of velocities (see VelocityConvention),
    of velocities v (km/s) of the axis and the 1 + z of their light, D:
    D(v) (factor), v(D) (velocity), and d ln D / dv (log_slope;
    1 / (km/s)).
    """
    factor: Callable[[np.ndarray], np.ndarray]
    velocity: Callable[[np.ndarray], np.ndarray]
    log_slope: Callable[[np.ndarray], np.ndarray]


# The formulas of each convention (those of relativistic are also those
# of none)
_FORMULAS = {
    DopplerConvention.OPTICAL: _Formulas(
        factor=lambda v: 1 + v / C_KMS,
        velocity=lambda d: C_KMS * (d - 1),
        log_slope=lambda v: 1 / (C_KMS + v)),
    DopplerConvention.LOG: _Formulas(
        factor=lambda v: np.exp(v / C_KMS),
        velocity=lambda d: C_KMS * np.log(d),
        log_slope=lambda v: np.full_like(v, 1 / C_KMS)),
    DopplerConvention.RADIO: _Formulas(
        factor=lambda v: 1 / (1 - v / C_KMS),
        velocity=lambda d: C_KMS * (1 - 1 / d),
        log_slope=lambda v: 1 / (C_KMS - v)),
    DopplerConvention.RELATIVISTIC: _Formulas(
        factor=doppler,
        velocity=lambda d: C_KMS * (d ** 2 - 1) / (d ** 2 + 1),
        log_slope=lambda v: 1 / (C_KMS * (1 - (v / C_KMS) ** 2)))}


def _member[E: enum.Enum](enum_type: type[E], value: Any) -> E | None:
    """Return the member of an enum of a value, or None for None."""
    return None if value is None else enum_type(value)
