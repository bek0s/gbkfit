"""
The roles of the components of a galaxy, which their types choose
(e.g. line_thick_disk): the light they emit (Light), and what they
remove from the light behind them (Opacity), with the options of each
kind of type (LineRole, ContinuumRole, DustRole). What an observation
sees of their light is its tracer (see tracers).
"""

import abc
from collections.abc import Callable, Sequence
from typing import Any

import astropy.units

import gbkfit.units
from gbkfit.config import ConfigError, check_options
from gbkfit.params import ParamDesc
from gbkfit.utils import iterutils
from . import _units
from .extinction import ExtinctionLaw, extinction_law_parser
from .lines import (
    Band, Bands, Line, Lines, Spectrum, band_parser, catalogue_in_use,
    line_parser)


__all__ = [
    'Light'
]


def _named(
        items: Any,
        lookup: Callable[[str], Line | Band],
        option: str
) -> list[Line | Band]:
    """
    Return the items of an option (one or a sequence), each name
    replaced by its line or band of the catalogue (lookup); an unknown
    name is a ConfigError at the path of its item (e.g. lines[1]).
    """
    named = []
    for i, item in enumerate(iterutils.listify(items)):
        if isinstance(item, str):
            try:
                item = lookup(item)
            except ValueError as e:
                raise ConfigError(str(e), [option, i]) from e
        named.append(item)
    return named


class Light(abc.ABC):
    """
    The light that a component emits: its density, with a spectrum
    (see Spectrum): emission lines (LineLight) or a continuum
    (ContinuumLight). Each observation sees the light of the components
    that its tracer traces (see tracers.Tracer), which asks it only for
    these facts.
    """

    @abc.abstractmethod
    def role_options(self) -> dict[str, Any]:
        """
        Return its options as those of its component (see role_options):
        e.g. lines and unit.
        """

    def lines(self) -> Lines | None:
        """Return its emission lines, if it has lines; none here."""
        return None

    def bands(self) -> Bands | None:
        """Return its bands, if it is a continuum; none here."""
        return None

    def line_names(self) -> tuple[str, ...]:
        """Return the names of its emission lines; none here."""
        return ()

    @abc.abstractmethod
    def needs_velocities(self) -> bool:
        """
        Check whether a spectral axis sees it at the velocities of its
        component (lines), which must then move (see View.sees); an
        image sees it still or moving.
        """

    @abc.abstractmethod
    def spectrum(self) -> Spectrum:
        """
        Return its spectrum: its lines or its bands (see Spectrum).
        """

    @abc.abstractmethod
    def unit(self) -> astropy.units.UnitBase | None:
        """
        Return the physical unit of its density, if it has one: without
        one, its density is in the units of the data of each observation
        of it.
        """

    def adds_to(self, other: Light) -> bool:
        """
        Check whether its flux and that of the light of another
        component (see Component.flux) add up: both of lines or both a
        continuum, of the same first line or band, in the same unit.
        """
        return (self.lines() is None) == (other.lines() is None) \
            and self.spectrum().names()[:1] == other.spectrum().names()[:1] \
            and self.unit() == other.unit()

    def jansky_factors(self, redshift: float) -> _units.BandFactors | None:
        """
        Return the factor that turns its flux (see Component.flux), of a
        galaxy at the given redshift, into the flux density that an
        observer sees in its first band (Jy): that of a continuum of a
        unit, in a band that is known if the factor depends on it
        (e.g. of a unit per wavelength). None without one, as here.
        """
        return None


class LineLight(Light):
    """
    Emission lines: each a Gaussian at the velocity and of the
    dispersion of the kinematics of its component (see Lines). The
    tracer lines sees them (see tracers.LinesTracer): on a spectral
    axis, of a component that moves, or in an image, the light of the
    lines it names. Its options, lines and unit, are those of the
    components of lines (see LineRole).

    Raises
    ------
    ValueError
        If there are no lines, a name is not in the catalogue, the names
        repeat, or the unit is not one of lines
        (see _units.check_line_unit).
    """

    def role_options(self) -> dict[str, Any]:
        lines = self._lines.items()
        return (
            {} if lines is None else dict(lines=line_parser.dump(list(lines)))
        ) | _dump_unit(self._unit)

    def __init__(
            self,
            lines: str | Line | Sequence[str | Line] | None = None,
            unit: str | astropy.units.UnitBase | None = None
    ):
        check_options(LineLight.__init__, locals())
        self._lines = Lines(None if lines is None else _named(
            lines, catalogue_in_use().line, 'lines'))
        self._unit = _parse_unit(unit)
        if self._unit is not None:
            _units.check_line_unit(self._unit, self._lines.names())

    def unit(self) -> astropy.units.UnitBase | None:
        return self._unit

    def lines(self) -> Lines:
        return self._lines

    def spectrum(self) -> Lines:
        return self._lines

    def line_names(self) -> tuple[str, ...]:
        return self._lines.names()

    def needs_velocities(self) -> bool:
        return True


class ContinuumLight(Light):
    """
    A continuum: the density, flat across a band (e.g. starlight), in
    every band, or with bands, in those, of the flux ratios
    '{band}_ratio' to the first (see Bands). The tracer continuum sees
    it in its band (see tracers.ContinuumTracer), and that of the stars'
    velocities (losvd) sees its velocities, weighted by its light in its
    band, when its component moves (see tracers.LosvdTracer). Its
    options, bands and unit, are those of the components of a continuum
    (see ContinuumRole).

    Raises
    ------
    ValueError
        If there are no bands, a name is not in the catalogue, the names
        repeat, or the unit is not one of bands
        (see _units.check_band_unit).
    """

    def role_options(self) -> dict[str, Any]:
        bands = self._bands.items()
        return (
            {} if bands is None else dict(bands=band_parser.dump(list(bands)))
        ) | _dump_unit(self._unit)

    def __init__(
            self,
            bands: str | Band | Sequence[str | Band] | None = None,
            unit: str | astropy.units.UnitBase | None = None
    ):
        check_options(ContinuumLight.__init__, locals())
        self._bands = Bands(None if bands is None else _named(
            bands, catalogue_in_use().band, 'bands'))
        self._unit = _parse_unit(unit)
        if self._unit is not None:
            _units.check_band_unit(self._unit)

    def unit(self) -> astropy.units.UnitBase | None:
        return self._unit

    def bands(self) -> Bands:
        return self._bands

    def spectrum(self) -> Bands:
        return self._bands

    def jansky_factors(self, redshift: float) -> _units.BandFactors | None:
        jansky = _units.DataUnit(
            astropy.units.Jy / astropy.units.arcsec ** 2, pixel=1.0)
        bands = self._bands.items()
        if self._unit is None or (
                bands is None and not self._unit.is_equivalent(jansky.unit)):
            return None
        return _units.BandFactors(
            self._unit, jansky, None if bands is None else bands[0], redshift)

    def needs_velocities(self) -> bool:
        # An image sees it at rest; the tracer losvd sees its
        # velocities only if its component moves
        return False


def light_pdescs(
        pdescs: dict[str, ParamDesc], light: Light | None
) -> dict[str, ParamDesc]:
    """
    Return the parameters of the light of a component (the flux ratios
    of its lines or bands, see Light), if it emits, which must have
    other names than its other parameters (pdescs).

    Raises
    ------
    ValueError
        If a flux ratio has the name of another parameter.
    """
    if light is None:
        return {}
    spectrum = light.spectrum()
    if repeated := sorted(set(spectrum.pdescs()) & set(pdescs)):
        raise ValueError(
            f"the parameters of the {spectrum.option} have the names of "
            f"other parameters: {repeated}; rename the {spectrum.option}")
    return spectrum.pdescs()


def _parse_unit(
        unit: str | astropy.units.UnitBase | None
) -> astropy.units.UnitBase | None:
    """Return a unit, read from its text if given as text."""
    return gbkfit.units.parse_unit(unit) if isinstance(unit, str) else unit


def _dump_unit(unit: astropy.units.UnitBase | None) -> dict[str, str]:
    """Return the option unit of a configuration, if there is a unit."""
    return {} if unit is None else dict(unit=gbkfit.units.format_unit(unit))


class Opacity(abc.ABC):
    """
    What a component removes from the light behind it: its density, with
    a spectral shape. It needs a line of sight with a depth axis.
    """

    @abc.abstractmethod
    def role_options(self) -> dict[str, Any]:
        """
        Return its options as those of its component (see role_options):
        e.g. law.
        """

    @abc.abstractmethod
    def dims_others(self) -> bool:
        """
        Check whether it dims the light of the other components too
        (e.g. dust), which every observation of its galaxy then sees, or
        only that of its own component (e.g. line opacity), which only
        the observations that see the light of the component see.
        """

    @abc.abstractmethod
    def nonlinear(self) -> str:
        """
        Return why no model is linear in the amplitudes of the density
        of its component.
        """


class DustOpacity(Opacity):
    """
    Dust, which dims the light behind it and within it (grey, or by an
    extinction law). The density is the optical depth of each voxel at
    V, which dims the light of the voxels behind it and that of its own
    voxels (as a uniform mixture of light and dust). At the wavelength
    of a line or a band, the optical depth is that at V times the ratio
    of the extinction law there (at the rest wavelength of the line).
    Its option, law, is that of the components of dust (see DustRole).

    Raises
    ------
    TypeError
        If law is not an extinction law.
    """

    def role_options(self) -> dict[str, Any]:
        return {} if self._law is None \
            else dict(law=extinction_law_parser.dump(self._law))

    def __init__(self, law: ExtinctionLaw | None = None):
        check_options(DustOpacity.__init__, locals())
        self._law = law

    def dims_others(self) -> bool:
        return True

    def nonlinear(self) -> str:
        return "it is the optical depth of its dust"

    def law(self) -> ExtinctionLaw | None:
        """Return the extinction law, if any (none: grey dust)."""
        return self._law


def role_options(
        light: Light | None, opacity: Opacity | None
) -> dict[str, Any]:
    """
    Return the options of the roles of a component, its light and its
    opacity, as its configuration has them (e.g. lines, unit and
    self_absorption of a component of lines).

    Parameters
    ----------
    light : Light or None
        Its light.
    opacity : Opacity or None
        Its opacity.

    Returns
    -------
    dict
        The options.
    """
    return (light.role_options() if light is not None else {}) \
        | (opacity.role_options() if opacity is not None else {})


class LineRole:
    """
    The role of the types of components that emit lines
    (e.g. line_thick_disk): their density is the light of their emission
    lines (see LineLight), which images see still or moving, and a
    spectral axis at the velocities of their kinematics, which they then
    need.

    Parameters
    ----------
    lines : str or Line or Sequence of them, optional
        The lines, or names of lines of the catalogue in use (that of
        GBKFIT, or of a configuration, see lines_from; the flux of each
        after the first, relative to the first, is a parameter
        '{name}_ratio'); by default one line at the velocity of the
        spectral axis, whatever the line is.
    unit : str or astropy.units.UnitBase, optional
        The physical unit of the density (that of the first line; the
        ratios have none): the light of the line integrated over it, per
        solid angle (e.g. '1e-17 erg/s/cm2/arcsec2', 'Jy km/s/arcsec2',
        'K km/s'), or for HI (lines: [hi21]) its column density ('cm-2')
        or the surface density of its mass ('Msun/pc2'); that of the
        flux of a point is this unit times arcsec^2. It is the light as
        the galaxy emits it, in its rest frame: each observation sees it
        dimmed by the redshift (see _units.line_factor). Without a unit,
        the density is in the units of the data of each observation of
        it, as observed.
    """

    config_titles = dict(lines='Lines', unit='Unit')
    light_parts = ('lines',)
    role_name = 'line'
    role_title = 'Lines'

    @staticmethod
    def make_light(
            lines: str | Line | Sequence[str | Line] | None,
            unit: str | astropy.units.UnitBase | None
    ) -> LineLight:
        """Return the light of its options (see LineLight)."""
        return LineLight(lines, unit)


class SelfAbsorbingRole(LineRole):
    """
    The role of the types of components that emit lines and can absorb
    them (line_thick_disk, line_cone, line_spheroid): as LineRole, with
    the opacity of their own lines, which a spectral axis sees: of a
    component that moves.

    Parameters
    ----------
    self_absorption : LineOpacity, optional
        The opacity of its own lines (self-absorption, e.g. of HI), of a
        coefficient 1/S of each line (see LineOpacity); none by default:
        its lines are optically thin.
    """

    config_titles = dict(self_absorption='Self-absorption')
    opacity_parts = ('self_absorption',)

    @staticmethod
    def check_absorption(absorbs: bool, moves: bool) -> None:
        """
        Raise ValueError if a component absorbs its lines (absorbs) but
        does not move: only a spectral axis sees its self-absorption,
        which sees its lines at its velocities.
        """
        if absorbs and not moves:
            raise ValueError(
                "self-absorption is seen on a spectral axis, which sees its "
                "lines at its velocities: give it kinematics (vptraits and "
                "dptraits)")


class ContinuumRole:
    """
    The role of the types of components that emit a continuum
    (e.g. continuum_thick_disk): their density is their light in bands
    (e.g. starlight, or the thermal emission of dust), seen by images,
    and by the velocities of stars (losvd) when they move
    (see ContinuumLight).

    Parameters
    ----------
    bands : str or Band or Sequence of them, optional
        The bands, or names of bands of the catalogue in use (those of a
        configuration, see lines_from); every band if None.
    unit : str or astropy.units.UnitBase, optional
        The physical unit of the density (that of the first band; the
        ratios have none): a flux density per solid angle
        (e.g. 'Jy/arcsec2', 'MJy/sr',
        '1e-20 erg/s/cm2/Angstrom/arcsec2') or a brightness temperature
        ('K'). It is the light as the galaxy emits it, in its rest
        frame, at the frequency of each band times 1 + z: each
        observation sees it dimmed by the redshift
        (see _units.BandFactors), which its galaxy must give unless the
        component has a systemic velocity (see tracers). Without a unit,
        the density is in the units of the data of each observation of
        it, as observed.
    """

    config_titles = dict(bands='Bands', unit='Unit')
    role_name = 'continuum'
    role_title = 'Continuum'
    # Still, in images, unless given kinematics
    config_start = dict(vptraits=None, dptraits=None, kinematics=None)
    light_parts = ('bands',)

    @staticmethod
    def make_light(
            bands: str | Band | Sequence[str | Band] | None,
            unit: str | astropy.units.UnitBase | None
    ) -> ContinuumLight:
        """Return the light of its options (see ContinuumLight)."""
        return ContinuumLight(bands, unit)


class DustRole:
    """
    The role of the types of components of dust (e.g. dust_thick_disk):
    their density is the optical depth at V of dust, which dims the
    light of every component behind it and within it (see DustOpacity).
    They emit no light (the thermal emission of dust is a component of a
    continuum) and do not move.

    Parameters
    ----------
    law : ExtinctionLaw, optional
        The extinction law; by default, none: the optical depth is the
        same at every wavelength (grey dust).
    """

    config_titles = dict(law='Extinction law')
    role_name = 'dust'
    role_title = 'Dust'
    config_start = dict(vptraits=None, dptraits=None)
    opacity_parts = ('law',)

    @staticmethod
    def make_opacity(law: ExtinctionLaw | None) -> DustOpacity:
        """Return the opacity of its options (see DustOpacity)."""
        return DustOpacity(law)
