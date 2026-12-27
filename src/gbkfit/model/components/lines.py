"""
The emission lines and bands of components: those that configurations
name (see LineCatalogue and lines_from), those of a component (see Lines
and Bands), and where its lines are on a spectral axis
(see LinePlacement).
"""

import abc
import contextlib
import contextvars
from collections.abc import Generator, Mapping, Sequence
from typing import Annotated, ClassVar, TypeAlias

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.config import (
    BasicParser, InputError, QuantityOrText, Serializable, UnitKinds,
    check_name, check_options)
from gbkfit.grid import (
    Grid, Medium, RestValue, SpectralCoords, VelocityConvention,
    air_refractive_index, doppler, make_rest, rest_frequency)
from gbkfit.params.pdescs import ParamScalarDesc


__all__ = [
    'Band',
    'Bands',
    'Line',
    'LineCatalogue',
    'LinePlacement',
    'Lines',
    'band_parser',
    'line_parser',
    'lines_from'
]


# The lines of the catalogue (see LineCatalogue): the rest wavelength in
# vacuum of the optical lines (those of the SDSS line list) and of the
# near-infrared hydrogen lines, and the rest frequency of the radio and
# (sub)millimetre lines. Optical lines are named after their wavelength
# in air, as usual.
_CATALOGUE_LINES = {
    'oii3726': '3727.092 Angstrom',
    'oii3729': '3729.875 Angstrom',
    'hbeta': '4862.683 Angstrom',
    'oiii4959': '4960.295 Angstrom',
    'oiii5007': '5008.240 Angstrom',
    'nii6548': '6549.86 Angstrom',
    'halpha': '6564.61 Angstrom',
    'nii6583': '6585.27 Angstrom',
    'sii6716': '6718.29 Angstrom',
    'sii6731': '6732.67 Angstrom',
    'paalpha': '18756.1 Angstrom',
    'brgamma': '21661.2 Angstrom',
    'hi21': '1420.405751768 MHz',
    'co10': '115.2712018 GHz',
    'co21': '230.538 GHz',
    'co32': '345.7959899 GHz',
    'cii158': '1900.5369 GHz'}


def _spectral_coords(spectral: Grid) -> SpectralCoords:
    """
    Return the coordinates of a spectral axis: the rest, the medium and
    the convention of its velocities (none if not known).
    """
    return spectral.coords.spectral or SpectralCoords()


class Line(Serializable):
    """
    An emission line of a spectral component.

    Parameters
    ----------
    name : str
        Its name, which names its flux ratio (see Lines).
    rest : str or Quantity
        Its rest wavelength (in vacuum) or frequency (see make_rest).

    Raises
    ------
    ValueError
        If the name or the rest is not valid.
    """

    config_titles = dict(name='Name', rest='Rest')

    def dump(self) -> dict[str, str]:
        return dict(
            name=self._name, rest=gbkfit.units.format_quantity(self._rest))

    def __init__(self, name: str, rest: RestValue):
        check_options(Line.__init__, locals())
        check_name(name)
        self._name = name
        try:
            self._rest = make_rest(rest)
        except ValueError:
            raise InputError(
                f"the rest of line {name!r} must be a positive wavelength or "
                f"frequency with units (e.g. '6562.8 Angstrom'); it is "
                f"{rest!r}", ['rest']) from None

    def name(self) -> str:
        """Return its name."""
        return self._name

    def rest(self) -> astropy.units.Quantity:
        """Return its rest wavelength or frequency."""
        return self._rest


line_parser = BasicParser(Line)


# The effective wavelength of a band, e.g. '6166 Angstrom'
Wavelength: TypeAlias = Annotated[
    QuantityOrText, UnitKinds(wavelength=('Angstrom', 'nm', 'um', 'mm'))]


class Band(Serializable):
    """
    A band of images: a filter, of an effective wavelength.

    Parameters
    ----------
    name : str
        Its name, which names the flux ratio of the light of a component
        in it (see Bands).
    wavelength : str or Quantity
        Its effective wavelength (e.g. '6166 Angstrom').

    Raises
    ------
    ValueError
        If the name or the wavelength is not valid.
    """

    config_titles = dict(name='Name', wavelength='Wavelength')

    def dump(self) -> dict[str, str]:
        return dict(
            name=self._name,
            wavelength=gbkfit.units.format_quantity(self._wavelength))

    def __init__(self, name: str, wavelength: Wavelength):
        check_options(Band.__init__, locals())
        check_name(name)
        error = ValueError(
            f"the wavelength of band {name!r} must be a positive length with "
            f"units (e.g. '6166 Angstrom'); it is {wavelength!r}")
        try:
            wavelength = gbkfit.units.parse_quantity(wavelength) \
                if isinstance(wavelength, str) \
                else astropy.units.Quantity(wavelength)
        except (TypeError, ValueError) as e:
            raise error from e
        if not (wavelength.unit.is_equivalent(astropy.units.m)
                and wavelength.isscalar and wavelength.value > 0):
            raise error
        self._name = name
        self._wavelength = wavelength.to(astropy.units.m)

    def name(self) -> str:
        """Return its name."""
        return self._name

    def wavelength(self) -> astropy.units.Quantity:
        """Return its effective wavelength (m)."""
        return self._wavelength


band_parser = BasicParser(Band)


class LineCatalogue:
    """
    The emission lines and the bands that configurations name. The lines
    are those of GBKFIT, and those of the user, which add to or replace
    them. The lines of GBKFIT are the brightest optical lines (oii3726,
    oii3729, hbeta, oiii4959, oiii5007, nii6548, halpha, nii6583,
    sii6716, sii6731), the near-infrared hydrogen lines paalpha and
    brgamma, and the radio and (sub)millimetre lines hi21, co10, co21,
    co32 and cii158; their rest wavelengths are in vacuum. The bands are
    the user's only: a band is of a filter of a survey or an instrument,
    which GBKFIT does not know.

    Parameters
    ----------
    lines : Mapping of str to str or Quantity, optional
        The user's lines: the rest wavelength (in vacuum) or frequency
        of each, by name (see Line).
    bands : Mapping of str to str or Quantity, optional
        The user's bands: the effective wavelength of each, by name
        (see Band).

    Raises
    ------
    ValueError
        If a name or a rest is not valid.

    Examples
    --------
    >>> catalogue = LineCatalogue({'mgii2796': '2796.35 Angstrom'})
    >>> catalogue.line('halpha').rest()
    <Quantity 6.56461e-07 m>
    """

    def __init__(
            self,
            lines: Mapping[str, str | astropy.units.Quantity] | None = None,
            bands: Mapping[str, str | astropy.units.Quantity] | None = None
    ):
        self._lines = {
            name: Line(name, rest)
            for name, rest in (_CATALOGUE_LINES | dict(lines or {})).items()}
        self._bands = {
            name: Band(name, wavelength)
            for name, wavelength in dict(bands or {}).items()}

    def names(self) -> tuple[str, ...]:
        """Return the names of its lines."""
        return tuple(self._lines)

    def band(self, name: str) -> Band:
        """
        Return its band of the given name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        Band
            The band.

        Raises
        ------
        ValueError
            If it has no band of the name.
        """
        if name not in self._bands:
            raise ValueError(
                f"there is no band {name!r}: give it with its effective "
                f"wavelength (e.g. {{name: {name}, wavelength: 6166 "
                f"Angstrom}}), or declare it in the section bands (bands: "
                f"{{{name}: 6166 Angstrom}}); declared: {list(self._bands)}")
        return self._bands[name]

    def line(self, name: str) -> Line:
        """
        Return its line of the given name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        Line
            The line.

        Raises
        ------
        ValueError
            If it has no line of the name.
        """
        if name not in self._lines:
            raise ValueError(
                f"there is no line {name!r} in the catalogue; its lines: "
                f"{list(self._lines)}")
        return self._lines[name]


# The catalogue of the configurations loaded in this context (thread or
# task), if any (see lines_from)
_in_use: contextvars.ContextVar[LineCatalogue | None] = \
    contextvars.ContextVar('gbkfit_lines', default=None)


@contextlib.contextmanager
def lines_from(catalogue: LineCatalogue) -> Generator[None]:
    """
    Make the configurations loaded in the block name the lines and bands
    of a catalogue (e.g. with those of the sections 'lines' and 'bands'
    of a configuration); outside, they name those of GBKFIT.

    Parameters
    ----------
    catalogue : LineCatalogue
        The catalogue.

    Examples
    --------
    >>> from gbkfit.model import (
    ...     LineCatalogue, component_parser, lines_from)
    >>> catalogue = LineCatalogue({'mgii2796': '2796.35 Angstrom'})
    >>> with lines_from(catalogue):
    ...     gas = component_parser.load(dict(
    ...         type='line_thin_disk', rnodes=[0, 2, 4],
    ...         rptraits=dict(type='exponential'),
    ...         vptraits=dict(type='arctan', direction='tan'),
    ...         dptraits=dict(type='uniform'), lines=['mgii2796']))
    """
    token = _in_use.set(catalogue)
    try:
        yield
    finally:
        _in_use.reset(token)


def catalogue_in_use() -> LineCatalogue:
    """
    Return the catalogue of the configurations being loaded
    (see lines_from): that of GBKFIT outside a block.
    """
    catalogue = _in_use.get()
    return LineCatalogue() if catalogue is None else catalogue


def ratio_param(name: str) -> str:
    """
    Return the name of the parameter of the flux ratio of the line or
    band of the given name (see Spectrum).
    """
    return f'{name}_ratio'


class Spectrum[T: (Line, Band)](abc.ABC):
    """
    The spectrum of the light of a component (see Light.spectrum): its
    emission lines (Lines) or its bands (Bands), by name, with the
    parameters of the flux ratios of all but the first (see
    ratio_param), and the option of the light that gives them (option:
    'lines' or 'bands'; of each one item, a line or a band).

    Parameters
    ----------
    items : Sequence of Line or Band, optional
        Its lines or bands; none if None (see Lines and Bands).

    Raises
    ------
    ValueError
        If there are none, or their names repeat.
    """

    option: ClassVar[str]
    item: ClassVar[str]

    def __init__(self, items: Sequence[T] | None):
        if items is not None:
            items = tuple(items)
            if not items:
                raise ValueError(
                    f"{self.option} needs at least one {self.item}")
            names = [item.name() for item in items]
            if repeated := sorted({n for n in names if names.count(n) > 1}):
                raise ValueError(
                    f"the {self.option} must have different names; "
                    f"repeated: {repeated}")
        self._items = items
        self._ratios = {} if items is None else {
            ratio_param(item.name()): self._ratio_pdesc(
                item.name(), items[0].name())
            for item in items[1:]}

    @staticmethod
    @abc.abstractmethod
    def _ratio_pdesc(name: str, first: str) -> ParamScalarDesc:
        """
        Return the parameter of the flux ratio of the item of the given
        name to the first.
        """

    def items(self) -> tuple[T, ...] | None:
        """Return its lines or bands, if given."""
        return self._items

    def names(self) -> tuple[str, ...]:
        """Return the names of its lines or bands (none if none)."""
        return () if self._items is None else tuple(
            item.name() for item in self._items)

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        """Return the parameters of its flux ratios, by name."""
        return self._ratios


class Lines(Spectrum[Line]):
    """
    The emission lines of a spectral component. Without lines, it has
    one line at the velocity of the spectral axis, whatever the line is.
    With lines, each is at its place on the spectral axis, whose
    velocities refer to a rest (see Coords), at the redshift of the
    galaxy of the component, and the flux of each line after the first,
    relative to the first, is a parameter ('{name}_ratio').

    Parameters
    ----------
    lines : Sequence of Line, optional
        The lines; one line at the velocity of the spectral axis if
        None.

    Raises
    ------
    ValueError
        If there are no lines, or their names repeat.
    """

    option = 'lines'
    item = 'line'

    @staticmethod
    def _ratio_pdesc(name: str, first: str) -> ParamScalarDesc:
        return ParamScalarDesc(
            title=f'Flux ratio of {name}',
            desc=f"the flux of line {name} relative to line {first}",
            unit='', default=1)

    def select(self, names: Sequence[str] | None) -> tuple[int, ...]:
        """
        Return the indices of the lines of the given names (all if
        None). The one line of a component without lines is always
        selected.

        Raises
        ------
        ValueError
            If none of the lines is selected.
        """
        if self._items is None:
            return (0,)
        if names is None:
            return tuple(range(len(self._items)))
        selected = tuple(
            i for i, name in enumerate(self.names()) if name in names)
        if not selected:
            raise ValueError(
                f"a component of the lines {list(self.names())} has none of "
                f"the selected lines {list(names)}; leave it out of what the "
                f"observation sees")
        return selected

    def ratio_name(self, index: int) -> str | None:
        """
        Return the name of the flux ratio of the line of the given
        index: none for the first line, whose flux is that of the
        component.
        """
        return None if index == 0 else ratio_param(self.names()[index])

    def check_rest(
            self,
            rest: astropy.units.Quantity | None,
            redshift: float,
            has_unit: bool
    ) -> None:
        """
        Check that the lines have a place on a spectral axis of a rest
        (see factors), and, if their light has a unit, frequencies too
        (see frequencies).

        Parameters
        ----------
        rest : Quantity or None
            The rest of the axis, if it has one.
        redshift : float
            The redshift of the galaxy.
        has_unit : bool
            Whether their light has a unit.

        Raises
        ------
        ValueError
            If they have names and the axis has no rest; or if a line
            without a name has a unit, and the axis has no rest or the
            galaxy a redshift.
        """
        if self._items is not None:
            if rest is None:
                raise InputError(
                    f"the lines {list(self.names())} need the rest of the "
                    f"spectral axis · give it (e.g. that of one of them)")
            return
        if not has_unit:
            return
        # With a redshift, the rest of the axis can be that of the line
        # as emitted or as observed, and nothing tells which: the
        # frequency would be off by 1 + z, and the light dimmed by up to
        # (1 + z)^5; refused rather than guessed
        if redshift != 0:
            raise InputError(
                "a line without a name cannot have a unit in a galaxy with "
                "a redshift: the rest of the spectral axis may be that of "
                "the line as emitted or as observed, which the unit needs; "
                "name the line (e.g. lines: [hi21])")
        if rest is None:
            raise InputError(
                "a line without a name, with a unit, needs the rest of the "
                "spectral axis · give it")

    def factors(
            self, spectral: Grid, redshift: float
    ) -> np.ndarray:
        """
        Return the 1 + z of each line on a spectral axis, of a component
        of a galaxy of the given redshift at the systemic velocity 0
        (see LinePlacement, which places the lines at a systemic
        velocity): the wavelength of the line over the rest wavelength
        of the axis, or the rest frequency of the axis over the
        frequency of the line. A line of rest wavelength w is at
        w (1 + z), one of rest frequency f at f / (1 + z). The rest of
        the axis can be that of a line in the frame of the galaxy (a
        factor 1 + z) or as observed (1): its velocities are then near
        c z or near 0, and those of the galaxy are the same. One line
        without a name is at the rest of the axis (1), whatever the
        redshift.

        The rest wavelengths of the lines are in vacuum. If those of the
        axis are in air (see Coords), w (1 + z) is that of each line in
        air: divided by the refractive index of air at its wavelength
        (in vacuum), with the galaxy at the velocity at which its first
        line is at the centre of the axis. The index changes by at most
        about 2e-7 across 2000 km/s (at [OII] 3727).

        Parameters
        ----------
        spectral : Grid
            The spectral axis.
        redshift : float
            The redshift of the galaxy.

        Returns
        -------
        ndarray
            The 1 + z of each line.

        Raises
        ------
        ValueError
            If the lines have names, and the spectral axis has no rest
            (see check_rest).
        """
        rest = _spectral_coords(spectral).rest
        self.check_rest(rest, redshift, has_unit=False)
        if self._items is None:
            return np.ones(1)
        # Wavelengths in vacuum, but that of a rest wavelength in air
        emitted = np.array([
            line.rest().to_value(astropy.units.m, astropy.units.spectral())
            for line in self._items])
        factors = emitted * (1 + redshift) \
            / rest.to_value(astropy.units.m, astropy.units.spectral())
        if _spectral_coords(spectral).medium == Medium.AIR:
            convention = VelocityConvention.of(spectral.coords.spectral)
            centre = spectral.zero()[0] \
                + (spectral.size[0] - 1) / 2 * spectral.coords.step[0]
            # 1 + v / c of the galaxy at the velocity v at which its
            # first line is at the centre of the axis
            shift = convention.factor(centre) / factors[0]
            factors = factors / np.array([
                air_refractive_index(w * (1 + redshift) * shift)
                for w in emitted])
        return factors

    def frequencies(
            self, spectral: Grid, redshift: float
    ) -> np.ndarray:
        """
        Return the frequency (Hz, in vacuum) at which a galaxy of the
        given redshift emits each line, in its rest frame: the rest of
        each; for one line without a name, which is at the velocity of
        the spectral axis (see factors), the rest of the axis, in a
        galaxy without a redshift.

        Parameters
        ----------
        spectral : Grid
            The spectral axis.
        redshift : float
            The redshift of the galaxy.

        Returns
        -------
        ndarray
            The frequency of each line (Hz).

        Raises
        ------
        ValueError
            If the line has no name, and the spectral axis has no rest,
            or the galaxy has a redshift (see check_rest).
        """
        rest = _spectral_coords(spectral).rest
        self.check_rest(rest, redshift, has_unit=True)
        if self._items is not None:
            return np.array([
                line.rest().to_value(astropy.units.Hz, astropy.units.spectral())
                for line in self._items])
        return np.array(
            [rest_frequency(rest, _spectral_coords(spectral).medium)])


class LinePlacement:
    """
    Where the lines of a component are on a spectral axis, with the
    component at a systemic velocity (see __call__): the offset and
    scale of each, such that a line of velocity v in the frame of the
    galaxy (the systemic velocity plus the motions within the galaxy,
    e.g. its rotation) is at offset + scale * v on the axis.

    The systemic velocity is the radial velocity of the component from
    the redshift of the galaxy, relativistic: a line is redshifted by
    D = D0 doppler(vsys), D0 its 1 + z at the systemic velocity 0
    (see Lines.factors), whatever the axis. Its centre is the velocity
    of the axis of that factor D: c (D - 1) on an axis of optical
    velocities (a rest wavelength), c ln D on one of log velocities (a
    rest wavelength, the axis uniform in ln w), c (1 - 1 / D) on one of
    radio velocities (a rest frequency), and c (D^2 - 1) / (D^2 + 1) on
    one of relativistic velocities (of a rest of either kind, or none),
    as those of the galaxy; the convention of the axis says which
    (see VelocityConvention). So one systemic velocity places a galaxy
    alike on axes of every convention (e.g. its cubes of HI and of
    Halpha; read in the convention of each axis, as an optical velocity
    on one and a radio one on the other, it would place them about
    vsys^2 / c apart: 83 km/s at 5000 km/s).

    The systemic velocity stretches the motions about it: one km/s of
    the galaxy at the centre u spans 1 + u / c km/s of an axis of
    optical velocities, 1 - u / c km/s of one of radio velocities, and
    1 - (u / c)^2 km/s of one of relativistic velocities (e.g. on an
    axis of HI at rest, with the galaxy at the redshift 0 and
    vsys = 10000 km/s, the rotation spans 3.3% fewer km/s of the axis
    than its own). The scale is that, at each line, and the offset keeps
    the line at u, so that the rotation and the dispersion are those in
    the rest frame of the galaxy.

    The motions about the systemic velocity are linear on the axis. The
    Doppler effect has terms of their second order too (v^2 / 2c:
    0.15 km/s at 300 km/s, the same on both sides of the galaxy, so that
    they do not change its rotation), which are left out.
    """

    def __init__(self, factors: np.ndarray, spectral: Grid):
        self._convention = VelocityConvention.of(spectral.coords.spectral)
        # The 1 + z of each line at the systemic velocity 0
        self._factors = np.array(factors, dtype=float)

    def __len__(self) -> int:
        return len(self._factors)

    def centres(self, vsys: float) -> np.ndarray:
        """
        Return the velocity of the axis at the centre of each line
        (km/s), with the component at the given systemic velocity
        (km/s).
        """
        return self._convention.velocity(
            self._factors * doppler(vsys))

    def __call__(self, vsys: float) -> np.ndarray:
        """
        Return the offset and scale of each line (an array of shape
        (nlines, 2)), with the component at the given systemic velocity
        (km/s).
        """
        centres = self.centres(vsys)
        scales = self._convention.stretch(centres)
        return np.column_stack((centres - scales * vsys, scales))


class Bands(Spectrum[Band]):
    """
    The bands of a component that emits in bands. Without bands, its
    light is the same in every band. With bands, it emits in those only:
    its light in the first band is its density, and that in each other
    band, relative to the first, is a parameter ('{name}_ratio').

    Parameters
    ----------
    bands : Sequence of Band, optional
        The bands; every band if None.

    Raises
    ------
    ValueError
        If there are no bands, or their names repeat.
    """

    option = 'bands'
    item = 'band'

    @staticmethod
    def _ratio_pdesc(name: str, first: str) -> ParamScalarDesc:
        return ParamScalarDesc(
            title=f'Flux ratio in {name}',
            desc=f"the flux in band {name} relative to that in band {first}",
            unit='', default=1)

    def emits_in(self, band: Band | None) -> bool:
        """
        Check whether the component emits in a band (that of an image;
        None if not known).

        Raises
        ------
        ValueError
            If the band is not known, and the component has bands.
        """
        if self._items is None:
            return True
        if band is None:
            raise ValueError(
                f"a component emits in the bands {list(self.names())}; the "
                f"tracer of an observation that sees it needs a band")
        return band.name() in self.names()

    def ratio_name(self, band: Band | None) -> str | None:
        """
        Return the name of the flux ratio of the light in a band in
        which the component emits (see emits_in): none in its first
        band, or without bands.
        """
        names = self.names()
        if not names or band.name() == names[0]:
            return None
        return ratio_param(band.name())
