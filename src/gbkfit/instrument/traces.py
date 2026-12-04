"""
The traces of slitless spectra: where the light of each wavelength lands
on the detector, moved by (dx, dy) pixels from the place of its
undispersed light.
"""

import abc
import os.path
import re
from collections.abc import Sequence
from typing import Annotated, Any, TypeAlias

import astropy.io.fits as fits
import astropy.units as u
import numpy as np
import numpy.polynomial.polynomial as npp
import numpy.typing as npt
import scipy.interpolate
from annotated_types import Len

import gbkfit.units
from gbkfit.config import (
    FilePath, QuantityOrText, TypedParser, TypedSerializable, Unit, UnitKinds,
    check_options)


__all__ = [
    'Trace',
    'TraceGrismConf',
    'TracePolynomial',
    'TraceTable',
    'trace_parser'
]


# The coefficients of a polynomial (at least one), and the place on the
# detector of the first pixel of an image (x0, y0; pixels)
_Coefficients: TypeAlias = Annotated[Sequence[float], Len(1), Unit('pixel')]
_Origin: TypeAlias = Annotated[Sequence[float], Len(2, 2), Unit('pixel')]

# The Newton iterations of the parameter t of a wavelength of a
# GRISMCONF trace: at most this many, to this tolerance
_NEWTON_ITERATIONS = 50
_NEWTON_TOLERANCE = 1e-12

# The extensions of the FITS files of trace tables
_TABLE_EXTENSIONS = ('WAVE', 'X', 'Y', 'DX', 'DY')


class Trace(TypedSerializable, abc.ABC):
    """
    The trace of a disperser: the offsets (dx, dy; pixels of the
    detector) of the light of each wavelength (in vacuum) from the place
    of its undispersed light.
    """

    @abc.abstractmethod
    def offsets(
            self,
            wavelength: npt.ArrayLike,
            x: npt.ArrayLike,
            y: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the offsets (dx, dy; pixels) of the wavelengths (m, in
        vacuum) at the places (x, y) of their undispersed light (pixels
        of the image, from its first pixel), broadcast together.

        Parameters
        ----------
        wavelength : array_like
            The wavelengths (m, in vacuum).
        x, y : array_like
            The places of their undispersed light (pixels).

        Returns
        -------
        dx, dy : np.ndarray
            The offsets (pixels).
        """


class TracePolynomial(Trace):
    """
    A trace of polynomials of the wavelength, the same at every place.

    Its offsets along x are

        dx(w) = sum_n dx[n] ((w - wave) / 1 um)^n

    (pixels), and likewise those along y (dy).

    Parameters
    ----------
    wave : str or Quantity
        The wavelength (in vacuum) the trace is expanded about.
    dx : Sequence of float
        The coefficients along x.
    dy : Sequence of float, optional
        The coefficients along y; 0 by default.

    Raises
    ------
    ValueError
        If wave is not a wavelength, or dx or dy has no coefficients.
    """

    config_titles = dict(
        wave='Reference wavelength',
        dx='Coefficients along x',
        dy='Coefficients along y')

    @staticmethod
    def type() -> str:
        return 'polynomial'

    @staticmethod
    def type_title() -> str:
        return 'Polynomial'

    def dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return dict(type=self.type(),
                    wave=gbkfit.units.format_quantity(self._wave),
                    dx=list(self._dx), dy=list(self._dy))

    def __init__(
            self,
            wave: Annotated[QuantityOrText, UnitKinds(
                wavelength=('Angstrom', 'nm', 'um', 'm'))],
            dx: _Coefficients,
            dy: _Coefficients = (0.0,)
    ):
        check_options(TracePolynomial.__init__, locals())
        try:
            quantity = (
                gbkfit.units.parse_quantity(wave) if isinstance(wave, str)
                else u.Quantity(wave))
        except (TypeError, ValueError):
            quantity = None
        if (quantity is None or not quantity.isscalar
                or quantity.unit.physical_type != 'length'
                or not np.isfinite(quantity.value) or quantity.value <= 0):
            raise ValueError(
                f"the reference wavelength of a trace (wave) must be a "
                f"positive wavelength; it is {wave!r}")
        self._wave = quantity.to('m')
        self._dx = tuple(float(c) for c in dx)
        self._dy = tuple(float(c) for c in dy)

    def offsets(
            self,
            wavelength: npt.ArrayLike,
            x: npt.ArrayLike,
            y: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        um = (np.asarray(wavelength, dtype=float) - self._wave.value) * 1e6
        um, _, _ = np.broadcast_arrays(um, x, y)
        return npp.polyval(um, self._dx), npp.polyval(um, self._dy)


class TraceGrismConf(Trace):
    """
    A trace of the GRISMCONF form of JWST, which varies across the
    detector: the wavelength and the offsets as polynomials of a
    parameter t.

    The form is that of Pirzkal & Ryan 2016 (of the configurations of
    NIRCam and NIRISS, and of the JWST pipeline): with the wavelength in
    um,

        w(t) = sum_k L_k t^k,
        dx(t) = sum_k X_k t^k,
        dy(t) = sum_k Y_k t^k

    each coefficient a polynomial of the place (x0, y0) of the
    undispersed light on the detector (pixels), of the coefficients in
    the order of GRISMCONF: 1, x0, y0, x0^2, x0 y0, y0^2, x0^3, ... The
    t of a wavelength solves w(t) = w (by Newton iterations from
    t = 0.5, to 1e-12); the wavelengths are in vacuum.

    Its configuration has the coefficients, or a GRISMCONF file and the
    order (file and order, and origin; see from_file).

    Parameters
    ----------
    displ, dispx, dispy : Sequence of Sequence of float
        The coefficients L_k, X_k and Y_k, by power of t (each a
        sequence of the coefficients of its polynomial of the place).
    origin : Sequence of float, optional
        The place on the detector (x0, y0; pixels) of the first pixel of
        the image (e.g. of a cutout); (0, 0) by default.

    Raises
    ------
    ValueError
        If a polynomial has no terms, or a polynomial of the place has a
        number of coefficients that is not (n + 1)(n + 2) / 2.

    References
    ----------
    Pirzkal N., Ryan R., 2016, Updated GRISM Configuration, STScI
    https://outerspace.stsci.edu/download/attachments/70456636/Updated_GRISM_Configuration.pdf
    """

    config_titles = dict(
        displ='DISPL coefficients',
        dispx='DISPX coefficients',
        dispy='DISPY coefficients',
        origin='Detector origin',
        file='File',
        order='Diffraction order')

    config_constructors = ('__init__', 'from_file')

    @staticmethod
    def type() -> str:
        return 'grismconf'

    @staticmethod
    def type_title() -> str:
        return 'GRISMCONF (JWST)'

    @classmethod
    def from_file(
            cls,
            file: FilePath,
            order: str | int = '+1',
            origin: _Origin = (0, 0)
    ) -> TraceGrismConf:
        """
        Read the trace of an order of a GRISMCONF file (e.g. those of
        the grisms of JWST NIRCam and NIRISS): its keys
        DISPL_{order}_{n}, DISPX_{order}_{n} and DISPY_{order}_{n}, the
        coefficients of the polynomials of the place for t^n
        (wavelengths in micron).

        Parameters
        ----------
        file : str
            The filename.
        order : str or int, optional
            The order (e.g. '+1', 0 or -1).
        origin : Sequence of float, optional
            The pixel of the detector of the first pixel of the image.

        Returns
        -------
        TraceGrismConf
            The trace.

        Raises
        ------
        OSError
            If the file cannot be read (e.g. it is missing).
        ValueError
            If the file lacks the order or some of its coefficients, or
            gives its wavelengths in other units than micron.
        """
        check_options(TraceGrismConf.from_file, locals())
        # The order as GRISMCONF names its beams (BEAM_+1, BEAM_-1, ...)
        if isinstance(order, str):
            beam = order
        else:
            beam = f'+{order}' if order > 0 else str(order)
        terms: dict[str, dict[int, list[float]]] = dict(
            DISPL={}, DISPX={}, DISPY={})
        beams = []
        with open(file, encoding='utf-8') as stream:
            for line in stream:
                fields = line.split()
                if not fields:
                    continue
                if fields[0].startswith('#'):
                    unit = re.match(
                        r'\s*#\s*wavelength unit:\s*(\S+)', line, re.I)
                    if unit and unit.group(1).lower() != 'micron':
                        raise ValueError(
                            f"the GRISMCONF file {file!r} gives its "
                            f"wavelengths in {unit.group(1)}, not micron")
                    continue
                key, *values = fields
                if key.startswith('BEAM_'):
                    beams.append(key[5:])
                name, _, rest = key.partition('_')
                of_beam, _, power = rest.rpartition('_')
                if name in terms and of_beam == beam and power.isdigit():
                    terms[name][int(power)] = [float(v) for v in values]
        if beam not in beams:
            raise ValueError(
                f"the GRISMCONF file {file!r} has no order {beam!r}; its "
                f"orders are {beams}")
        coefficients = {}
        for name, powers in terms.items():
            if sorted(powers) != list(range(len(powers))) or not powers:
                raise ValueError(
                    f"the GRISMCONF file {file!r} lacks coefficients "
                    f"{name}_{beam}_n: it has those of n = {sorted(powers)}")
            coefficients[name.lower()] = [powers[n] for n in sorted(powers)]
        return cls(**coefficients, origin=origin)

    def dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return dict(
            type=self.type(),
            displ=[list(c) for c in self._displ],
            dispx=[list(c) for c in self._dispx],
            dispy=[list(c) for c in self._dispy],
            origin=list(self._origin))

    def __init__(
            self,
            displ: Sequence[Sequence[float]],
            dispx: Sequence[Sequence[float]],
            dispy: Sequence[Sequence[float]],
            origin: _Origin = (0.0, 0.0)
    ):
        check_options(TraceGrismConf.__init__, locals())
        polynomials = dict(displ=displ, dispx=dispx, dispy=dispy)
        for name, terms in polynomials.items():
            if not len(terms):
                raise ValueError(f"{name} needs coefficients")
            for coefficients in terms:
                _field_degree(len(coefficients), name)
        self._displ, self._dispx, self._dispy = (
            tuple(tuple(float(c) for c in coefficients)
                  for coefficients in terms)
            for terms in (displ, dispx, dispy))
        self._origin = (float(origin[0]), float(origin[1]))

    def offsets(
            self,
            wavelength: npt.ArrayLike,
            x: npt.ArrayLike,
            y: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        um, x, y = np.broadcast_arrays(
            np.asarray(wavelength, dtype=float) * 1e6,
            np.asarray(x, dtype=float) + self._origin[0],
            np.asarray(y, dtype=float) + self._origin[1])
        lam, dlam = (_field_polynomials(self._displ, x, y, derivative)
                     for derivative in (False, True))
        t = np.full(um.shape, 0.5)
        for _ in range(_NEWTON_ITERATIONS):
            step = (
                (npp.polyval(t, lam, tensor=False) - um)
                / npp.polyval(t, dlam, tensor=False))
            t = t - step
            if np.all(np.abs(step) < _NEWTON_TOLERANCE):
                break
        else:
            raise ValueError(
                "the parameter t of the wavelengths of a GRISMCONF trace "
                "did not converge")
        return (npp.polyval(t, _field_polynomials(self._dispx, x, y),
                            tensor=False),
                npp.polyval(t, _field_polynomials(self._dispy, x, y),
                            tensor=False))


class TraceTable(Trace):
    """
    A trace tabulated at the nodes of a grid of wavelengths and places,
    interpolated between them by cubic splines along each axis. The
    table can be sampled from a model of the instrument. Places beyond
    the grid take the offsets of its nearest edge; wavelengths beyond it
    are refused.

    Its configuration is a FITS file of it (see from_file and write).

    Parameters
    ----------
    wave : Sequence of float
        The wavelengths of the nodes (m, in vacuum; ascending, at least
        4).
    x, y : Sequence of float
        The places of the nodes (pixels of the image, from its first
        pixel; ascending, at least 4 each).
    dx, dy : np.ndarray
        The offsets at the nodes (pixels), of shape (nwave, ny, nx).

    Raises
    ------
    ValueError
        If there are fewer than 4 nodes along an axis, they are not
        ascending, or the offsets are not finite or not of their shape.
    """

    config_titles = dict(file='File')

    config_constructors = ('from_file',)

    @staticmethod
    def type() -> str:
        return 'table'

    @staticmethod
    def type_title() -> str:
        return 'Table'

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        filename = f'{prefix}trace.fits'
        self.write(filename, overwrite)
        return dict(
            file=filename if dump_path else os.path.basename(filename))

    @classmethod
    def from_file(cls, file: FilePath) -> TraceTable:
        """
        Read a trace from a FITS file of its nodes and offsets
        (see write).

        Parameters
        ----------
        file : str
            The filename.

        Returns
        -------
        TraceTable
            The trace.

        Raises
        ------
        OSError
            If the file cannot be read (e.g. it is missing).
        ValueError
            If the file lacks an extension of the trace.
        """
        check_options(TraceTable.from_file, locals())
        with fits.open(file) as hdus:
            names = [hdu.name for hdu in hdus]
            if missing := [n for n in _TABLE_EXTENSIONS if n not in names]:
                raise ValueError(
                    f"the trace file {file!r} lacks the extensions "
                    f"{missing}")
            return cls(*(np.array(hdus[n].data) for n in _TABLE_EXTENSIONS))

    def write(self, filename: str, overwrite: bool = False) -> None:
        """
        Write it to a FITS file: the extensions WAVE (m), X, Y (pixels),
        DX and DY (pixels, of shape (nwave, ny, nx)).
        """
        arrays = (self._wave, self._x, self._y, self._dx, self._dy)
        fits.HDUList([fits.PrimaryHDU()] + [
            fits.ImageHDU(array, name=name)
            for name, array in zip(_TABLE_EXTENSIONS, arrays)]).writeto(
            filename, overwrite=overwrite)

    def __init__(
            self,
            wave: Annotated[Sequence[float], Unit('m')],
            x: Annotated[Sequence[float], Unit('pixel')],
            y: Annotated[Sequence[float], Unit('pixel')],
            dx: Annotated[npt.ArrayLike, Unit('pixel')],
            dy: Annotated[npt.ArrayLike, Unit('pixel')]
    ):
        check_options(TraceTable.__init__, locals())
        nodes = [np.asarray(a, dtype=float) for a in (wave, y, x)]
        for name, axis in zip(('wave', 'y', 'x'), nodes):
            if (axis.ndim != 1 or len(axis) < 4
                    or not np.all(np.diff(axis) > 0)):
                raise ValueError(
                    f"the nodes {name} of a trace table must be at least 4, "
                    f"ascending")
        shape = tuple(len(axis) for axis in nodes)
        offsets = [np.asarray(a, dtype=float) for a in (dx, dy)]
        for name, values in zip(('dx', 'dy'), offsets):
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"the offsets {name} of a trace table must be finite, "
                    f"of the shape of its nodes {shape}; they are of the "
                    f"shape {values.shape}")
        self._wave, self._y, self._x = nodes
        self._dx, self._dy = offsets
        self._splines = [_cubic_spline(nodes, values) for values in offsets]

    def offsets(
            self,
            wavelength: npt.ArrayLike,
            x: npt.ArrayLike,
            y: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        wavelength, x, y = np.broadcast_arrays(
            np.asarray(wavelength, dtype=float), np.asarray(x, dtype=float),
            np.asarray(y, dtype=float))
        if wavelength.size and not (
                wavelength.min() >= self._wave[0]
                and wavelength.max() <= self._wave[-1]):
            raise ValueError(
                f"the trace table covers the wavelengths {self._wave[0]:.6g} "
                f"to {self._wave[-1]:.6g} m; the spectral axis reaches "
                f"{wavelength.min():.6g} to {wavelength.max():.6g} m")
        points = np.stack([
            wavelength.ravel(),
            np.clip(y, self._y[0], self._y[-1]).ravel(),
            np.clip(x, self._x[0], self._x[-1]).ravel()], axis=-1)
        return tuple(
            spline(points).reshape(wavelength.shape)
            for spline in self._splines)


def _field_degree(ncoefficients: int, name: str) -> int:
    """
    Return the degree n of a polynomial of the place of
    ncoefficients = (n + 1)(n + 2) / 2 (of a polynomial named name), or
    raise ValueError.
    """
    degree = int(round((np.sqrt(8 * ncoefficients + 1) - 3) / 2))
    if (degree + 1) * (degree + 2) // 2 != ncoefficients:
        raise ValueError(
            f"the polynomials of the place of {name} need (n + 1)(n + 2) / 2 "
            f"coefficients; one has {ncoefficients}")
    return degree


def _field_polynomials(
        terms: Sequence[Sequence[float]],
        x: np.ndarray,
        y: np.ndarray,
        derivative: bool = False
) -> np.ndarray:
    """
    Return the coefficients of a polynomial of t at the places (x, y):
    the values of its polynomials of the place (one per power of t,
    first axis); of its derivative in t, if asked.
    """
    values = []
    for coefficients in terms:
        degree = _field_degree(len(coefficients), '')
        powers = [(i - j, j) for i in range(degree + 1) for j in range(i + 1)]
        values.append(sum(c * x ** px * y ** py
                          for c, (px, py) in zip(coefficients, powers)))
    values = np.array(values)
    if not derivative:
        return values
    if len(values) == 1:
        return np.zeros_like(values)
    powers = np.arange(1, len(values)).reshape((-1,) + (1,) * x.ndim)
    return values[1:] * powers


def _cubic_spline(
        nodes: Sequence[np.ndarray], values: np.ndarray
) -> scipy.interpolate.NdBSpline:
    """
    Return the cubic spline (not-a-knot) through values at the nodes of
    a grid: a product of splines along each axis, whose coefficients are
    those of the interpolation along each axis in turn (exact, unlike
    the iterative solve of scipy's RegularGridInterpolator).
    """
    coefficients, knots = values, []
    for axis, axis_nodes in enumerate(nodes):
        spline = scipy.interpolate.make_interp_spline(
            axis_nodes, coefficients, k=3, axis=axis)
        coefficients = np.moveaxis(spline.c, 0, axis)
        knots.append(spline.t)
    return scipy.interpolate.NdBSpline(tuple(knots), coefficients, 3)


trace_parser = TypedParser(Trace, [
    TracePolynomial,
    TraceGrismConf,
    TraceTable], family='trace')
