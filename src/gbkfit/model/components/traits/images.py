"""
The density polar traits of grids of cells in the plane of a disk: a
free map (RPTraitMap), and the light of an observed image
(RPTraitImage).
"""

from collections.abc import Sequence
from typing import Annotated, Any, Literal, TypeAlias

import numpy as np
from pydantic import PositiveInt
import scipy.ndimage
from annotated_types import Len

from gbkfit.config import (
    Choices, DataFile, check_options, dump_data_file, errors_at, warn)
from gbkfit.grid import Coords, Length, frame_to_pixels, make_grid
from gbkfit.instrument import PSF, psf_parser
from gbkfit.io import read_data
from gbkfit.params.pdescs import ParamDesc, ParamScalarDesc, ParamVectorDesc
from .base import ImageInput, RPTrait


__all__ = [
    'RPTraitImage',
    'RPTraitMap',
    'map_cell_centres'
]


# Their uid in the native kernels (of densities alone, from 201:
# see shapes for those of the shared shapes)
RPT_UID_MAP = 202


# The grid of a map trait (see RPTraitMap): its numbers of cells along x
# and y, and the side of its cells (arcsec)
_MapSize: TypeAlias = Annotated[Sequence[PositiveInt], Len(2, 2)]
_MapStep: TypeAlias = Length

# How the density of a map trait is spread over its cells: bilinear
# between their centres, or each all over its cell
_MapInterp: TypeAlias = Annotated[
    Literal['linear', 'nearest'],
    Choices(
        linear='Bilinear between the cell centres',
        nearest='Each cell flat')]


def _map_grid(
        size: _MapSize, step: _MapStep
) -> tuple[tuple[int, int], float]:
    """
    Return the numbers of cells (nx, ny) and the side (arcsec) of the
    grid of a map trait (see RPTraitMap), as numbers of their own.
    """
    return (int(size[0]), int(size[1])), float(step)


def map_cell_centres(
        size: tuple[int, int], step: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the centres (x, y; arcsec in the plane of the disk) of the
    cells of the grid of a map trait of the given numbers of cells
    (nx, ny) and side (see RPTraitMap), each of shape (ny, nx).

    Parameters
    ----------
    size : tuple of int
        The numbers of cells (nx, ny).
    step : float
        The side of the cells (arcsec).

    Returns
    -------
    tuple of ndarray
        The x and y of the centres.
    """
    nx, ny = size
    j, i = np.mgrid[0:ny, 0:nx]
    return (i + 0.5 - nx / 2) * step, (j + 0.5 - ny / 2) * step


def _map_azimuthal_edges(
        size: tuple[int, int], step: float, interp: str, r: np.ndarray
) -> np.ndarray:
    """
    Return the azimuths (degrees) where the circles of the radii r cross
    the lines where the density of a map trait of the given grid and
    interpolation is not smooth (see RPTraitMap.azimuthal_edges): the
    edges of its cells (nearest), or the lines through their centres
    and half a cell beyond the grid (linear); NaN where they do not.
    """
    # The circles cross the lines x = xe at the azimuths +-acos(xe / r),
    # and the lines y = ye at asin(ye / r) and 180 - asin(ye / r); kinks
    # where they cross them within the extent of the density
    nx, ny = size
    if interp == 'nearest':
        xe = (np.arange(nx + 1) - nx / 2) * step
        ye = (np.arange(ny + 1) - ny / 2) * step
    else:
        xe = (np.arange(-1, nx + 1) + 0.5 - nx / 2) * step
        ye = (np.arange(-1, ny + 1) + 0.5 - ny / 2) * step
    half_x, half_y = xe[-1], ye[-1]
    r = np.asarray(r, dtype=float)[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        ax = np.rad2deg(np.arccos(xe / r))
        ay = np.rad2deg(np.arcsin(ye / r))
        cross_x = np.concatenate((ax, -ax), axis=1)
        cross_y = np.concatenate((ay, 180 - ay), axis=1)
        on_x = np.abs(r * np.sin(np.deg2rad(cross_x))) <= half_y
        on_y = np.abs(r * np.cos(np.deg2rad(cross_y))) <= half_x
    return np.concatenate(
        (np.where(on_x, cross_x, np.nan), np.where(on_y, cross_y, np.nan)),
        axis=1)


class RPTraitMap(RPTrait):
    """
    A free map: a surface density of nx by ny square cells in the plane
    of the disk, each of its own density. The cells are of side step
    (arcsec), centred on the centre of the disk, x along the azimuth 0
    and y along the azimuth 90 degrees (see the package docstring). The
    cell (i, j) covers [(i - nx / 2) step, (i + 1 - nx / 2) step) along
    x and likewise along y, and has the density a[j nx + i], of any
    sign: at its centre, bilinear between the centres, and falling to 0
    half a cell beyond the grid (interp 'linear', the cells blurred by
    a box of one cell), or all over it, 0 outside the grid ('nearest').
    Both have the total sum(a) step^2. The light of a linear map changes
    continuously as the geometry of the disk moves the sky across its
    cells, which fits need (that of a nearest one jumps at the edges of
    the cells, so its derivatives in the geometry are 0 or infinite).
    Its parameter: a, the nx ny densities, row by row (as a numpy image
    of shape (ny, nx), x along its columns). A warped disk has the map
    in the plane of each of its rings, as it has its blobs.

    Parameters
    ----------
    size : Sequence of int
        The number of cells along x and along y, [nx, ny].
    step : float
        The side of the cells (arcsec).
    interp : str, optional
        How the density spreads over the cells: 'linear' (the default)
        or 'nearest'.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    config_titles = dict(
        size='Cells', step='Cell size', interp='Interpolation')
    config_start = dict(size=[10, 10], step=2)

    @staticmethod
    def type() -> str:
        return 'map'

    @staticmethod
    def type_title() -> str:
        return 'Free map'

    @staticmethod
    def uid() -> int:
        return RPT_UID_MAP

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(
            size=list(self._size), step=self._step, interp=self._interp)

    def __init__(
            self,
            size: _MapSize,
            step: _MapStep,
            interp: _MapInterp = 'linear',
            name: str | None = None
    ):
        check_options(RPTraitMap.__init__, locals())
        super().__init__(name=name)
        self._size, self._step = _map_grid(size, step)
        self._interp = interp

    def size(self) -> tuple[int, int]:
        """Return the numbers of cells along x and y, (nx, ny)."""
        return self._size

    def step(self) -> float:
        """Return the side of the cells (arcsec)."""
        return self._step

    def interp(self) -> str:
        """Return how the density spreads over the cells."""
        return self._interp

    def consts(self) -> tuple[float, ...]:
        return (*self._size, self._step, self._interp == 'linear')

    def axisymmetric(self) -> bool:
        return False

    def params_sm(self) -> dict[str, ParamDesc]:
        nx, ny = self._size
        return dict(a=ParamVectorDesc(
            nx * ny, title='Cell densities',
            desc="the density of each cell, row by row", default=1))

    def has_analytical_integral(self) -> bool:
        return True

    def has_tail(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        # The kernel draws the cells by |a| and gives each cloud the
        # sign of the density of its cell
        return np.sum(np.abs(params['a'])) * self._step ** 2

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        return float(np.sum(params['a'])) * self._step ** 2

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        return _map_azimuthal_edges(self._size, self._step, self._interp, r)


# The widening of the blur of the light of an image trait by the PSF of
# its image, beyond which it warns (see RPTraitImage.check_psf)
_IMAGE_BLUR_WIDENING_WARNING = 0.05


class RPTraitImage(RPTrait):
    """
    The light of an observed image (e.g. of HST or JWST), as the face-on
    light of a map in the plane of the disk. The map has nx by ny square
    cells of side step (arcsec), those of the map trait
    (see RPTraitMap), whose densities its galaxy makes from the image at
    each evaluation, by the geometry of the disk (its centre, position
    angle and inclination; at the radius of each cell in a warped disk):
    a I(x, y) cos(incl), I the image at the position (x, y) on the sky
    of the centre of the cell, and a, a parameter, the light of the
    model per unit of the image. Seen with the same geometry, a thin
    disk of it is a times the image, whatever its inclination: its light
    says nothing of the geometry, which the kinematics give (as
    KinMS_fitter's skySampler; a photometric inclination goes in as a
    prior on the inclination of the disk). The light of a thick disk of
    it is the image smeared along the minor axis by about h sin(incl), h
    its height.

    The image is placed on the sky by its world coordinates (its RA and
    Dec), as observations are, and moved by the offsets dx and dy
    (arcsec, +x to the west and +y to the north), two parameters, if
    fitted (offsets): e.g. for an error of its astrometry. Its pixels
    that are not finite are 0, and so is the light of the cells off the
    image: mask the image beforehand (e.g. prep.grown_mask) to keep its
    noise out. Its cells take the image at their centres (bilinear
    interpolation), so they should be no larger than its pixels (a
    warning says if they are), and spread it over the plane of the disk
    as those of a map do (see RPTraitMap and interp).

    The image is blurred by its own PSF, and the model of each
    observation blurs its light again by the PSF of its instrument: its
    psf, if given, makes a warning if that widens the blur of the light
    by more than _IMAGE_BLUR_WIDENING_WARNING (see check_psf). Near
    edge-on, the image says little of the face-on light.

    Its parameters: m, the densities of the cells, row by row, which its
    galaxy makes (not parameters of configurations), first (the kernels
    of the map read them); a; and dx and dy, if offsets.

    Configurations give the image by its FITS file (see from_file); one
    made from an image in Python has no configuration (see dump).

    Parameters
    ----------
    data : ndarray
        The image.
    coords : Coords
        Its world coordinates (see Coords).
    size : Sequence of int
        The number of cells along x and along y, [nx, ny].
    step : float
        The side of the cells (arcsec).
    interp : str, optional
        How the density spreads over the cells: 'linear' (the default)
        or 'nearest' (see RPTraitMap).
    psf : PSF, optional
        The PSF of the image.
    offsets : bool, optional
        Whether the offsets of the image are fitted; False by default.
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid, or the file is not of an image.
    """

    config_titles = dict(
        file='File',
        size='Cells',
        step='Cell size',
        interp='Interpolation',
        psf='PSF',
        offsets='Fitted offsets')
    config_start = dict(size=[10, 10], step=2)

    config_constructors = ('from_file',)

    @staticmethod
    def type() -> str:
        return 'image'

    @staticmethod
    def type_title() -> str:
        return 'Observed image'

    @staticmethod
    def uid() -> int:
        # The kernels of the map, which read its cells, its first
        # parameters
        return RPT_UID_MAP

    def dump(self) -> dict[str, Any]:
        if self._file is None:
            raise TypeError(
                "the image trait was made from an image in Python, which has "
                "no configuration; make it from a file (see "
                "RPTraitImage.from_file)")
        info = super().dump() | dict(
            file=dump_data_file(self._file),
            size=list(self._size), step=self._step, interp=self._interp,
            offsets=self._offsets)
        if self._psf is not None:
            info['psf'] = psf_parser.dump(self._psf)
        return info

    @classmethod
    def from_file(
            cls,
            file: DataFile,
            size: _MapSize,
            step: _MapStep,
            interp: _MapInterp = 'linear',
            psf: PSF | None = None,
            offsets: bool = False,
            name: str | None = None
    ) -> RPTraitImage:
        """
        Make an image trait of the image of a FITS file.

        Parameters
        ----------
        file : str or tuple
            The file: a filename, or a filename and the HDU of the
            image.
        size, step, interp, psf, offsets, name
            As those of RPTraitImage.

        Returns
        -------
        RPTraitImage
            The trait.

        Raises
        ------
        ValueError
            If an option is not valid, or the file is not of an image.
        """
        check_options(RPTraitImage.from_file, locals())
        with errors_at('file'):
            data, coords = read_data(file)
        trait = cls(data, coords, size, step, interp, psf, offsets, name)
        trait._file = file
        return trait

    def __init__(
            self,
            data: np.ndarray,
            coords: Coords,
            size: _MapSize,
            step: _MapStep,
            interp: _MapInterp = 'linear',
            psf: PSF | None = None,
            offsets: bool = False,
            name: str | None = None
    ):
        check_options(RPTraitImage.__init__, locals())
        super().__init__(name=name)
        self._size, self._step = _map_grid(size, step)
        self._interp = interp
        if data.ndim != 2:
            raise ValueError(
                f"the data of an image trait must be an image; they have "
                f"{data.ndim} axes")
        self._data = np.where(np.isfinite(data), data, 0).astype(float)
        self._grid = make_grid(
            data.shape[::-1], coords.step, coords.rpix, coords.rval,
            coords.rota)
        pixel = min(abs(s) for s in coords.step[:2])
        if self._step > pixel * (1 + 1e-9):
            warn(
                f"the cells of the image trait ({self._step:g} arcsec) are "
                f"larger than the pixels of its image ({pixel:g} arcsec): "
                f"they take the image at their centres, and miss its "
                f"light between them")
        # The file of one made from a file: its configuration;
        # see from_file and dump
        self._file: DataFile | None = None
        self._psf = psf
        self._offsets = bool(offsets)

    def size(self) -> tuple[int, int]:
        """Return the numbers of cells along x and y, (nx, ny)."""
        return self._size

    def step(self) -> float:
        """Return the side of the cells (arcsec)."""
        return self._step

    def interp(self) -> str:
        """Return how the density spreads over the cells."""
        return self._interp

    def offsets(self) -> bool:
        """Check whether the offsets of its image are fitted."""
        return self._offsets

    def consts(self) -> tuple[float, ...]:
        return (*self._size, self._step, self._interp == 'linear')

    def axisymmetric(self) -> bool:
        return False

    def params_sm(self) -> dict[str, ParamDesc]:
        # A has no unit: that of the image is not known
        nx, ny = self._size
        params = dict(
            m=ParamVectorDesc(
                nx * ny, title='Cell densities',
                desc="the face-on light of each cell, row by row (made by "
                     "the galaxy)", default=1),
            a=ParamScalarDesc(
                title='Light per image unit',
                desc="the light per unit of the image", default=1))
        if self._offsets:
            params |= dict(
                dx=ParamScalarDesc(
                    title='Offset (west)',
                    desc="the offset of the image to the west",
                    unit='arcsec', default=0),
                dy=ParamScalarDesc(
                    title='Offset (north)',
                    desc="the offset of the image to the north",
                    unit='arcsec', default=0))
        return params

    def amplitudes(self) -> tuple[str, ...]:
        # The light of the cells, m; a is per unit of the image
        return ('m',)

    def from_galaxy(self) -> ImageInput:
        return ImageInput(('m',))

    def has_analytical_integral(self) -> bool:
        return True

    def has_tail(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        # As that of a map, of the cells m
        return np.sum(np.abs(params['m'])) * self._step ** 2

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        return float(np.sum(params['m'])) * self._step ** 2

    def azimuthal_edges(
            self,
            r: np.ndarray,
            params: dict[str, np.ndarray],
            subrnodes: Sequence[float]
    ) -> np.ndarray | None:
        return _map_azimuthal_edges(self._size, self._step, self._interp, r)

    def face_on(
            self,
            params: dict[str, np.ndarray],
            x: np.ndarray,
            y: np.ndarray,
            incl: np.ndarray,
            origin: tuple[float, float]
    ) -> np.ndarray:
        """
        Return the densities of its cells (see the class), row by row.

        Parameters
        ----------
        params : dict
            The values of its parameters a, and dx and dy if offsets.
        x, y : np.ndarray
            The positions on the sky of the centres of the cells
            (arcsec, in the frame of origin; see frame_to_pixels), of
            shape (ny, nx).
        incl : np.ndarray
            The inclination of the disk at each cell (degrees), of their
            shape or one.
        origin : tuple of float
            The RA and Dec (degrees) of the origin of the frame.

        Returns
        -------
        np.ndarray
            The densities.
        """
        dx, dy = (params['dx'], params['dy']) if self._offsets else (0, 0)
        px, py = frame_to_pixels(
            x - dx, y - dy, origin, self._grid)
        image = scipy.ndimage.map_coordinates(
            self._data, [py, px], order=1, mode='constant', cval=0)
        # |cos|, as the thin disk kernel divides by: beyond 90 degrees
        # the disk is seen from below, and its light is not negative
        return (params['a'] * image * np.abs(np.cos(np.radians(incl)))).ravel()

    def check_coverage(
            self,
            x: np.ndarray,
            y: np.ndarray,
            origin: tuple[float, float],
            label: str
    ) -> None:
        """
        Warn (see warn) if its image covers none of the given positions
        on the sky (arcsec, in the frame of origin; see face_on): e.g.
        its map about the origin, whose light would then be none,
        because the world coordinates of the image or of the
        observations are wrong.

        Parameters
        ----------
        x, y : np.ndarray
            The positions.
        origin : tuple of float
            The RA and Dec (degrees) of the origin of the frame.
        label : str
            What has the trait, for the message (e.g. "the disk of
            'gas'").
        """
        px, py = frame_to_pixels(x, y, origin, self._grid)
        nx, ny = self._grid.size[:2]
        if np.any((px >= -0.5) & (px <= nx - 0.5)
                  & (py >= -0.5) & (py <= ny - 0.5)):
            return
        centre_x, centre_y = frame_to_pixels(
            np.zeros(1), np.zeros(1), origin, self._grid)
        warn(
            f"the image of the image trait of {label} "
            f"covers none of its map about the origin of the frame of the "
            f"model (RA {origin[0]:.6f}, Dec {origin[1]:.6f}), which is at "
            f"its pixel ({centre_x[0]:.1f}, {centre_y[0]:.1f}) by their RA "
            f"and Dec: the disk has no light unless its centre is far "
            f"from the origin; check the world coordinates of the image "
            f"and of the observations")

    def check_psf(self, psf: PSF | None) -> None:
        """
        Warn (see warn) if the PSF of its image (if given) widens the
        blur of its light in the model of an observation by more than
        _IMAGE_BLUR_WIDENING_WARNING: the model blurs the image again by
        the PSF of the instrument (psf), and the widths of the two add
        in quadrature. Their widths are their rms radii, drawn on the
        pixels of the image; a PSF that varies along the spectral axis
        is not compared.
        """
        if self._psf is None or psf is None or psf.varies():
            return
        step = tuple(abs(s) for s in self._grid.coords.step[:2])
        own, other = (_rms_radius(p, step) for p in (self._psf, psf))
        widening = np.hypot(1, own / other) - 1
        if widening > _IMAGE_BLUR_WIDENING_WARNING:
            warn(
                f"the image of the image trait is blurred by its PSF "
                f"({own:.3g} arcsec rms) by {own / other:.0%} of the PSF of "
                f"the instrument ({other:.3g} arcsec rms): the model blurs "
                f"its light by both, {widening:.0%} more than the data")


def _rms_radius(psf: PSF, step: tuple[float, float]) -> float:
    """
    Return the rms radius (arcsec) of a PSF, drawn on pixels of the
    given size (arcsec).
    """
    image = psf.asarray(step)
    ny, nx = image.shape
    j, i = np.mgrid[0:ny, 0:nx]
    x, y = (i - nx // 2) * step[0], (j - ny // 2) * step[1]
    return float(np.sqrt(np.sum(image * (x ** 2 + y ** 2)) / np.sum(image)))
