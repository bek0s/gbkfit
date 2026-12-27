"""
The observation of slitless spectra: the image of a grism (or prism)
exposure, its exposures, and where the light of a pixel lands along the
trace of the disperser (see pixel_footprints).
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, TypeAlias
import astropy.units
import numpy as np
import scipy.sparse
from annotated_types import Len
from pydantic import FiniteFloat, PositiveInt
from gbkfit.config import (
    BasicParser, Serializable, check_options)
from gbkfit.dataset import Data, DatasetSlitlessSpectra
from gbkfit.driver import Driver
from gbkfit.grid import (
    Grid, Offset, Rota, Rpix, Rval, Size, SpectralAxis, Step,
    VelocityConvention, grid_options, make_convention, make_cube_grid,
    vacuum_wavelength)
from gbkfit.instrument import (
    Instrument, SlitMask, Trace, slit_mask_parser, trace_parser)
from gbkfit.lensing import SourceGrid
from gbkfit.model import DataUnit, LinesTracer
from gbkfit.utils import iterutils
from ..noise import Noise
from ..plan import FluxScale, HostModelData, ModelData, ModelItem
from . import _model_cube, _moments
from ._cube_plan import CubePlan, SkyDrawing
from ._data_units import ItemUnits, LightUnit, data_unit
from ._footprints import pixel_footprint, pixel_footprints, unique_rows
from ._options import Oversampling2, Subpixels
from ._sparse_sums import SparseSumsPlan
from .base import DType, ObservationSky, SkyOptions
from .depth import Depth
from .weights import Weights

__all__ = [
    'Exposure',
    'ObservationSlitlessSpectra',
    'exposure_parser',
    'pixel_footprint',
    'pixel_footprints'
]


# An offset on the sky or on the detector (x, y; arcsec)
_Offset: TypeAlias = Annotated[Sequence[Offset], Len(2, 2)]


class Exposure(Serializable):
    """
    An exposure combined into the image of slitless spectra
    (see ObservationSlitlessSpectra): of the sky at an offset from the
    instrument (e.g. after a nod of the telescope), with its image moved
    by an offset (e.g. back by the nod, when the reduction aligns the
    exposures on the sky) and weighted. Spectra whose background is
    subtracted with the exposures of the other nods
    (e.g. A - (B + C) / 2) are the exposures of the nods of weights 1,
    -1/2 and -1/2.

    Parameters
    ----------
    sky_offset : Sequence of float, optional
        The offset of the sky (x, y; arcsec along the axes of the
        image): the light of each place of the sky passes the slit mask
        and lands on the detector as that of the place plus the offset.
    image_offset : Sequence of float, optional
        The offset of its image (x, y; arcsec).
    weight : float, optional
        Its weight.

    Raises
    ------
    ValueError
        If an offset is not two numbers.
    """

    config_titles = dict(
        sky_offset='Sky offset',
        image_offset='Image offset',
        weight='Weight')

    def dump(self) -> dict[str, Any]:
        return dict(
            sky_offset=list(self._sky_offset),
            image_offset=list(self._image_offset), weight=self._weight)

    def __init__(
            self,
            sky_offset: _Offset = (0, 0),
            image_offset: _Offset = (0, 0),
            weight: FiniteFloat = 1
    ):
        check_options(Exposure.__init__, locals())
        self._sky_offset = tuple(float(value) for value in sky_offset)
        self._image_offset = tuple(float(value) for value in image_offset)
        self._weight = float(weight)

    def sky_offset(self) -> tuple[float, float]:
        """Return the offset of the sky (arcsec)."""
        return self._sky_offset

    def image_offset(self) -> tuple[float, float]:
        """Return the offset of its image (arcsec)."""
        return self._image_offset

    def weight(self) -> float:
        """Return its weight."""
        return self._weight


exposure_parser = BasicParser(Exposure)


class ObservationSlitlessSpectra(ObservationSky):
    """
    Slitless spectra: the image of a grism (or prism) exposure, where
    the light of each wavelength lands away from its place on the sky.
    The light of each wavelength of an emission line lands on the
    detector moved by the trace of the disperser (e.g. in the wide-field
    slitless spectroscopy of JWST NIRCam or NIRISS).

    The model is a spectral cube of the sky around the image, seen
    through the instrument (its PSF, which can vary with wavelength), of
    the channels of its spectral axis (km/s, whose wavelengths are rest
    (1 + v / c), or rest exp(v / c) of log velocities). Each of its
    pixels and channels lands on the detector moved by the trace
    (dx, dy) of the wavelengths of the channel: its light is spread
    evenly from the position of the start of the channel to that of its
    end (see pixel_footprint). The image is the light (integrated over
    velocity, as moment 0) that lands on each pixel.

    The grid of the image is that of the detector, with the world
    coordinates of the undispersed light (see DatasetSlitlessSpectra);
    the cube of the model covers the sky whose light of the channels can
    land on the image (the reach of the trace at the corners of the
    image, then at those of that sky: the trace changes slowly across
    the detector). The trace (see Trace) gives the offsets of each
    wavelength (in vacuum: of a rest wavelength in air, the channels are
    taken at their wavelengths in vacuum) from the place of its
    undispersed light: the same at every place (see TracePolynomial), or
    varying across the detector (see TraceGrismConf). The spectral axis
    covers the lines; the continuum is not modelled.

    A slit mask in front of the disperser (e.g. the shutters of JWST
    NIRSpec; see SlitMask) lets only the light of its open parts
    through: the light of each pixel of the sky, seen through the PSF,
    is clipped to them, and the open parts are dispersed by the trace
    where they are. The light from across a shutter thus lands on the
    detector moved along the dispersion, as that of other wavelengths.
    The spectrograph after the slit mask then blurs the spectra by its
    own LSF (the instrument's, with a slit mask), along the trace.

    The light within each pixel of the sky is spread evenly over it; the
    sky can be sampled by sky_sampling pixels for each pixel of the
    image along each axis, to place the light within a pixel
    (e.g. across shutters of a few pixels). Where the trace moves the
    light by about a pixel or more across a line, this matters: of a
    disk of a few pixels moved a pixel by each 30 km/s, the image of
    whole pixels errs by 6% of its peak, of 3 pixels each way by 0.7%.
    The image can combine several exposures, of the sky at offsets
    (e.g. nods), with weights (e.g. to subtract the background as the
    reduction did; see Exposure). An image resampled from the detector
    by drizzle, of a square kernel of a pixel (e.g. rectified spectra),
    takes the light of each pixel of the detector by overlap: its light
    lands spread by a pixel more (see pixel_footprint), of the pixels of
    the detector taken of the size of its own.

    Its options are those below, then those of every observation on the
    sky (see ObservationSky). Data it is made for give those of its grid
    (given too, they serve only without data); without data, size is
    required.

    Parameters
    ----------
    spectral : SpectralAxis
        The spectral axis of the model (see SpectralAxis): its
        step, the width of its channels (km/s), is required (a channel
        narrower than a pixel of the detector along the trace is needed
        to resolve the lines), and its rest wavelength, which the trace
        takes; its velocities are optical (the default) or log. By
        default, its channels span 1000 km/s, centred on 0.
    trace : Trace
        The trace of the disperser.
    size : int or Sequence of int, optional
        The number of pixels of the image (nx, ny).
    step, rpix, rval : float or Sequence of float, optional
        The world coordinates of the image (see Coords); without data, a
        step of 1, rval 0, and rpix the centre by default.
    rota : float, optional
        The rotation of the image on the sky; 0 by default without data.
    slit_mask : SlitMask, optional
        The slit mask in front of the disperser, if any.
    exposures : Exposure or Sequence of Exposure, optional
        The exposures combined into the image; one, of the sky as it is,
        by default.
    sky_sampling : int, optional
        The pixels of the sky for each pixel of the image, along each
        axis.
    resampled : bool, optional
        Whether the image was resampled from the detector by drizzle.

    Raises
    ------
    ValueError
        If the spectral axis has no step or no rest wavelength, there
        are no exposures, sky_sampling is not an integer of at least 1,
        or an option of every observation on the sky is not valid
        (see ObservationSky).

    References
    ----------
    Fruchter, A. S., & Hook, R. N. 2002, PASP, 114, 144 (drizzle)
    """

    dataset_class = DatasetSlitlessSpectra

    spectral_view = True
    orbit_stars = None

    # The image has no spectral axis: wavelength and position share the
    # axes of the detector
    spectral_axis = None

    config_titles = dict(
        trace='Trace',
        slit_mask='Slit mask',
        exposures='Exposures',
        sky_sampling='Sky sampling',
        resampled='Resampled by drizzle')

    @staticmethod
    def type() -> str:
        return 'slitless_spectra'

    @staticmethod
    def type_title() -> str:
        return 'Slitless spectra (grism)'

    @classmethod
    def _options_from_data(
            cls, dataset: DatasetSlitlessSpectra, options: dict[str, Any]
    ) -> dict[str, Any]:
        return grid_options(dataset.grid())

    def _dump_options(
            self, prefix: str, dump_path: bool, overwrite: bool
    ) -> dict[str, Any]:
        return dict(
            spectral=self._spectral.dump(),
            trace=trace_parser.dump(
                self._trace, prefix=prefix, dump_path=dump_path,
                overwrite=overwrite),
            slit_mask=slit_mask_parser.dump(self._slit_mask),
            exposures=exposure_parser.dump(list(self._exposures)),
            sky_sampling=self._sky_sampling,
            resampled=self._resampled)

    def _kind_options(self) -> dict[str, Any]:
        return grid_options(self.grid()) | dict(
            spectral=self._spectral, trace=self._trace,
            slit_mask=self._slit_mask, exposures=self._exposures,
            sky_sampling=self._sky_sampling, resampled=self._resampled)

    def __init__(
            self,
            spectral: SpectralAxis,
            trace: Trace,
            size: Size | None = None,
            step: Step | None = None,
            rpix: Rpix | None = None,
            rval: Rval | None = None,
            rota: Rota | None = None,
            slit_mask: SlitMask | None = None,
            exposures: Exposure | Sequence[Exposure] | None = None,
            sky_sampling: PositiveInt = 1,
            resampled: bool = False,
            source_grid: SourceGrid | None = None,
            instrument: Instrument | None = None,
            tracer: LinesTracer | None = None,
            pixel_weights: Weights | None = None,
            flux_scale: str | None = None,
            offsets: Mapping[str, bool] | None = None,
            noise: Noise | None = None,
            oversampling: Oversampling2 = (1, 1),
            subpixels: Subpixels = 1,
            depth: Depth | None = None,
            dtype: DType | None = None,
            fft_dtype: DType = 'float64',
            name: str | None = None,
            unit: str | None = None
    ):
        check_options(ObservationSlitlessSpectra.__init__, locals())
        grid = self._options(dict(
            size=size, step=step, rpix=rpix, rval=rval, rota=rota))
        rest = spectral.rest()
        if spectral.step() is None:
            raise ValueError(
                "the spectral axis of slitless spectra needs the width of its "
                "channels (step)")
        if rest is None or not rest.unit.is_equivalent(astropy.units.m):
            raise ValueError(
                f"the spectral axis of slitless spectra needs a rest "
                f"wavelength (rest); it is {rest}")
        self._spectral = _moments.cube_spectral_axis(spectral.replaced(
            SpectralAxis(convention=make_convention(
                spectral.convention(), rest))))
        exposures = (
            (Exposure(),) if exposures is None
            else iterutils.tuplify(exposures))
        if not exposures:
            raise ValueError("slitless spectra need at least one exposure")
        self._trace = trace
        self._slit_mask = slit_mask
        self._exposures = exposures
        self._sky_sampling = sky_sampling
        self._resampled = resampled
        super().__init__(
            self._make_grid(**grid), source_grid, instrument, tracer,
            pixel_weights, flux_scale, offsets, noise, oversampling,
            subpixels, depth, dtype, fft_dtype, name, unit)

    def spectral(self) -> SpectralAxis:
        """Return the spectral axis of the model."""
        return self._spectral

    def trace(self) -> Trace:
        """Return the trace of the disperser."""
        return self._trace

    def slit_mask(self) -> SlitMask | None:
        """Return the slit mask in front of the disperser, if any."""
        return self._slit_mask

    def exposures(self) -> tuple[Exposure, ...]:
        """Return the exposures combined into the image."""
        return self._exposures

    def sky_sampling(self) -> int:
        """Return the pixels of the sky for each pixel of the image."""
        return self._sky_sampling

    def resampled(self) -> bool:
        """Check whether the image was resampled from the detector."""
        return self._resampled

    def _measured_pixels(self) -> np.ndarray:
        # The light of every pixel of the sky it sees is dispersed
        # across the image, see _plan
        _, size = self._sky(self._channel_edges())
        k = self._sky_sampling
        return np.ones((size[1] * k, size[0] * k), dtype=bool)

    def keys(self) -> tuple[str, ...]:
        return ('spectra',)

    def light_items(self) -> tuple[str, ...]:
        return ('spectra',)

    def flux_scale_kinds(self) -> dict[str, FluxScale]:
        # Each line of the image along the dispersion, that over which
        # the trace moves the most across the channels at the centre of
        # the image: x, the last axis of the image, or y
        edges = self._channel_edges()[[0, -1], [0, 1]]
        centre = (np.array(self.size()) - 1) / 2
        dx, dy = self._trace.offsets(edges, *centre)
        axis = 1 if abs(dx[1] - dx[0]) >= abs(dy[1] - dy[0]) else 0
        # The image is of the shape (y, x): a line along x at each y
        nrows = self.size()[1] if axis == 1 else self.size()[0]
        return (
            super().flux_scale_kinds()
            | dict(per_row=FluxScale(('spectra',), axis, nrows)))

    def make_dataset(
            self, items: Mapping[str, Data]
    ) -> DatasetSlitlessSpectra:
        return DatasetSlitlessSpectra(
            items['spectra'], **grid_options(self.grid(), sizes=False),
            footprint=self.footprint())

    def _data_unit(
            self,
            units: ItemUnits | None,
            light: LightUnit | None
    ) -> DataUnit | None:
        # The light of a pixel is integrated over the lines, as moment
        # 0
        return data_unit(
            units, 'spectra', abs(self.step()[0] * self.step()[1]), True,
            light)

    def blurring_parts(self) -> tuple[str, ...]:
        # Without a slit mask, the PSF along the trace is their LSF
        parts = super().blurring_parts()
        if self._slit_mask is None:
            return tuple(part for part in parts if part != 'lsf')
        return parts

    def linear_in_light(self) -> bool:
        # Its dispersed spectra of the light, through its instrument:
        # linear
        return True

    def model_can_have_missing_values(self) -> bool:
        return False

    def _check_options(self, options: SkyOptions) -> None:
        if options.pixel_weights is not None:
            raise ValueError(
                "slitless spectra do not support pixel_weights yet")
        if options.instrument.lsf() is not None and self._slit_mask is None:
            raise ValueError(
                "slitless spectra without a slit mask have no LSF: the PSF "
                "along the trace sets their resolution; remove the LSF of "
                "the instrument, or give the slit mask")

    def model_sky_sampling(
            self
    ) -> tuple[tuple[float, float], tuple[int, int]]:
        # The sky in sub-pixels, sky_sampling of them across a pixel of
        # the image
        step, k = self.step(), self._sky_sampling
        oversampling = self._sky_options.oversampling
        return (step[0] / k, step[1] / k), (oversampling[0], oversampling[1])

    def _plan(
            self, driver: Driver, drawing: SkyDrawing
    ) -> SlitlessSpectraPlan:
        options = self._sky_options
        edges = self._channel_edges()
        offset, size = self._sky(edges)
        rpix, k = self.rpix(), self._sky_sampling
        pixels, _ = self.model_sky_sampling()
        # The centre of sub-pixel i of the sky is at offset - 1/2 +
        # (i + 1/2) / k pixels of the image
        model_cube = _model_cube.ModelCube.from_options(
            make_cube_grid(
                (size[0] * k, size[1] * k), pixels,
                ((rpix[0] - offset[0] + 0.5) * k - 0.5,
                 (rpix[1] - offset[1] + 0.5) * k - 0.5),
                self.rval(), self.rota(), self._spectral),
            options, oversampling=options.oversampling + (1,),
            smooth_weights=False)
        dispersion = self._dispersion(edges, size, offset)
        return SlitlessSpectraPlan(
            model_cube, dispersion, self.grid(), driver, drawing, options)

    def _channel_edges(self) -> np.ndarray:
        """
        Return the wavelengths (m, in vacuum, as the traces take them)
        of the edges of each channel of the model (one row each) at
        their velocities: the rest wavelength in vacuum times their
        1 + z (see VelocityConvention.factor; of optical velocities
        1 + v / c, of log ones exp(v / c)).
        """
        spectral = self._spectral
        step = spectral.step()
        rest = spectral.rest().to_value(astropy.units.m)
        if spectral.medium() == 'air':
            # The axis takes the refractive index of air at the rest
            # wavelength, see VelocityConvention: the wavelengths in air
            # and in vacuum are the same multiples of their rests
            rest = vacuum_wavelength(rest)
        centres = spectral.rval() + step * (
            np.arange(spectral.size()) - spectral.rpix())
        velocities = centres[:, None] + np.array([-0.5, 0.5]) * step
        convention = VelocityConvention(
            spectral.rest(), spectral.medium(), spectral.convention())
        return rest * convention.factor(velocities)

    def _pixels(self, offset: Sequence[float]) -> np.ndarray:
        """
        Return an offset (arcsec along the axes of the image) in pixels.
        """
        return np.asarray(offset, dtype=float) / np.asarray(self.step())

    def _sky(
            self, edges: np.ndarray
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """
        Return the sky of the cube, the pixels whose light of some
        channel (of the edges of its wavelengths) can land on the image
        in some exposure, through the slit mask if any: its offset from
        the image (pixels) and its size, and a pixel more each way (of
        the footprints of the pixels; two of resampled pixels).
        """
        los, his = [], []
        for exposure in self._exposures:
            lo, hi = self._reach(edges, self._pixels(exposure.image_offset()))
            if self._slit_mask is not None:
                # The pixels that overlap its rectangles
                rectangles = self._slit_mask.rectangles()
                x = self.rpix()[0] + rectangles[:, :2] / self.step()[0]
                y = self.rpix()[1] + rectangles[:, 2:] / self.step()[1]
                lo = np.maximum(lo, [x.min() - 0.5, y.min() - 0.5])
                hi = np.minimum(hi, [x.max() + 0.5, y.max() + 0.5])
            if np.all(lo <= hi):
                sky_offset = self._pixels(exposure.sky_offset())
                los.append(lo - sky_offset)
                his.append(hi - sky_offset)
        if not los:
            raise ValueError(
                "no light of the sky can land on the image of the slitless "
                "spectra; check the slit mask and the exposures")
        margin = 2 if self._resampled else 1
        lo = np.floor(np.min(los, axis=0)) - margin
        hi = np.ceil(np.max(his, axis=0)) + margin
        offset = (int(lo[0]), int(lo[1]))
        return offset, (int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1)

    def _reach(
            self, edges: np.ndarray, image_offset: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the box (its lower and upper corners, pixels) of the
        places on the detector whose light of some channel can land on
        the image moved by image_offset (pixels): of the reach of the
        trace at the corners and the edges of the image, then of that
        box (the trace changes slowly across the detector).
        """
        width, height = self.size()
        lo = -image_offset
        hi = np.array([width - 1, height - 1]) - image_offset
        for _ in range(2):
            x, y = (a.ravel() for a in np.meshgrid(
                np.linspace(lo[0], hi[0], 5), np.linspace(lo[1], hi[1], 5)))
            dx, dy = self._trace.offsets(edges.ravel()[:, None], x, y)
            lo = np.array([-dx.max(), -dy.max()]) - image_offset
            hi = (
                np.array([width - 1 - dx.min(), height - 1 - dy.min()])
                - image_offset)
        return lo, hi

    def _dispersion(
            self,
            edges: np.ndarray,
            size: tuple[int, int],
            offset: tuple[int, int]
    ) -> scipy.sparse.csr_array:
        """
        Return the matrix that disperses the cube of the model
        (flattened, of shape (nz, ny, nx), of sky_sampling pixels for
        each pixel of the sky of the given size, offset from the image)
        into the image (flattened). For each exposure, the footprint
        (see pixel_footprints) of each pixel of the cube (of each of its
        parts open in the slit mask, if any) at its place in the
        exposure, moved by the trace there from the start of each
        channel (of the edges of its wavelengths) to its end, and by the
        offset of the image of the exposure; times the weight of the
        exposure, the area of the part (pixels of the image: each pixel
        of the cube holds the light of a pixel of the image over its
        area) and the width of the channel (km/s), so that the image is
        the light integrated over velocity.
        """
        k = self._sky_sampling
        nx, ny = size[0] * k, size[1] * k
        # The pixel of the image of each pixel of the cube, and the
        # centre of the latter from that of the former, both in pixels
        # of the image: the footprints of the same centres and segments
        # are the same in every pixel
        j, i = (a.ravel() for a in np.mgrid[:ny, :nx])
        base = np.column_stack([offset[0] + i // k, offset[1] + j // k])
        centres = np.column_stack(
            [(i % k + 0.5) / k - 0.5, (j % k + 0.5) / k - 0.5])
        sizes = np.full(centres.shape, 1 / k)
        matrix = scipy.sparse.csr_array(
            (self.size()[0] * self.size()[1], len(edges) * nx * ny))
        for exposure in self._exposures:
            index, parts, part_sizes = self._open_parts(
                base, centres + self._pixels(exposure.sky_offset()), sizes)
            if not len(index):
                # No part of the sky of the cube is open in this
                # exposure, whose light cannot land on the image;
                # see _sky
                continue
            matrix = matrix + self._footprints_matrix(
                edges, nx * ny, base[index], index, parts, part_sizes,
                self._pixels(exposure.image_offset()), exposure.weight())
        return matrix.tocsr()

    def _open_parts(
            self, base: np.ndarray, centres: np.ndarray, sizes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the parts of boxes (of the pixels base, the centres from
        them and the sizes, in pixels of the image) open in the slit
        mask: the box of each part, its centre (from its pixel) and its
        sizes; the whole boxes without a slit mask.
        """
        if self._slit_mask is None:
            return np.arange(len(base)), centres, sizes
        rpix, step = np.asarray(self.rpix()), np.asarray(self.step())
        index, parts, part_sizes = self._slit_mask.clip(
            (base + centres - rpix) * step, sizes * step, step)
        return index, parts / step + rpix - base[index], part_sizes / step

    def _footprints_matrix(
            self,
            edges: np.ndarray,
            npixels: int,
            base: np.ndarray,
            index: np.ndarray,
            centres: np.ndarray,
            sizes: np.ndarray,
            image_offset: np.ndarray,
            weight: float
    ) -> scipy.sparse.coo_array:
        """
        Return the matrix of the footprints of boxes of the cube
        (see _dispersion): of the pixels base (of the image), the
        centres from them and the sizes (pixels of the image), of the
        pixels index of the cube (of npixels per channel), with the
        image moved by image_offset (pixels) and weighted.
        """
        width, height = self.size()
        nboxes = len(index)
        # The segment of each box and channel from its pixel, of the
        # trace at its place, and its sizes
        dx, dy = self._trace.offsets(edges[:, :, None], *(base + centres).T)
        x0 = centres[:, 0] + image_offset[0]
        y0 = centres[:, 1] + image_offset[1]
        rows = np.concatenate([
            np.stack([x0 + dx[:, 0], y0 + dy[:, 0], x0 + dx[:, 1],
                      y0 + dy[:, 1]], axis=-1).reshape(-1, 4),
            np.tile(sizes, (len(edges), 1))], axis=1)
        # The footprints of the distinct rows, moved to each pixel: one
        # per channel and centre of a trace the same at every place
        distinct, inverse = unique_rows(rows)
        segment, p, q, weights = pixel_footprints(
            distinct[:, 0:2], distinct[:, 2:4], distinct[:, 4:6],
            'triangle' if self._resampled else 'box')
        counts = np.bincount(segment, minlength=len(distinct))
        first = np.cumsum(counts) - counts
        counts, first = counts[inverse], first[inverse]
        row = np.repeat(np.arange(len(inverse)), counts)
        entry = (
            np.repeat(first - (np.cumsum(counts) - counts), counts)
            + np.arange(counts.sum()))
        channel, box = np.divmod(row, nboxes)
        p = p[entry] + base[box, 0]
        q = q[entry] + base[box, 1]
        weights = (
            weights[entry] * np.prod(sizes[box], axis=-1)
            * abs(self._spectral.step()) * weight)
        inside = (p >= 0) & (p < width) & (q >= 0) & (q < height)
        voxel = channel * npixels + index[box]
        return scipy.sparse.coo_array(
            (weights[inside], (q[inside] * width + p[inside], voxel[inside])),
            shape=(width * height, len(edges) * npixels))


class SlitlessSpectraPlan(CubePlan):
    """
    The evaluation of ObservationSlitlessSpectra: the cube of the sky
    (see CubePlan), then its dispersion into the image of the grid of
    the detector, the sums of its voxels with the weights of a sparse
    matrix (see SparseSumsPlan). The detector records the image, so the
    noise of its mock data goes in there.
    """

    def __init__(
            self,
            model_cube: _model_cube.ModelCube,
            dispersion: scipy.sparse.csr_array,
            grid: Grid,
            driver: Driver,
            drawing: SkyDrawing,
            options: SkyOptions
    ):
        # Without pixel weights, which
        # ObservationSlitlessSpectra._check_options refuses
        super().__init__(model_cube, driver, drawing, options)
        dtype = options.dtype
        self._dispersion = SparseSumsPlan(dispersion, driver, dtype)
        size = grid.size
        self._image = driver.mem_alloc_d((1, size[0] * size[1]), dtype)
        self._shape = size[::-1]
        self._grid = grid

    def has_exact_errors(self) -> bool:
        return True

    def _exact_errors(
            self, noise: Noise, recorded: np.ndarray
    ) -> dict[str, np.ndarray]:
        # The noise is in the image of the recorded cube
        return dict(spectra=noise.sigma(self._grid, self._image_of(recorded)))

    def _measure(self) -> ModelData:
        cube = self._model_cube_plan.cube()
        self._dispersion.evaluate(cube.reshape(1, 1, cube.size), self._image)
        return dict(spectra=ModelItem(self._image.reshape(self._shape)))

    def _mock_once(
            self,
            recorded: np.ndarray,
            noise: Noise,
            rng: np.random.Generator
    ) -> HostModelData:
        image = self._image_of(recorded)
        image += noise.draw(
            rng, self._grid, self._model_cube.psf(), image.copy())
        return dict(spectra=ModelItem(image))

    def _image_of(self, recorded: np.ndarray) -> np.ndarray:
        """Return the image (on the host) of the recorded cube."""
        self._driver.mem_copy_h2d(recorded, self._model_cube_plan.cube())
        return self._to_host(self._measure())['spectra'].data
