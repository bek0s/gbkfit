"""
The cubes of the models of observations (see ModelCube): a model
evaluated on a finer grid, attenuated by the primary beam, convolved
with the PSF and the LSF and downscaled to the grid of the data; and
their evaluation on a driver (ModelCubePlan).
"""

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Self, TypeAlias

import astropy.units as u
import numpy as np
import scipy.ndimage
from astropy.stats import gaussian_fwhm_to_sigma

import gbkfit.units
from gbkfit.driver import DeviceArray, Driver, DriverFFT, check_array_size
from gbkfit.grid import Grid, GridData, VelocityConvention
from gbkfit.instrument import (
    LSF, PSF, ChannelLSF, LSFPoint, PSFPoint, PrimaryBeam, VelocityChannel)
from gbkfit.model import Extras
from gbkfit.utils import numutils

if TYPE_CHECKING:
    from .base import SkyOptions


_log = logging.getLogger(__name__)

# The unit of the velocities of the spectral axis
_KMS = u.km / u.s

# How much the LSF that does not vary may change across the channels of
# the data (in the dispersion of the Gaussian of its FWHM, from that of
# the middle channel) for one LSF to be drawn for all; it changes when a
# width in a unit of its own spans other km/s of the axis from channel
# to channel (e.g. one in km/s of the light across a wide band of
# optical velocities, see VelocityChannel.span)
_LSF_TOLERANCE = 0.01

# How an extra output is made from an array of a cube of ModelCube and
# the grid of the cube (e.g. cube_extra)
ExtraFunction: TypeAlias = Callable[
    [np.ndarray, Grid], GridData | np.ndarray]

# The grids of the extra outputs of ModelCube: that of the data, and the
# high-resolution one, on which the model is evaluated
_ON_THE_DATA = "On the grid of the data."
_ON_THE_HIGH_RES = (
    "On the grid on which the model is evaluated: that of the data, finer "
    "by the option oversampling of the observation, and padded for the "
    "convolution.")

# The titles and the descriptions of the extra outputs of ModelCube
# (see ModelCubePlan.evaluate)
_CUBE_EXTRAS = dict(
    dcube_lo=(
        "Model cube",
        "The model as the instrument records it, before it is measured "
        "(e.g. into moments): through the primary beam, the PSF and the "
        "LSF, downscaled and median-filtered (as the options of the "
        f"observation say). {_ON_THE_DATA}"),
    dcube_hi=(
        "Model cube (high resolution)",
        "The model through the primary beam, the PSF and the LSF, before "
        f"it is downscaled to the grid of the data. {_ON_THE_HIGH_RES}"),
    wcube_lo=(
        "Weights of the model cube",
        f"The weights of the model in each voxel. {_ON_THE_DATA}"),
    wcube_hi=(
        "Weights of the model cube (high resolution)",
        f"The weights of the model in each voxel. {_ON_THE_HIGH_RES}"),
    psf_lo=(
        "PSF",
        "The image of the point spread function, centred, on the pixels "
        "of the data."),
    psf_hi=(
        "PSF (high resolution)",
        "The image of the point spread function, centred, on the pixels "
        "of the grid of the model (or one of each channel, where it "
        "varies with the wavelength)."),
    lsf_lo=(
        "LSF",
        "The line spread function, centred, on the channels of the data."),
    lsf_hi=(
        "LSF (high resolution)",
        "The line spread function, centred, on the channels of the grid of "
        "the model (or one for each channel, where it varies with the "
        "wavelength)."),
    pcube_hi=(
        "PSF and LSF kernel",
        "The product of the PSF and the LSF, which convolves the model, as "
        "the FFT takes it: with its centre rolled to the first voxel. "
        f"{_ON_THE_HIGH_RES}"),
    pbeam_hi=(
        "Primary beam",
        "The primary beam that attenuates the model (one image, or one for "
        f"each channel). {_ON_THE_HIGH_RES}"))


class ModelCube:
    """
    A cube of the data of an observation, of the given grid (x, y and
    the spectral axis, its third axis), made from a model evaluated on a
    finer grid (oversampling times finer along each axis): the primary
    beam attenuates it (pointing at an offset from beam_centre, an RA
    and Dec, e.g. the phase centre of visibilities; by default from the
    reference pixel of the grid), the PSF and the LSF convolve it, it is
    downscaled to the grid, smoothed by a median filter of median_size
    pixels on the sky if given (as the data were: each channel takes the
    median of the median_size by median_size pixels about each, with
    zero beyond the edges). The weights are smoothed by the PSF and the
    LSF if smooth_weights. Its values are of dtype, and the FFTs of its
    convolutions of fft_dtype (at least as precise).
    """

    def __init__(
            self,
            grid: Grid,
            *,
            oversampling: tuple[int, int, int],
            primary_beam: PrimaryBeam | None,
            psf: PSF | None,
            lsf: LSF | None,
            smooth_weights: bool,
            dtype: np.dtype,
            fft_dtype: np.dtype,
            median_size: int | None = None,
            beam_centre: Sequence[float] | None = None
    ):
        # The low-resolution grid (the grid of the data); the
        # high-resolution one is made by the plan
        self._grid_lo = grid
        self._oversampling = oversampling
        self._primary_beam = primary_beam
        self._beam_centre = beam_centre
        self._psf = psf
        self._lsf = lsf
        self._smooth_weights = smooth_weights
        self._dtype = dtype
        self._fft_dtype = fft_dtype
        self._median_size = median_size
        # The LSF of all the channels of the data, if it is the same at
        # each (see axis_lsf), and the convention of their velocities
        self._convention = VelocityConvention.of(grid.coords.spectral)
        self._axis_lsf = None
        if lsf is not None and not lsf.varies():
            size, step = grid.size, grid.coords.step
            ends = grid.zero()[2] + step[2] * np.array(
                [0, (size[2] - 1) / 2, size[2] - 1])
            first, middle, last = (lsf.on(self._channel(v)) for v in ends)
            dispersions = [
                _equivalent_dispersion(x, step[2])
                for x in (first, middle, last)]
            if dispersions[1] == 0 or max(
                    abs(x / dispersions[1] - 1)
                    for x in dispersions) <= _LSF_TOLERANCE:
                self._axis_lsf = middle

    @classmethod
    def from_options(
            cls,
            grid: Grid,
            options: SkyOptions,
            *,
            oversampling: tuple[int, int, int],
            smooth_weights: bool,
            median_size: int | None = None
    ) -> Self:
        """
        Return the cube of a grid with the instrument (primary beam, PSF
        and LSF) and the dtypes of the options of an observation on the
        sky (see SkyOptions; the others as in ModelCube).
        """
        return cls(
            grid,
            oversampling=oversampling,
            primary_beam=options.instrument.primary_beam(),
            psf=options.instrument.psf(),
            lsf=options.instrument.lsf(),
            smooth_weights=smooth_weights,
            dtype=options.dtype,
            fft_dtype=options.fft_dtype,
            median_size=median_size)

    def grid(self) -> Grid:
        """Return its grid, that of the data."""
        return self._grid_lo

    def oversampling(self) -> tuple[int, int, int]:
        """Return its oversampling along each axis."""
        return self._oversampling

    def primary_beam(self) -> PrimaryBeam | None:
        """Return the primary beam that attenuates it, if any."""
        return self._primary_beam

    def beam_centre(self) -> Sequence[float] | None:
        """
        Return the RA and Dec that the pointing of its primary beam is
        an offset from, or None for the reference pixel of its grid.
        """
        return self._beam_centre

    def psf(self) -> PSF | None:
        """Return the PSF that convolves it, if any."""
        return self._psf

    def lsf(self) -> LSF | None:
        """Return the LSF, of widths of the light (see axis_lsf)."""
        return self._lsf

    def lsf_varies(self) -> bool:
        """
        Return whether the LSF is drawn at each channel of the data
        (see axis_lsfs): it varies, or its widths span other km/s of the
        axis from channel to channel (see _LSF_TOLERANCE).
        """
        return self._lsf is not None and self._axis_lsf is None

    def axis_lsf(self) -> ChannelLSF | None:
        """
        Return the LSF of all the channels of the data, on the spectral
        axis: at its middle channel, its widths in km/s of the axis
        there (see VelocityChannel.span). E.g. on an axis of optical
        velocities of the rest wavelength of a line of a galaxy at
        redshift 1.5, an LSF of 32 km/s of the light spans 80 km/s of
        the axis. None without an LSF, or if it is drawn at each channel
        (see lsf_varies and axis_lsfs).
        """
        return self._axis_lsf

    def axis_lsfs(self, velocities: np.ndarray) -> list[ChannelLSF]:
        """
        Return the LSF on the spectral axis at velocities of the axis
        (km/s; 1D), one for each: that of axis_lsf, or the LSF at each
        (see LSF.at), drawn there. The LSF must be given.
        """
        if self._axis_lsf is not None:
            return [self._axis_lsf] * len(velocities)
        lsfs = self._lsf.at(velocities * _KMS, self._convention)
        return [x.on(self._channel(v)) for x, v in zip(lsfs, velocities)]

    def _channel(self, velocity: float) -> VelocityChannel:
        """The channel of the data at a velocity of the axis (km/s)."""
        return VelocityChannel(
            float(velocity), self._grid_lo.coords.step[2], self._convention)

    def smooth_weights(self) -> bool:
        """Check whether the PSF and the LSF smooth the weights."""
        return self._smooth_weights

    def median_size(self) -> int | None:
        """Return the size of the median filter on the sky, if any."""
        return self._median_size

    def dtype(self) -> np.dtype:
        """Return the dtype of its values."""
        return self._dtype

    def fft_dtype(self) -> np.dtype:
        """Return the dtype of the FFTs of its convolutions."""
        return self._fft_dtype

    def spectral_smoothing(self) -> float:
        """
        Return the dispersion (km/s of the spectral axis) by which the
        instrument smooths the spectra of the model: its LSF (the
        Gaussian of its FWHM, on the axis; the narrowest of the channels
        if it varies) and its channels (a box of their width), added in
        quadrature.
        """
        grid = self._grid_lo
        channel = grid.coords.step[2]
        dispersion = 0.0
        if self._lsf is not None:
            velocities = grid.zero()[2] + channel * np.arange(grid.size[2])
            dispersion = min(
                _equivalent_dispersion(x, channel)
                for x in _distinct(self.axis_lsfs(velocities)))
        return float(np.hypot(dispersion, channel / np.sqrt(12)))

    def plan(self, driver: Driver, has_weights: bool) -> ModelCubePlan:
        """
        Plan the evaluation of the cube on a driver, with weights if
        has_weights: its high-resolution grid, which depends on the FFT
        of the driver, and its memory.
        """
        return ModelCubePlan(self, driver, has_weights)


class ModelCubePlan:
    """
    The evaluation of a ModelCube on a driver: the high-resolution cube
    the model adds to, the low-resolution cube of the data, and their
    weights, mask, primary beam and convolutions by the PSF and the LSF.
    """

    def __init__(
            self, model_cube: ModelCube, driver: Driver, has_weights: bool
    ):
        grid_lo = model_cube.grid()
        size_lo = grid_lo.size
        step_lo = grid_lo.coords.step
        rpix_lo = grid_lo.coords.rpix
        oversampling = model_cube.oversampling()
        psf = model_cube.psf()
        lsf = model_cube.lsf()
        dtype = model_cube.dtype()
        fft_dtype = model_cube.fft_dtype()
        backend_fft = driver.fft(fft_dtype)

        # The size and step of the high-resolution cube, before the
        # padding
        size_high_res = tuple(size_lo[i] * oversampling[i] for i in range(3))
        step_high_res = tuple(step_lo[i] / oversampling[i] for i in range(3))
        spat_step_high_res = step_high_res[:2]
        spec_step_high_res = step_high_res[2]

        # A PSF or an LSF that varies along the spectral axis has one
        # for each channel: then the PSF is convolved along y and x,
        # with an image for each channel, and the LSF along z
        # (see _separable_padding and _separable_kernels); so are
        # constant ones on drivers whose FFT does it faster
        # (see DriverFFT.separable)
        varies = bool(psf and psf.varies()) or model_cube.lsf_varies()
        separable = varies or (backend_fft.separable and bool(psf or lsf))
        if separable:
            size_high_res, edge_high_res, lsf_size_high_res = (
                _separable_padding(
                    model_cube, size_high_res, step_high_res, backend_fft))
        else:
            # The convolution is FFT-based, so the cube is padded for
            # the size of the PSF and the LSF (1 for the one not given)
            edge_high_res = (0, 0, 0)
            if psf or lsf:
                psf_size_high_res = (
                    psf.size(spat_step_high_res) if psf else (1, 1))
                lsf_size_high_res = (
                    model_cube.axis_lsf().size(spec_step_high_res)
                    if lsf else 1)
                size_high_res, edge_high_res = (
                    backend_fft.convolution_shape(
                        size_high_res,
                        psf_size_high_res + (lsf_size_high_res,)))

        # The high-resolution grid: oversampling pixels for each
        # low-resolution pixel, centred on it, after edge_high_res
        # pixels of padding
        rpix_high_res = tuple(
            (rpix_lo[i] + 0.5) * oversampling[i] - 0.5 + edge_high_res[i]
            for i in range(3))
        grid_high_res = Grid(
            tuple(size_high_res), grid_lo.coords._replace(
                step=step_high_res, rpix=rpix_high_res), 2)
        # The shapes of the arrays are the reversed sizes
        shape_lo = size_lo[::-1]
        shape_high_res = size_high_res[::-1]
        # The cube at high resolution grows with the oversampling
        try:
            check_array_size(shape_high_res)
        except ValueError as e:
            raise ValueError(
                f"the model cube at high resolution: {e}; lower the option "
                f"oversampling or cut the data") from None

        # If they are convolved separately: the convolution of each
        # channel by its image of the PSF (or by the only one), and the
        # LSF of each channel
        self._psf_convolution = None
        self._lsf_kernels_high_res = None
        self._lsf_size_high_res = None
        self._zscratch_high_res = None
        if separable:
            psf_images, lsf_kernels = _separable_kernels(
                model_cube, grid_high_res, lsf_size_high_res)
            if psf_images is not None:
                self._psf_convolution = backend_fft.convolution(
                    DriverFFT.shift_kernel(
                        psf_images, axes=(1, 2)).astype(fft_dtype),
                    shape_high_res, axes=(1, 2), dtype=dtype)
            if lsf_kernels is not None:
                self._lsf_kernels_high_res = driver.mem_copy_h2d(
                    lsf_kernels.astype(dtype))
                self._zscratch_high_res = driver.mem_alloc_d(
                    shape_high_res, dtype)
            self._lsf_size_high_res = lsf_size_high_res

        # Otherwise, the convolution by the PSF/LSF cube
        # (see _kernel_cube)
        self._convolution = None
        if (psf or lsf) and not separable:
            self._convolution = backend_fft.convolution(
                _kernel_cube(model_cube, grid_high_res).astype(
                    fft_dtype, copy=False),
                shape_high_res, dtype=dtype)

        # The response of the primary beam on the high-resolution grid,
        # if there is one: one image for all channels, or one for each
        # channel of a beam that varies with the frequency
        self._pbeam_high_res = None
        beam = model_cube.primary_beam()
        if beam is not None:
            velocities = (
                grid_high_res.zero()[2]
                + step_high_res[2] * np.arange(size_high_res[2]))
            beams = (
                beam.at(
                    velocities * _KMS,
                    VelocityConvention.of(grid_high_res.coords.spectral))
                if beam.varies() else [beam])
            pbeam_high_res = np.array(
                [x.response(grid_high_res, model_cube.beam_centre())
                 for x in beams])
            self._pbeam_high_res = driver.mem_copy_h2d(
                pbeam_high_res.astype(dtype))

        # The low- and high-resolution data and weight cubes; without
        # oversampling and padding they are one
        self._cube_lo = driver.mem_alloc_d(shape_lo, dtype)
        self._cube_high_res = self._cube_lo
        driver.mem_fill(self._cube_lo, 0)
        if size_lo != size_high_res:
            self._cube_high_res = driver.mem_alloc_d(shape_high_res, dtype)
            driver.mem_fill(self._cube_high_res, 0)
        self._weights_lo = None
        self._weights_high_res = None
        if has_weights:
            self._weights_lo = driver.mem_alloc_d(shape_lo, dtype)
            self._weights_high_res = self._weights_lo
            driver.mem_fill(self._weights_lo, 1)
            if size_lo != size_high_res:
                self._weights_high_res = driver.mem_alloc_d(
                    shape_high_res, dtype)
                driver.mem_fill(self._weights_high_res, 1)

        # The scratch cube of the median filter, if any (of the
        # low-resolution cube)
        self._smoothed_lo = None
        if model_cube.median_size() is not None:
            self._smoothed_lo = driver.mem_alloc_d(shape_lo, dtype)

        self._model_cube = model_cube
        self._varies = varies
        self._separable = separable
        self._grid_high_res = grid_high_res
        self._edge_high_res = edge_high_res
        self._has_weights = has_weights
        self._driver = driver
        self._backend_dmodel = driver.native_class('DModel', dtype)()

    def high_res_grid(self) -> Grid:
        """Return the high-resolution grid, with its padding."""
        return self._grid_high_res

    def high_res_edge(self) -> tuple[int, int, int]:
        """Return the padding of the high-resolution grid by axis."""
        return self._edge_high_res

    def high_res_cube(self) -> DeviceArray:
        """Return the cube of the model on the high-resolution grid."""
        return self._cube_high_res

    def footprint(self, measured: np.ndarray) -> np.ndarray:
        """
        Return the pixels of the high-resolution grid (x and y) whose
        light can reach given pixels of the low-resolution grid: those
        of them, widened by the median filter, if any (see smooth), each
        oversampled, and widened by the PSF (by the padding of its
        convolution, half its size).

        Parameters
        ----------
        measured : np.ndarray
            The pixels of the low-resolution grid, a bool array of shape
            (ny, nx).

        Returns
        -------
        np.ndarray
            The pixels, a bool array of the shape of the high-resolution
            grid (ny, nx).

        Raises
        ------
        ValueError
            If the pixels are not of the shape of the low-resolution
            grid.
        """
        size_lo = self._model_cube.grid().size
        measured = np.asarray(measured, dtype=bool)
        if measured.shape != (size_lo[1], size_lo[0]):
            raise ValueError(
                f"the measured pixels must be of the shape of the grid "
                f"{(size_lo[1], size_lo[0])}; they are of {measured.shape}")
        median = self._model_cube.median_size()
        if median is not None:
            measured = scipy.ndimage.binary_dilation(
                measured, np.ones((median, median), dtype=bool))
        oversampling = self._model_cube.oversampling()
        fine = np.repeat(
            np.repeat(measured, oversampling[1], axis=0),
            oversampling[0], axis=1)
        size = self._grid_high_res.size
        edge_x, edge_y = self._edge_high_res[:2]
        footprint = np.zeros((size[1], size[0]), dtype=bool)
        footprint[edge_y:edge_y + fine.shape[0],
                  edge_x:edge_x + fine.shape[1]] = fine
        if edge_x or edge_y:
            footprint = scipy.ndimage.binary_dilation(
                footprint, np.ones((2 * edge_y + 1, 2 * edge_x + 1), bool))
        return footprint

    def high_res_weights(self) -> DeviceArray | None:
        """Return the weights on the high-resolution grid, if any."""
        return self._weights_high_res

    def cube(self) -> DeviceArray:
        """Return the cube of the model on the grid of the data."""
        return self._cube_lo

    def weights(self) -> DeviceArray | None:
        """Return the weights on the grid of the data, if any."""
        return self._weights_lo

    def evaluate(
            self,
            out_extra: Extras | None,
            extra_lo: ExtraFunction | None,
            extra_high_res: ExtraFunction,
            flux_scale: float | None = None,
            unit: gbkfit.units.AnyUnit | None = None
    ) -> None:
        """
        Record the high-resolution cube into the low-resolution one
        (see record) and smooth it (see smooth). The extra outputs on
        the low- and high-resolution grids go to out_extra as extra_lo
        and extra_high_res make them from their data and grid
        (e.g. cube_extra or plain_extra), the cubes of the model with
        the unit of its light, if given (and they take one: data on a
        grid); with extra_lo None, those of the low-resolution cubes are
        left out, for an observation whose model data are those cubes
        (its outputs hold them). So are those of the high-resolution
        grid that would be those of the low-resolution one: of the
        cubes, without oversampling and padding, and of the PSF and the
        LSF, without oversampling.
        """
        self.record(flux_scale)
        self.smooth()
        if out_extra is not None:
            self._extras(out_extra, extra_lo, extra_high_res, unit)

    def record(self, flux_scale: float | None = None) -> None:
        """
        Scale the flux of the high-resolution cube by flux_scale (if
        given; e.g. the flux scale of an observation), attenuate it by
        the primary beam, convolve and downscale it into the
        low-resolution one: the data the instrument records.
        """
        model_cube = self._model_cube
        cube_lo = self._cube_lo
        cube_high_res = self._cube_high_res
        weights_lo = self._weights_lo
        weights_high_res = self._weights_high_res
        pbeam_high_res = self._pbeam_high_res
        has_weights = self._has_weights
        driver = self._driver
        backend_dmodel = self._backend_dmodel

        if flux_scale is not None:
            driver.math_mul(cube_high_res, flux_scale, out=cube_high_res)

        # The primary beam attenuates the light before the PSF
        if pbeam_high_res is not None:
            driver.math_mul(cube_high_res, pbeam_high_res, out=cube_high_res)

        # The convolution, of the weights too if they are smoothed (in
        # float32, the rounding of the FFT leaves noise of about 1e-7 of
        # the peak in the faint parts of the cube, which spoils their
        # moments: see dmodel_mmaps_moments; hence fft_dtype)
        cubes = [cube_high_res]
        if has_weights and model_cube.smooth_weights():
            cubes.append(weights_high_res)
        if self._separable:
            # The PSF of each channel, then the LSF of each channel, in
            # the order the light meets them
            for cube in cubes:
                if self._psf_convolution is not None:
                    self._psf_convolution(cube)
                if self._lsf_kernels_high_res is not None:
                    backend_dmodel.dcube_convolve_z(
                        self._lsf_kernels_high_res, cube,
                        self._zscratch_high_res)
        elif self._convolution is not None:
            for cube in cubes:
                self._convolution(cube)

        # The downscaling, which also removes the padding: the weights
        # always need it, smoothed or not, to reach the low-resolution
        # cube
        if cube_lo is not cube_high_res:
            backend_dmodel.dcube_downscale(
                model_cube.oversampling(), self._edge_high_res,
                cube_high_res, cube_lo)
            if has_weights:
                backend_dmodel.dcube_downscale(
                    model_cube.oversampling(), self._edge_high_res,
                    weights_high_res, weights_lo)

    def smooth(self) -> None:
        """
        Smooth the low-resolution cube by the median filter of its
        median_size, if any (see ModelCube): on the sky, channel by
        channel.
        """
        size = self._model_cube.median_size()
        if size is not None:
            self._driver.math_median(
                self._cube_lo, (1, size, size), out=self._smoothed_lo)
            self._driver.mem_copy_d2d(self._smoothed_lo, self._cube_lo)

    def _extras(
            self,
            out_extra: Extras,
            extra_lo: ExtraFunction | None,
            extra_high_res: ExtraFunction,
            unit: gbkfit.units.AnyUnit | None
    ) -> None:
        """Write the extra outputs (see evaluate and _CUBE_EXTRAS)."""
        model_cube = self._model_cube
        grid_lo = model_cube.grid()
        step_lo = grid_lo.coords.step
        rota = grid_lo.coords.rota
        step_high_res = self._grid_high_res.coords.step
        psf = model_cube.psf()
        lsf = model_cube.axis_lsf()
        cube_lo = self._cube_lo
        cube_high_res = self._cube_high_res
        weights_lo = self._weights_lo
        weights_high_res = self._weights_high_res
        pbeam_high_res = self._pbeam_high_res
        has_weights = self._has_weights
        driver = self._driver

        def lo(data: DeviceArray) -> GridData | np.ndarray:
            return extra_lo(driver.mem_copy_d2h(data), grid_lo)

        def hi(data: DeviceArray) -> GridData | np.ndarray:
            return extra_high_res(
                driver.mem_copy_d2h(data), self._grid_high_res)

        def add(name: str, value: Any) -> None:
            out_extra.add(name, value, *_CUBE_EXTRAS[name])

        def light(value: Any) -> Any:
            if unit is None or not isinstance(value, GridData):
                return value
            return value._replace(unit=unit)

        if extra_lo is not None:
            add('dcube_lo', light(lo(cube_lo)))
            if has_weights:
                add('wcube_lo', lo(weights_lo))
        # Without oversampling and padding, the cubes are one
        if cube_high_res is not cube_lo:
            add('dcube_hi', light(hi(cube_high_res)))
        if has_weights and weights_high_res is not weights_lo:
            add('wcube_hi', hi(weights_high_res))
        if self._varies:
            # The images of the PSF and the LSF of the channels, made
            # again (they are not kept on the host)
            psf_images, lsf_kernels = _separable_kernels(
                model_cube, self._grid_high_res, self._lsf_size_high_res)
            if psf_images is not None:
                add('psf_hi', psf_images)
            if lsf_kernels is not None:
                add('lsf_hi', lsf_kernels)
        else:
            # Those of the high-resolution grid are those of the data
            # without oversampling
            if psf:
                add('psf_lo', psf.asarray(step_lo[:2], rota=rota))
                if step_high_res[:2] != step_lo[:2]:
                    add('psf_hi', psf.asarray(step_high_res[:2], rota=rota))
            if lsf:
                add('lsf_lo', lsf.asarray(step_lo[2]))
                if step_high_res[2] != step_lo[2]:
                    add('lsf_hi', lsf.asarray(step_high_res[2]))
            # The cube that convolves the model, made again (it is not
            # kept); a separable convolution has none (see record)
            if (psf or lsf) and not self._separable:
                add('pcube_hi', _kernel_cube(
                    model_cube, self._grid_high_res).astype(
                        model_cube.fft_dtype(), copy=False))
        if pbeam_high_res is not None:
            pbeam = driver.mem_copy_d2h(pbeam_high_res)
            add('pbeam_hi', pbeam[0] if len(pbeam) == 1 else pbeam)


def cube_extra(data: np.ndarray, grid: Grid) -> GridData:
    """
    Return the data of an extra output on a grid of ModelCube with the
    world coordinates of the grid (see GridData).
    """
    return GridData(data, grid.coords, grid.spectral_axis)


def plain_extra(data: np.ndarray, grid: Grid) -> np.ndarray:
    """
    Return the data of an extra output on a grid of ModelCube as they
    are: a plain array.
    """
    return data


def _distinct[T](items: Sequence[T]) -> list[T]:
    """Return the distinct objects of a list (by identity), in order."""
    return list({id(item): item for item in items}.values())


def _separable_padding(
        model_cube: ModelCube,
        size_high_res: tuple[int, int, int],
        step_high_res: tuple[float, float, float],
        backend_fft: DriverFFT
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    """
    Return the size and the padding (edge) of the high-resolution cube
    of a ModelCube whose PSF and LSF are convolved separately
    (see ModelCubePlan), for the largest PSF and LSF of the channels of
    the data, and the size of the LSF arrays. Along z there is no FFT,
    so the padding is that of the LSF only. Raise ValueError if a
    channel of the data is beyond the velocities where the PSF or the
    LSF is known.
    """
    psf, lsf = model_cube.psf(), model_cube.lsf()
    grid_lo = model_cube.grid()
    convention = VelocityConvention.of(grid_lo.coords.spectral)
    step_lo = grid_lo.coords.step
    velocities_lo = (
        grid_lo.zero()[2] + step_lo[2] * np.arange(grid_lo.size[2]))
    for kernel, desc in ((psf, 'the PSF'), (lsf, 'the LSF')):
        if kernel is not None:
            kernel.check_covers(velocities_lo, convention, desc)
    # The high-resolution channels of the data (before the padding)
    first = velocities_lo[0] - step_lo[2] / 2 + step_high_res[2] / 2
    velocities = first + step_high_res[2] * np.arange(size_high_res[2])
    psf_size = (1, 1)
    if psf is not None:
        psf_size = tuple(np.max([
            p.size(step_high_res[:2])
            for p in _distinct(psf.at(velocities * _KMS, convention))],
            axis=0).tolist())
    lsf_size = 1
    if lsf is not None:
        lsf_size = max(
            x.size(step_high_res[2])
            for x in _distinct(model_cube.axis_lsfs(velocities)))
    size, edge = backend_fft.convolution_shape(
        size_high_res, psf_size + (lsf_size,))
    return ((int(size[0]), int(size[1]), size_high_res[2] + lsf_size - 1),
            (int(edge[0]), int(edge[1]), lsf_size // 2),
            lsf_size)


def _equivalent_dispersion(lsf: ChannelLSF, step: float) -> float:
    """
    Return the dispersion of the Gaussian of the FWHM of an LSF (in the
    units of step), from its kernel sampled 16 times finer than step: 0
    for a kernel narrower than that.
    """
    fine = step / 16
    kernel = lsf.asarray(fine, lsf.size(fine))
    half = kernel.max() / 2
    above = np.flatnonzero(kernel >= half)
    lo, hi = above[0], above[-1]
    if lo == hi:
        return 0.0

    def crossing(inside: int, outside: int) -> float:
        # Where the kernel crosses half its peak between two samples (at
        # the end of the kernel if it does not)
        if not 0 <= outside < len(kernel):
            return float(inside)
        k_in, k_out = kernel[inside], kernel[outside]
        return inside + (outside - inside) * (k_in - half) / (k_in - k_out)
    fwhm = (crossing(hi, hi + 1) - crossing(lo, lo - 1)) * fine
    return fwhm * gaussian_fwhm_to_sigma


def _separable_kernels(
        model_cube: ModelCube, grid_high_res: Grid, lsf_size: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Return the images of the PSF of a ModelCube on its high-resolution
    grid: one for each channel (nz, ny, nx), or one for all if the PSF
    does not vary; and its LSF of each channel (on the spectral axis:
    see ModelCube.axis_lsfs), of size lsf_size (nz, lsf_size). None for
    no PSF or no LSF. The channels of the padding take the PSF and the
    LSF of the nearest velocity where they are known, with the arrays of
    the channels of the data.
    """
    psf, lsf = model_cube.psf(), model_cube.lsf()
    convention = VelocityConvention.of(grid_high_res.coords.spectral)
    size, step = grid_high_res.size, grid_high_res.coords.step
    velocities = grid_high_res.zero()[2] + step[2] * np.arange(size[2])
    psf_images = None
    if psf is not None:
        # Like the PSF/LSF cube of ModelCubePlan: an even size puts the
        # centre one pixel before the middle
        offset = numutils.is_odd(size[:2]) - 1
        psfs = (
            psf.at(velocities * _KMS, convention) if psf.varies()
            else [psf])
        psf_images = np.stack([
            p.asarray(step[:2], size[:2], offset, grid_high_res.coords.rota)
            for p in psfs])
    lsf_kernels = None
    if lsf is not None:
        lsfs = model_cube.axis_lsfs(velocities)
        kernels = {
            id(x): x.asarray(step[2], lsf_size) for x in _distinct(lsfs)}
        lsf_kernels = np.stack([kernels[id(x)] for x in lsfs])
    return psf_images, lsf_kernels


def _kernel_cube(
        model_cube: ModelCube, grid_high_res: Grid
) -> np.ndarray:
    """
    Return the PSF/LSF cube of a ModelCube whose PSF and LSF do not
    vary, on its (padded) high-resolution grid: the product of the PSF
    and the LSF (on the spectral axis: see ModelCube.axis_lsf; a point
    for the one not given), with its centre rolled to the first pixel,
    for the FFT convolution. Kernels of an even size are offset by
    -1 pixel, since they mostly have a central peak.
    """
    psf, lsf = model_cube.psf(), model_cube.axis_lsf()
    size, step = grid_high_res.size, grid_high_res.coords.step
    offset = numutils.is_odd(size) - 1
    psf_args = (step[:2], size[:2], offset[:2], grid_high_res.coords.rota)
    lsf_args = (step[2], size[2], offset[2])
    # Rolled before their product, which is then the only cube made
    psf_image = DriverFFT.shift_kernel(
        (psf or PSFPoint()).asarray(*psf_args))
    lsf_profile = DriverFFT.shift_kernel(
        (lsf or LSFPoint().on(VelocityChannel(0.0, step[2]))).asarray(
            *lsf_args))
    return psf_image * lsf_profile[:, None, None]
