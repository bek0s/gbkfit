"""
The base of the observations on the sky (see ObservationSky): galaxies
seen through an instrument as one kind of data (images, moment maps,
spectral cubes and others), along a line of sight, through the lenses in
front of them.
"""

import abc
import typing
from collections.abc import Mapping, Sequence
from typing import (
    TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple, TypeAlias)

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.config import (
    Choices, config_path, describe_typed_class, option_types)
from gbkfit.dataset import Dataset, DatasetGrid, Deferred
from gbkfit.driver import Driver
from gbkfit.grid import (
    GRID_TITLES, Grid, GridData, SpectraData, SpectralAxis, make_cube_grid,
    make_grid, per_axis)
from gbkfit.instrument import Instrument, instrument_parser
from gbkfit.io import Beam
from gbkfit.lensing import SourceGrid
from gbkfit.model import (
    Additive, DataUnit, ExtentCut, Orbits, Reference, Tracer, View,
    tracer_parser)
from gbkfit.params import (
    ParamDesc, ParamScalarDesc, ParamValues, ParamVectorDesc)
from ..noise import Noise, noise_parser
from ..observation import (
    DataProperties, Observation, SeenGalaxies, SkyFrame, needed_without_data,
    observation_parser)
from ..plan import FluxScale, Linearity, ObservationPlan
from ._checks import (
    check_beams, check_convention, check_flux_scale, check_offsets,
    check_psf_sampling, has_correlated_noise, light_unit, warn_other_field,
    warn_other_line)
from ._cube_plan import SkyDrawing
from ._data_units import ItemUnits, LightUnit
from ._flux_scale import FluxScaledPlan
from ._options import (
    GRID_OPTIONS, config_value, dump_grid, in_files,
    without_options_from_data)
from ._resolution import grid_resolution
from ._scene import SeenScenes, check_scene, emitters_seen, make_scenes
from .depth import Depth
from .weights import Weights, weights_geometry


if TYPE_CHECKING:
    from gbkfit.dataset import Data


__all__ = [
    'ObservationSky'
]


# The floating types of models: those the native modules have kernels
# for
DType: TypeAlias = Annotated[
    Literal[tuple(dt.name for dt in Driver.dtypes())], Choices(
        float32='Single precision (float32)',
        float64='Double precision (float64)')]


class SkyOptions(NamedTuple):
    """
    The options of an observation on the sky (see ObservationSky) that
    its checks and plans take, made once by it.

    Attributes
    ----------
    depth : Depth
        The depth axis along the line of sight, for the scenes that need
        one, on which its plan plans its scene (see plan_scene).
    source_grid : SourceGrid
        How the grids of the planes behind lenses are laid out, which
        its plan draws them on (see plan_scenes).
    instrument : Instrument
        The telescope and the instrument.
    oversampling : tuple of int
        How many times the model is oversampled along each axis of the
        data.
    subpixels : int
        How finely each pixel of the model is sampled on the sky.
    dtype : np.dtype
        The floating type of the model.
    fft_dtype : np.dtype
        The floating type of the FFT convolutions of the model (at least
        as precise as dtype).
    pixel_weights : Weights or None
        The pixel weights of the data, if any.
    flux_scale_param : str or None
        The name of the parameter of the flux scale of the observation,
        if it is one value (the flux scale 'one'), which scales the flux
        of the model where the observation records it. A flux scale of
        several values multiplies the items of light of the model
        instead (see ObservationSky), and is not here.
    """
    depth: Depth
    source_grid: SourceGrid
    instrument: Instrument
    oversampling: tuple[int, ...]
    subpixels: int
    dtype: np.dtype
    fft_dtype: np.dtype
    pixel_weights: Weights | None
    flux_scale_param: str | None


class ObservationSky(Observation, abc.ABC):
    """
    An observation on the sky: galaxies seen through an instrument as
    one kind of data (its type: e.g. an image, moment maps or a spectral
    cube). They are seen along a line of sight, through the lenses in
    front of them (see ObservationGroup) and the instrument; made for
    data, an objective compares the model of the galaxies with them
    under the likelihood of its setup (see Observation).

    Each kind of data is a subclass, which gives the form of the data
    (their items, see keys) and where they are measured (e.g. their
    grid), declares the index of the spectral axis of its data
    (spectral_axis, None if none) and the class of its datasets
    (dataset_class). Its options are those of its kind, then those of
    every observation on the sky (below).

    Made for data (see Observation.from_data), of the dataset class of
    its kind, the data give the options of its kind of
    sampling_from_data (its sampling: e.g. its grid;
    see _options_from_data), and the unit of its light (see unit): the
    data win, and those given, for the observation without data
    (e.g. one that renders galaxies on its own grid, and is fitted to
    data of any grid), are left out, with a line in the log. It keeps
    the pixels where the data have values that count, which its model
    draws (see _measured_pixels), and where the instrument looked
    (see footprint). Without data, those of required_without_data are
    required, and the others take their values of defaults_without_data.
    The files of its options (e.g. regions without data) are named with
    the prefix of the dump, as those of the datasets.

    Its model is in the unit of its data, if it is made for data
    (see data_unit): the light of the components whose light has a unit
    is turned into it (see Component.plan), and that of the others is in
    it. Without data, the model is in its unit, if given, or else in the
    unit of the components it sees, which must then have one (or none).

    Its model can have a flux scale: its items of light
    (see light_items) are times the values of the parameter
    '{name}_flux_scale', one value ('one'; e.g. the calibration between
    the instruments of a joint fit), one for each spectrum of its data
    ('per_spectrum'), or one for each line of the image of slitless
    spectra along the dispersion ('per_row', the row amplitudes of
    geko). Its values can be fixed, tied, free or solved
    (see ParamSpace): e.g. {solve: {type: gauss, mean: 1, sigma: 0.5,
    min: 0}} (see SolveGauss). Scales per spectrum make a fit take the
    shape of each spectrum from the model (where its lines are, how
    wide; with beam smearing, also how the light of the model weighs its
    velocities), and its brightness mostly from the data, which suits a
    model whose light misses structure of the data (e.g. the clumps of a
    clumpy disk); solved, each is worked out at each evaluation with
    exact formulas, never putting the flux of the data into the model.

    Why that prior for scales per spectrum: the log-likelihood of
    samplers needs one (they integrate the solved values out). A flat
    prior on a scale makes the integral grow as the model gets fainter
    (half the light, twice the scales, twice the integral): samplers
    would prefer galaxies of no light. A flat prior on the flux of each
    spectrum (the scale times the sum of the model there) removes that,
    but favours model lines whose flux the data pin down loosely (broad
    lines) where the spectra are faint: in 4000 random spectra of 61
    channels of 10 km/s (noise 1), the log-evidence of a 60 km/s model
    line over a 30 km/s one was +0.35 on noise alone and +0.22 on a
    faint line truly 30 km/s wide (flux 3); with this prior (sigma 0.5),
    +0.03 and -0.09. Over thousands of faint spectra (e.g. of clumpy
    disks at z ~ 1.5) the flat prior would pull the dispersion up. This
    prior is proper (the evidence is a normal one), and keeps the
    brightness of the model meaningful: it is the mean brightness, about
    which the spectra scatter. Its cost is sigma, a statement of how
    much the spectra may differ from the model: a very large sigma is a
    flat prior on the scales again, with its bias.

    Parameters
    ----------
    source_grid : SourceGrid, optional
        How the grids of the planes of galaxies behind lenses that it
        sees are laid out (see SourceGrid); SourceGrid() by default
        (automatic).
    instrument : Instrument, optional
        The telescope and the instrument, of the parts its kind takes
        (see instrument_type); a perfect one by default.
    tracer : Tracer, optional
        What its data trace of the light of the components (see Tracer):
        emission lines (e.g. the line of the data), a continuum in a
        band, or the velocities of the stars weighted by their light in
        a band; each kind takes some, those of the annotation of its
        option (see tracer_types), the first by default (of all the
        lines, or of the continuum without a band).
    pixel_weights : Weights, optional
        The weights of the pixels of its data (e.g. less weight near the
        minor axis of a disk); none by default.
    flux_scale : str, optional
        The flux scale of its model (see above): 'one', or of a kind
        that has them (see flux_scale_kinds), 'per_spectrum' or
        'per_row'; its name is then required. None by default. Mock data
        take scales per spectrum or per row of 1 only.
    offsets : Mapping, optional
        The offsets of its frame that are fitted, for data whose
        positions or velocities are off from those of the other
        observations (e.g. by the error of their astrometry, or of the
        zero point of their velocities): 'position' (true or false) adds
        the parameters '{name}_dx' and '{name}_dy' (arcsec, +x to the
        west, +y to the north), and 'velocity' adds '{name}_dv' (km/s);
        its name is then required. They move what it sees: the centres
        (xpos, ypos) and systemic velocities (vsys) of all the
        components of the galaxies it sees, and the lenses in front of
        them (see TracePlan). None by default; a galaxy needs an
        observation without them (see ObservationGroup).
    noise : Noise, optional
        The noise of its mock data (see Observation).
    oversampling : Sequence of int, optional
        How many times finer than the data the grid of the model is
        along each axis (an accuracy setting); 1 along each by default.
        The instrument is applied on that grid, so it also resolves a
        PSF or an LSF narrower than the pixels or the channels, and
        takes memory accordingly. To only take the mean of the light in
        each pixel, see subpixels.
    subpixels : int, optional
        How finely each pixel of the model is sampled on the sky (an
        accuracy setting): its light is the mean of n x n points in it,
        placed so that no two share a row or a column (see
        pixel_points); 1, its centre, by default. The grid of the model
        stays the same, and so does its memory; its light takes n^2
        times the time. The centre of a pixel differs from its mean
        where the light or the velocity changes within it: at edges
        inside the data, where the rings of a warp crowd, and in cubes,
        whose lines then miss the broadening by the velocity gradient
        within the pixel. (The pixels around a peak that is narrower
        than a pixel, e.g. the centre of a bulge or of a disk a few
        pixels across, have their mean whatever the subpixels.) Such
        errors jump as the parameters move the light across the centres,
        which can also stop a fit early. On a mock disk of scale length
        2.5 pixels at peak S/N 20, the centre biased the dispersion by
        +2 error bars and an oversampling of 2 by +0.5; on data of many
        pixels per beam (e.g. the cubes of LVHIS), it changed nothing.
        Clouds, particles and points need none: all their light is in
        the pixels that hold it. The extra outputs of the components are
        those at the centres.
    depth : Depth, optional
        The depth axis along the line of sight, if what it sees needs
        one (thick components, or opacity; see Scene.evaluation), and
        the options of radiative transfer along it; Depth() by default.
        What it sees decides how it is evaluated along the line of
        sight: on the plane of the sky, on the depth axis, or by
        radiative transfer (line opacity, or several galaxies that dim
        one another).
    dtype : str, optional
        The floating type of the model: 'float32' or 'float64'. By
        default float64 if the noise of an item of its data is
        correlated (see Data): the whitening of its residuals
        (see LikelihoodGauss) magnifies the rounding of a float32 model
        enough to stop least squares up to about 1 sigma short of the
        best fit; float32 otherwise (and without data). Made for other
        data (see for_data, e.g. mock data), it chooses again, by them.
    fft_dtype : str, optional
        The floating type of the FFT convolutions of the model by the
        PSF and the LSF: 'float64' (by default) or 'float32' (faster,
        for a float32 model only). The rounding of an FFT in float32
        adds about 1e-7 to 1e-6 of the brightest values of the cube to
        every value, which spoils the faint ones (e.g. their moments,
        and the finite-difference derivatives of fits).
    name : str, optional
        Its name, which is the id of its extra outputs instead of its
        position (see ObservationGroup.observation_label).
    unit : str, optional
        The unit of the light of its model without data (e.g. 'Jy/beam',
        see gbkfit.units.parse_unit): data give theirs. A unit per beam
        takes the beam of the PSF of the instrument (see PSF.beam_area),
        of each point of the spectral axis for a PSF that varies. Mock
        data of the model have the unit, and that beam: of a PSF that is
        not a Gaussian, the round Gaussian of its solid angle
        (see draw_mocks).

    Raises
    ------
    ValueError
        If a name is invalid, its tracer is not one of its kind, it has
        a flux scale or offsets but no name, its flux scale is not one
        of its kind, the offsets are not position and velocity, true or
        false, the oversampling is not one integer of at least 1 for
        each axis, an option of its kind needed without data is missing,
        its kind cannot be seen through the instrument
        (see _check_options), the dtype or the fft_dtype is not one of
        the native modules (see Driver.dtypes), or the fft_dtype is less
        precise than the dtype, or the unit is not a unit, is per beam
        without a beam (see light_unit) or is not one of the light of
        its data (e.g. per beam of data of fluxes).

    References
    ----------
    Danhaive, A. L., & Tacchella, S. 2026, MNRAS, 553, stag1965 (geko)
    Koribalski, B. S., et al. 2018, MNRAS, 478, 1611 (LVHIS)
    """

    spectral_axis: ClassVar[int | None]

    # Whether it sees a spectral axis (a spectral cube and what is made
    # of one), or an image; see view
    spectral_view: ClassVar[bool]

    # What it sees of the stars on orbits whose weights are solved
    # (see gbkfit.model.orbit_weights and _check_scenes): their light
    # ('light', of an image), their moments ('moments',
    # see ObservationRegionMoments), or nothing
    orbit_stars: ClassVar[Literal['light', 'moments'] | None]

    # The titles of its options, and of those of several kinds: of their
    # grids (the spatial axes, and the spectral axis of a kind with one)
    # and their smoothing
    config_titles = dict(size='Pixels') | GRID_TITLES | dict(
        spectral='Spectral axis',
        smooth_weights='Smooth the model weights',
        median_size='Median filter',
        background='Sky background',
        source_grid='Source-plane grid',
        instrument='Instrument',
        tracer='Tracer',
        pixel_weights='Pixel weights',
        flux_scale='Flux scale',
        offsets='Offsets',
        oversampling='Oversampling',
        subpixels='Subpixels',
        depth='Depth',
        dtype='Precision',
        fft_dtype='FFT precision',
        unit='Unit')

    # The options of its kind that data give (see sampling_from_data):
    # those required without data, and the values of the others without
    # data, when not given
    required_without_data: ClassVar[tuple[str, ...]] = ('size',)

    # What a new observation of a kind starts with (see start_config):
    # 48 pixels of an arcsec on each axis and 40 channels of 10 km/s;
    # each kind takes those of its options, and changes some. No PSF and
    # no LSF: one made up would stay, unseen, in the fit of real data
    # and give a wrong dispersion
    config_start: ClassVar[dict[str, Any]] = dict(
        size=[48, 48],
        step=[1, 1],
        spectral=dict(size=40, step=10, convention='radio'))
    defaults_without_data: ClassVar[Mapping[str, Any]] = dict(
        step=(1, 1),
        rval=(0, 0),
        rota=0)

    # The entries of the option oversampling that oversample the sky
    # (those of x and y; see model_sky_sampling)
    sky_oversampling: ClassVar[tuple[int, ...]] = (0, 1)

    @classmethod
    def tracer_types(cls) -> tuple[type[Tracer], ...]:
        """
        Return the classes of the tracers it takes, the first by
        default: those of the annotation of its option tracer.
        """
        return _option_classes(cls, 'tracer')

    @classmethod
    def instrument_type(cls) -> type[Instrument]:
        """
        Return the class of its instrument, of the parts it takes
        (see Instrument): that of the annotation of its option
        instrument.
        """
        return _option_classes(cls, 'instrument')[0]

    def blurring_parts(self) -> tuple[str, ...]:
        """
        Return the names of the parts of its instrument that blur its
        model (see Observation.blurring_parts): its PSF and its LSF, of
        those its kind takes; kinds whose model one does not change
        leave it out.
        """
        taken = self.instrument_type().parts()
        return tuple(part for part in ('psf', 'lsf') if part in taken)

    @classmethod
    def options_from_data(cls, dataset: Dataset) -> tuple[str, ...]:
        """
        Return the options of an observation of its kind that a dataset
        gives (see Observation.options_from_data): those of its kind
        (its sampling, see sampling_from_data), and the unit of its
        light.
        """
        return (*cls.sampling_from_data(dataset), 'unit')

    @classmethod
    def sampling_from_data(cls, dataset: Dataset) -> tuple[str, ...]:
        """
        Return the options of its kind that a dataset gives: where and
        what the data were measured (e.g. the grid, the regions, the
        orders of moments).

        Here, the grid (and its spectral axis, if any); kinds of other
        data override this.

        Parameters
        ----------
        dataset : Dataset
            The data.

        Returns
        -------
        tuple of str
            The names of the options.
        """
        return GRID_OPTIONS + (
            ('spectral',) if cls.spectral_axis is not None else ())

    @classmethod
    def data_options(
            cls,
            dataset: Dataset,
            prefix: str | None = None,
            dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        """
        Return the options of its kind that a dataset gives
        (see sampling_from_data) as a configuration, as far as the data
        alone give them (see Observation.data_options).
        """
        cls.check_dataset_class(dataset)
        values = cls._options_from_data(dataset, {})
        return {
            key: config_value(values[key], prefix, dump_path, overwrite)
            for key in cls.sampling_from_data(dataset)
            if key in values and (prefix is not None or not in_files(
                values[key]))}

    def _options(self, options: dict[str, Any]) -> dict[str, Any]:
        """
        Return the options of its kind (see the class), as given (None
        where not given), completed, before it is made: those of
        required_without_data are required (made for data, the data give
        them; see Observation.from_data), and those not given take their
        values of defaults_without_data.

        Parameters
        ----------
        options : dict
            The options of its kind, as given.

        Returns
        -------
        dict
            The options of its kind.

        Raises
        ------
        InputError
            If those required without data are not given: each at its
            option.
        """
        needed_without_data([
            key for key in self.required_without_data
            if options.get(key) is None])
        return options | {
            key: value for key, value in self.defaults_without_data.items()
            if options.get(key) is None}

    @classmethod
    def _make_grid(
            cls,
            size: int | Sequence[int],
            step: float | Sequence[float],
            rpix: float | Sequence[float] | None,
            rval: float | Sequence[float],
            rota: float,
            spectral: SpectralAxis | None = None
    ) -> Grid:
        """
        Make the grid of its data: its axes on the sky (size, step,
        rpix, rval, rota; rpix is the centre if None), and of a kind
        with a spectral axis (see spectral_axis), the spectral axis
        after them (see make_cube_grid), whose velocities need their
        convention (see check_convention); without data, the spectral
        axis and its size are needed (data give them).
        """
        # The axes on the sky are those before the spectral axis, or
        # without one, those of an image
        naxes = 2 if cls.spectral_axis is None else cls.spectral_axis
        size = per_axis('size', size, naxes)
        if cls.spectral_axis is None:
            return make_grid(size, step, rpix, rval, rota)
        if spectral is None or spectral.size() is None:
            needed_without_data([
                'spectral' if spectral is None else ('spectral', 'size')])
        check_convention(spectral)
        return make_cube_grid(size, step, rpix, rval, rota, spectral)

    def __init__(
            self,
            grid: Grid,
            source_grid: SourceGrid | None,
            instrument: Instrument | None,
            tracer: Tracer | None,
            pixel_weights: Weights | None,
            flux_scale: str | None,
            offsets: Mapping[str, bool] | None,
            noise: Noise | None,
            oversampling: Sequence[int],
            subpixels: int,
            depth: Depth | None,
            dtype: DType | None,
            fft_dtype: DType,
            name: str | None,
            unit: str | None
    ):
        """
        Make the observation of a kind, on the grid of its data: a kind
        checks its options first (see check_options of gbkfit.config),
        completes those of its kind (see _options), and sets what it
        needs to give its data items (see keys) and its flux scales
        (see flux_scale_kinds).
        """
        self._grid = grid
        if tracer is None:
            tracer = self.tracer_types()[0]()
        check_flux_scale(flux_scale, self, name)
        offsets = check_offsets(offsets, name)
        if instrument is None:
            instrument = self.instrument_type()()
        # One value per axis, of at least 1, as its kind's annotation
        # gives it
        oversampling = tuple(oversampling)
        self._tracer = tracer
        self._flux_scale = flux_scale
        self._offsets = offsets
        super().__init__(
            self.keys(), noise, name,
            self.model_can_have_missing_values())
        # As given, for copies made for other data and dumps: by
        # default, the data choose it, see _take_data_properties
        self._given_dtype = dtype
        dtype = np.dtype('float32' if dtype is None else dtype)
        fft_dtype = np.dtype(fft_dtype)
        _check_fft_dtype(dtype, fft_dtype)
        # A flux scale of one value scales the flux of the model where
        # it records it; one of several values, its items of light,
        # see plan
        scale = self.flux_scale()
        one = scale is not None and scale[1].axis is None
        self._sky_options = SkyOptions(
            depth=depth if depth is not None else Depth(),
            source_grid=source_grid if source_grid is not None
            else SourceGrid(),
            instrument=instrument, oversampling=oversampling,
            subpixels=subpixels, dtype=dtype, fft_dtype=fft_dtype,
            pixel_weights=pixel_weights,
            flux_scale_param=scale[0] if one else None)
        self._check_options(self._sky_options)
        check_psf_sampling(self, instrument.psf())
        # The unit of the model without data, and its beam, of a unit
        # per beam: those of data of the model, e.g. mock data, which
        # its kind takes (see _data_unit)
        self._light, self._light_beam = None, None
        if unit is not None:
            with config_path('unit'):
                self._light, self._light_beam = light_unit(
                    unit, self, instrument)
                self._data_unit(None, self._light)

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        """
        Dump the observation to its configuration: its type, the options
        of its kind but those its data give, if it is made for data
        (see options_from_data), and those of every observation on the
        sky. It has no data (a setup makes it for its dataset).

        Parameters
        ----------
        prefix : str, optional
            The start of the names of the files of its parts
            (e.g. images; see Dataset.dump), and of its options
            (e.g. the table of a trace).
        dump_path : bool, optional
            Whether the configuration has the paths of the files, or
            only their names.
        overwrite : bool, optional
            Whether to overwrite existing files.

        Returns
        -------
        dict
            The options.
        """
        kwargs = dict(prefix=prefix, dump_path=dump_path, overwrite=overwrite)
        options = self._sky_options
        name = dict(name=self._name) if self._name is not None else {}
        # Only a tracer other than that of the kind by default
        tracer = tracer_parser.dump(self._tracer)
        tracer = (
            {} if tracer == self.tracer_types()[0]().dump()
            else dict(tracer=tracer))
        pixel_weights = {} if options.pixel_weights is None else dict(
            pixel_weights=options.pixel_weights.dump())
        flux_scale = {} if self._flux_scale is None else dict(
            flux_scale=self._flux_scale)
        offsets = {} if not self._offsets else dict(offsets=dict(
            self._offsets))
        unit = {} if self._light is None else dict(
            unit=gbkfit.units.format_unit(self._light.unit))
        noise = {} if self._noise is None else dict(
            noise=noise_parser.dump(self._noise, **kwargs))
        # Only a given dtype: one the data chose is chosen again by the
        # data it is loaded with, e.g. mock data of correlated noise
        dtype = {} if self._given_dtype is None else dict(
            dtype=self._given_dtype)
        return (
            dict(type=self.type()) | name
            | self._dump_kind(prefix, dump_path, overwrite) | tracer
            | pixel_weights | flux_scale | offsets | unit | noise | dtype
            | dict(
                depth=options.depth.dump(),
                source_grid=options.source_grid.dump(),
                instrument=instrument_parser.dump(
                    options.instrument, **kwargs),
                oversampling=options.oversampling,
                subpixels=options.subpixels,
                fft_dtype=options.fft_dtype.name))

    def _dump_kind(
            self, prefix: str, dump_path: bool, overwrite: bool
    ) -> dict[str, Any]:
        """
        Return the configuration of the options of its kind (see dump):
        its grid (see _dump_grid) and its other options
        (see _dump_options), without those that its data give, if any
        (see options_from_data). Kinds with options in files that their
        data give (e.g. regions) override this: such a file is written
        only without data. prefix, dump_path and overwrite are those of
        dump.
        """
        return without_options_from_data(
            self._dump_grid()
            | self._dump_options(prefix, dump_path, overwrite),
            self._data_properties)

    def _dump_grid(self) -> dict[str, Any]:
        """
        Return the configuration of its grid (see dump_grid); kinds
        whose options give their grid otherwise (e.g. a slit by its
        position angle) override this.
        """
        return dump_grid(self._grid)

    @abc.abstractmethod
    def _dump_options(
            self, prefix: str, dump_path: bool, overwrite: bool
    ) -> dict[str, Any]:
        """
        Return the configuration of the options of its kind but its grid
        (see _dump_kind), in their order in the configuration; prefix,
        dump_path and overwrite are those of dump.
        """

    def model_sky_sampling(
            self
    ) -> tuple[tuple[float, float], tuple[int, int]]:
        """
        Return how its model samples the sky: the step of its pixels on
        the sky (x, y; arcsec) and their oversampling (x, y), which
        those of the option oversampling raise (see sky_oversampling).
        Here, those of its grid; kinds whose model is on pixels of their
        own override this (e.g. a slit, one pixel across).
        """
        oversampling = self._sky_options.oversampling
        step = self._grid.coords.step
        return (step[0], step[1]), (oversampling[0], oversampling[1])

    def _data_properties_of(self, dataset: Dataset) -> DataProperties:
        """
        Return what a dataset of it says of how it was measured (see
        Observation._data_properties_of): also whether the noise of an
        item is correlated, and of data on a grid, how the sky is
        projected on it, where the instrument looked and, of kinds whose
        data are on pixels (see _data_pixels_shape), the pixels where
        they have values that count: both read when first used, as the
        plan takes them (making it for data reads their headers alone).
        """
        grid = dataset if isinstance(dataset, DatasetGrid) else None
        return super()._data_properties_of(dataset)._replace(
            correlated_noise=has_correlated_noise(dataset),
            measured=None if grid is None or self._data_pixels_shape() is None
            else grid.counted_pixels(),
            footprint=None if grid is None else grid.deferred_footprint(),
            projection=None if grid is None
            else grid.grid().coords.projection)

    def _take_data_properties(self, properties: DataProperties) -> None:
        """
        Keep what the data it is made for say of how they were measured
        (see Observation._take_data_properties): data of correlated
        noise choose the floating type of its model, if not given
        (see the class); the sky is projected on its grid as on theirs;
        and their beams are checked against its PSF (see check_beams).

        Raises
        ------
        ValueError
            If the fft_dtype is less precise than the floating type the
            data choose.
        """
        super()._take_data_properties(properties)
        if self._given_dtype is None and properties.correlated_noise:
            options = self._sky_options._replace(dtype=np.dtype(np.float64))
            _check_fft_dtype(options.dtype, options.fft_dtype)
            self._sky_options = options
        self._grid = self._grid.projected(properties.projection)
        check_beams(
            {key: beam for key, (_, beam) in properties.units.items()},
            self._sky_options.instrument, self)

    def _constructor_options(self) -> dict[str, Any]:
        options = self._sky_options
        unit = (
            None if self._light is None
            else gbkfit.units.format_unit(self._light.unit))
        return self._kind_options() | dict(
            source_grid=options.source_grid, instrument=options.instrument,
            tracer=self._tracer,
            pixel_weights=options.pixel_weights,
            flux_scale=self._flux_scale, offsets=self._offsets,
            noise=self._noise, oversampling=options.oversampling,
            subpixels=options.subpixels, depth=options.depth,
            dtype=self._given_dtype, fft_dtype=options.fft_dtype.name,
            name=self._name, unit=unit)

    @abc.abstractmethod
    def _kind_options(self) -> dict[str, Any]:
        """
        Return the options of its kind (those of its __init__ but those
        of every observation on the sky), all of them, as it has them
        (with those its data gave, if any): they make it again
        (see Observation.for_data), and its plan takes them
        (see same_plan).
        """

    def grid(self) -> Grid:
        """Return the grid of the data."""
        return self._grid

    def size(self) -> tuple[int, ...]:
        """Return the number of pixels of each axis of the grid."""
        return self._grid.size

    def step(self) -> tuple[float, ...]:
        """Return the step of each axis of the grid."""
        return self._grid.coords.step

    def rpix(self) -> tuple[float, ...]:
        """Return the reference pixel of each axis of the grid."""
        return self._grid.coords.rpix

    def rval(self) -> tuple[float, ...]:
        """Return the reference value of each axis of the grid."""
        return self._grid.coords.rval

    def rota(self) -> float:
        """Return the rotation of the grid on the sky."""
        return self._grid.coords.rota

    def sky_rval(self) -> tuple[float, float]:
        """
        Return the RA and Dec (degrees) of the origin of the frame of
        its model, from which the centres of what it sees are measured
        (see ObservationGroup): those of the reference pixel of its
        grid.
        """
        rval = self.rval()
        return float(rval[0]), float(rval[1])

    def spectral(self) -> SpectralAxis | None:
        """Return the spectral axis, if any."""
        if self.spectral_axis is None:
            return None
        return SpectralAxis.of(self._grid)

    @abc.abstractmethod
    def keys(self) -> tuple[str, ...]:
        """Return the names of the data items (e.g. 'spectra')."""

    @abc.abstractmethod
    def model_can_have_missing_values(self) -> bool:
        """
        Check whether its model can have missing values (NaN) where the
        data have some (e.g. the velocity of a spectrum below its
        flux_floor): the likelihood then needs a residual for them
        (see LikelihoodGauss).
        """

    def linear_in_light(self) -> bool:
        """
        Check whether its model is linear in the light of what it sees:
        the sum of the models of parts of the light, each times its
        amplitude (e.g. images and spectra, but not moments, which are
        ratios of sums of the light, nor a model that can have missing
        values, see model_can_have_missing_values), so that amplitudes
        of the light can be solved (see params.Solve); False here.
        """
        return False

    @abc.abstractmethod
    def make_dataset(self, items: Mapping[str, Data]) -> Dataset:
        """
        Make the dataset of data items measured as this observation
        (e.g. mock data), where its model is: the inverse of its options
        from data (see _options_from_data), where its data say the
        instrument looked (see footprint).

        Parameters
        ----------
        items : Mapping
            The data items, by name (see keys).

        Returns
        -------
        Dataset
            The dataset, of the dataset class of its kind.
        """

    def footprint(self) -> Deferred | None:
        """
        Return where the instrument looked, as the data it is made for
        say (see DataProperties), read when first used; None without
        data on a grid, or without a footprint.
        """
        properties = self._data_properties
        return None if properties is None else properties.footprint

    def data_unit(self) -> DataUnit | None:
        """
        Return the unit of the light of its data, which its model takes
        (see _data_unit); None without data (its model is then in the
        unit of the components it sees), or without data of light.
        """
        properties = self._data_properties
        return self._data_unit(
            None if properties is None else properties.units, self._light)

    @abc.abstractmethod
    def _data_unit(
            self,
            units: ItemUnits | None,
            light: LightUnit | None
    ) -> DataUnit | None:
        """
        Return the unit of the light of data of it, which its model
        takes.

        Parameters
        ----------
        units : Mapping, optional
            The unit and the beam of each item of the data it is made
            for (see DataProperties); None without data.
        light : LightUnit, optional
            The unit of the light of its model without data, if given.

        Returns
        -------
        DataUnit or None
            The unit of the data item of light (e.g. 'spectra' or
            'moment0'; see DataUnit), with its beam and the area of its
            pixels; without data, that of the given light; None without
            either, or without an item of light (e.g. moments of order 1
            and above only: velocities).
        """

    @abc.abstractmethod
    def light_items(self) -> tuple[str, ...]:
        """
        Return the names of its data items of light (e.g. 'spectra' or
        'moment0'): those that are times the flux of the model, which a
        flux scale multiplies (see flux_scale_kinds); none for data of
        velocities only.
        """

    def flux_scale_kinds(self) -> dict[str, FluxScale]:
        """
        Return the flux scales that its model can have (see the class),
        by kind: 'one', of its items of light, if any. Kinds of spectra
        add 'per_spectrum' (or, of the lines of an image along an axis,
        'per_row').
        """
        items = self.light_items()
        return {} if not items else dict(one=FluxScale(items, None, 1))

    def _check_options(self, options: SkyOptions) -> None:
        """
        Check its options of every observation on the sky for its kind
        (e.g. the instrument it is seen through, the oversampling of its
        model and its pixel weights, if any), before any plan.

        It warns about the options of its kind that the instrument makes
        useless (see warn). Here, every option suits; kinds override
        this.

        Parameters
        ----------
        options : SkyOptions
            Its options.

        Raises
        ------
        ValueError
            If its kind cannot be seen so.
        """

    def check_dataset(self, dataset: Dataset) -> None:
        """
        Check that a dataset holds the data of this observation
        (see Observation.check_dataset): also that it has its data
        items, and was measured where it is modelled.

        Parameters
        ----------
        dataset : Dataset
            The data.

        Raises
        ------
        InputError
            If it is not of the dataset class of its kind.
        ValueError
            If the dataset does not hold the data of this observation.
        """
        self.check_dataset_class(dataset)
        if set(dataset.keys()) != set(self.keys()):
            desc = describe_typed_class(self.__class__, 'observation')
            raise ValueError(
                f"{desc} has the data items {sorted(self.keys())}, but the "
                f"data have {sorted(dataset.keys())}")
        self._check_dataset_coordinates(dataset)
        # The correlation of the noise of each item, once it has them
        super().check_dataset(dataset)

    def _check_dataset_coordinates(self, dataset: Dataset) -> None:
        """
        Raise ValueError unless the data were measured on the grid of
        this observation. Kinds of other data override this.
        """
        if dataset.grid().projected(None) != self._grid.projected(None):
            desc = describe_typed_class(self.__class__, 'observation')
            raise ValueError(
                f"the data are on the grid {dataset.grid()}, but {desc} "
                f"is on the grid {self._grid}")

    def same_plan(self, other: Observation, seen: SeenGalaxies) -> bool:
        """
        Check whether its plan is also that of another observation
        (see Observation.same_plan): its plan takes the options of its
        kind, which data give (e.g. its grid; see _kind_options); with
        planes behind lenses, the pixels its data measure too, whose
        rays it traces (see _measured_pixels).
        """
        if not super().same_plan(other, seen) or type(other) is not type(
                self) or other._kind_options() != self._kind_options():
            return False
        return not seen.lensed() or np.array_equal(
            self._measured_pixels(), other._measured_pixels())

    def depth(self) -> Depth:
        """Return its depth axis, for what it sees that needs one."""
        return self._sky_options.depth

    def tracer(self) -> Tracer:
        """Return what its data trace of the light (see Tracer)."""
        return self._tracer

    def view(self) -> View:
        """
        Return what it sees of the light of the components (see View):
        its tracer, on its spectral axis or in its image.
        """
        return View(self.spectral_view, self._tracer)

    def _warn_other_data(self, given: Mapping[str, Any]) -> None:
        # Those of another field, or of another line
        warn_other_field(given, self._constructor_options())
        warn_other_line(given.get('spectral'), self.spectral())

    def light_seen(
            self, seen: SeenGalaxies
    ) -> dict[tuple[int, int], tuple[str | None, ...]]:
        view = self.view()
        return {
            (g, c): view.names(galaxy.components()[c].light())
            for g, (galaxy, indices) in enumerate(
                zip(seen.galaxies, emitters_seen(seen, view)))
            for c in indices}

    def extent_cuts(
            self, seen: SeenGalaxies, params: ParamValues
    ) -> dict[tuple[int, int], ExtentCut]:
        scenes = self._scenes(seen)
        return {
            (plane.galaxies[g], c): cut
            for plane, scene in zip(scenes.planes, scenes.scenes)
            for (g, c), cut in scene.extent_cuts(params).items()}

    def pixel_weights(self) -> Weights | None:
        """Return the weights of the pixels of its data, if any."""
        return self._sky_options.pixel_weights

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return its parameters: that of its flux scale and those of the
        offsets of its frame, if any (see the class).
        """
        flux_scale = {}
        if (scale := self.flux_scale()) is not None:
            name, kind = scale
            desc = f"the flux scale of observation {self._name}"
            flux_scale[name] = (
                ParamScalarDesc(
                    title='Flux scale', desc=desc, min=0, unit='', default=1)
                if kind.axis is None else ParamVectorDesc(
                    kind.size, title='Flux scale', desc=desc, min=0,
                    unit='', default=1))
        descs = (
            ('Offset to the west', "the offset of its frame to the west",
             'arcsec'),
            ('Offset to the north', "the offset of its frame to the north",
             'arcsec'),
            ('Velocity offset', "the offset of its velocities", 'km/s'))
        offsets = {
            param: ParamScalarDesc(
                title=title, desc=f"{desc}, of observation {self._name}",
                unit=unit, default=0)
            for param, (title, desc, unit) in zip(
                self._offset_params(), descs)
            if param is not None}
        return flux_scale | offsets

    def _offset_params(self) -> tuple[str | None, str | None, str | None]:
        """
        Return the names of the parameters of the offsets of its frame
        (see the class): of x, y and the velocity, None for those it
        does not fit.
        """
        position = self._offsets.get('position', False)
        velocity = self._offsets.get('velocity', False)
        return (
            f'{self._name}_dx' if position else None,
            f'{self._name}_dy' if position else None,
            f'{self._name}_dv' if velocity else None)

    def sky_frame(self) -> SkyFrame:
        """
        Return the frame of its model on the sky (see SkyFrame and
        ObservationGroup): its origin is the reference pixel of its grid
        (see sky_rval), its offsets those it fits (see the class), and
        the frame of rest of its velocities that of its spectral axis
        (see SpectralAxis), if it has one that gives it.
        """
        spectral = self.spectral()
        return SkyFrame(
            self.sky_rval(), self._offset_params(),
            None if spectral is None else spectral.frame())

    def flux_scale(self) -> tuple[str, FluxScale] | None:
        """
        Return the parameter of its flux scale and how it scales its
        model (see the class), if it has one.
        """
        if self._flux_scale is None:
            return None
        return (f'{self._name}_flux_scale',
                self.flux_scale_kinds()[self._flux_scale])

    def source_grid(self) -> SourceGrid:
        """
        Return how the grids of the planes behind lenses that it sees
        are laid out.
        """
        return self._sky_options.source_grid

    def instrument(self) -> Instrument:
        """Return the instrument."""
        return self._sky_options.instrument

    def resolution(self) -> tuple[float, ...] | None:
        """
        Return the widths at half maximum of the PSF and the LSF of its
        instrument along each axis of the grid of its data, in its
        pixels and channels (0 without one), or None if its data are not
        on a grid (see Observation.resolution).
        """
        if not issubclass(self.dataset_class, DatasetGrid):
            return None
        instrument = self.instrument()
        return grid_resolution(self, instrument.psf(), instrument.lsf())

    def model_unit(
            self, key: str
    ) -> tuple[astropy.units.UnitBase | None, Beam | None]:
        """
        Return the unit of the values of a data item of its model, and
        their beam, of a unit per beam (see Observation.model_unit):
        those of its data, if any; without data, its items of light
        (see light_items) have its unit, if given (see the class), with
        the beam of the PSF of its instrument for a unit per beam
        (see light_unit), and the others none.
        """
        if (self._data_properties is not None or self._light is None
                or key not in self.light_items()):
            return super().model_unit(key)
        return self._light.unit, self._light_beam

    def output(
            self,
            data: np.ndarray,
            unit: astropy.units.UnitBase | None = None,
            beam: Beam | None = None
    ) -> GridData | SpectraData | np.ndarray:
        """
        Return an array of the form of its data as an output
        (see _output), with the unit and the beam, if given and the
        output takes them (GridData, SpectraData).
        """
        output = self._output(data)
        if not isinstance(output, (GridData, SpectraData)):
            return output
        return output._replace(unit=unit, beam=beam)

    def _output(
            self, data: np.ndarray
    ) -> GridData | SpectraData | np.ndarray:
        """
        Return an array of the form of the data as an output, without a
        unit.

        Here, on the grid of the observation, with its world
        coordinates; kinds of other data override this.

        Parameters
        ----------
        data : np.ndarray
            The array: the model, its mask or weights, or a residual.

        Returns
        -------
        GridData or SpectraData or np.ndarray
            The output.
        """
        return GridData(
            data, self._grid.coords, self._grid.spectral_axis)

    def oversampling(self) -> tuple[int, ...]:
        """Return the oversampling of the model along each axis."""
        return self._sky_options.oversampling

    def subpixels(self) -> int:
        """Return how finely each pixel of the model is sampled."""
        return self._sky_options.subpixels

    def dtype(self) -> np.dtype:
        """Return the floating type of the model."""
        return self._sky_options.dtype

    def fft_dtype(self) -> np.dtype:
        """
        Return the floating type of the FFT convolutions of the model.
        """
        return self._sky_options.fft_dtype

    def linear_params(self, seen: SeenGalaxies) -> dict[str, Linearity]:
        # Those of the components whose light it sees; the weights of
        # orbits only of those whose stars it sees on them,
        # see orbit_stars; and its flux scale
        scenes = self._scenes(seen)
        orbits = set(scenes.orbit_emitters())
        linear = self.linear_in_light()
        params: dict[str, Linearity] = {}
        for g, i, component in scenes.components():
            galaxy, mapping = seen.galaxies[g], seen.mappings[g]
            forms = galaxy.linear_params()
            names = galaxy.component_param_names(i)
            for param in component.linear_params():
                form = forms[names[param]]
                if isinstance(form, Orbits) and (g, i) not in orbits:
                    continue
                if isinstance(form, Additive) and not linear:
                    form = (
                        f"the observation of type {self.type()!r} is not "
                        f"linear in the light (e.g. moments, ratios of sums "
                        f"of the light)")
                params[mapping[names[param]]] = form
        if (flux_scale := self.flux_scale()) is not None:
            params[flux_scale[0]] = flux_scale[1]
        return params

    def _scenes(self, seen: SeenGalaxies) -> SeenScenes:
        """
        Return the scenes of the galaxies it sees (see make_scenes).
        """
        return make_scenes(seen, self.view(), self.data_unit())

    def check(self, seen: SeenGalaxies) -> None:
        scenes = self._scenes(seen)
        options = self._sky_options
        for scene in scenes.scenes:
            # The light of an image is blurred by its PSF and again by
            # ours
            scene.check_psf(options.instrument.psf())
            check_scene(scene)
        if options.pixel_weights is not None:
            weights_geometry(options.pixel_weights, seen)
        self._check_rest(scenes)
        self._check_scenes(scenes)

    def _check_rest(self, scenes: SeenScenes) -> None:
        """
        Raise ValueError, at the option of the rest of its spectral axis
        if it has none, unless it is enough to place the light it sees
        of each component (see View.check_rest).
        """
        spectral = self.spectral()
        rest = None if spectral is None else spectral.rest()
        path = [] if rest is not None else ['spectral', 'rest']
        for g, _, component in scenes.components():
            with config_path(*path):
                scenes.view().check_rest(
                    component.light(), rest,
                    scenes.seen.galaxies[g].redshift())

    def _check_scenes(self, scenes: SeenScenes) -> None:
        """
        Check that it can see its scenes (see make_scenes) through its
        instrument, with its flux scale of one value, if any, before any
        plan. Here, that it sees none of them through lenses with
        subpixels (the rays are of the centres of the pixels), and that
        it sees the stars on orbits whose weights are solved, if any
        (see orbit_stars); the kinds of moments also
        check that they see one line (see _moments.check_one_line), and
        ObservationRegionMoments more.

        Parameters
        ----------
        scenes : SeenScenes
            What is seen.

        Raises
        ------
        ValueError
            If it cannot.
        """
        if scenes.lensed() and self.subpixels() > 1:
            raise ValueError(
                "subpixels does not apply through lenses; use oversampling")
        if scenes.orbit_emitters() and self.orbit_stars is None:
            seeing = sorted(
                f"{type_} (their {cls.orbit_stars})" for type_, cls
                in observation_parser.registered_classes().items()
                if issubclass(cls, ObservationSky)
                and cls.orbit_stars is not None)
            raise ValueError(
                f"stars on orbits whose weights are solved to fit the data "
                f"(e.g. of Schwarzschild kinematics) are seen by "
                f"{', '.join(seeing)}; {self.type()} does not see them")

    def plan(
            self,
            driver: Driver,
            seen: SeenGalaxies,
            reference: Reference | None
    ) -> ObservationPlan:
        """
        Plan the evaluation of what it sees (see ObservationGroup.plan):
        the scenes of the galaxies it sees, along its line of sight
        (see make_scenes), as its kind of data (see _plan).

        Parameters
        ----------
        driver : Driver
            The driver it is evaluated on.
        seen : SeenGalaxies
            The galaxies it sees.
        reference : Reference, optional
            The values of the parameters at which the grids of the
            planes behind lenses that it sees are laid out
            (see ParamSpace.reference), with the masses of galaxies
            there; required with them.

        Returns
        -------
        ObservationPlan
            The plan.

        Raises
        ------
        ValueError
            If what it sees does not go with it (see make_scenes), or
            with its kind (see _plan), or it sees planes behind lenses
            and has no reference values.
        """
        plan = self._plan(driver, SkyDrawing(
            self._scenes(seen), reference, self._measured_pixels))
        # Its kind applies a flux scale of one value, see __init__; one
        # of several values multiplies the items of light of its plan
        scale = self.flux_scale()
        if scale is None or scale[1].axis is None:
            return plan
        return FluxScaledPlan(plan, driver, *scale, self._sky_options.dtype)

    def _measured_pixels(self) -> np.ndarray:
        """
        Return the pixels of the grid of the cube of its model (x and y,
        before the oversampling; see ModelCube) whose light its data
        measure. From them, the rays through the lenses in front of what
        it sees are traced (see TracePlan).

        Here, of kinds whose data are on pixels
        (see _data_pixels_shape): those where the data it is made for
        have values that count (see DataProperties), or all of them
        without data. Kinds of other data override this: those of their
        regions, or all of them for data that see the whole field
        (e.g. visibilities).

        Returns
        -------
        np.ndarray
            The pixels, a bool array of shape (ny, nx).
        """
        shape = self._data_pixels_shape()
        if self._data_properties is None:
            return np.ones(shape, dtype=bool)
        return self._data_properties.measured.values().reshape(shape)

    def _data_pixels_shape(self) -> tuple[int, int] | None:
        """
        Return the shape (ny, nx) of the pixels of its data, of kinds
        whose data are on pixels (see _measured_pixels; e.g. an image,
        or the pixels along a slit); here None, of the others
        (e.g. regions, or visibilities).
        """
        return None

    @abc.abstractmethod
    def _plan(self, driver: Driver, drawing: SkyDrawing) -> ObservationPlan:
        """
        Plan the evaluation of what it draws (see SkyDrawing) as its
        kind of data, with its options of every observation on the sky:
        its depth axis, for a scene that needs one, and the grids of the
        planes behind lenses (see plan_scenes), its instrument, the
        oversampling and the floating types of its model, its pixel
        weights and its flux scale of one value, if any
        (see SkyOptions).

        Parameters
        ----------
        driver : Driver
            The driver it is evaluated on.
        drawing : SkyDrawing
            What it draws: the scenes of the galaxies it sees (the
            components of each whose light is seen), and what lays out
            the planes behind lenses.

        Returns
        -------
        ObservationPlan
            The plan.

        Raises
        ------
        ValueError
            If the scenes cannot be planned (see CubePlan).
        """


def _check_fft_dtype(dtype: np.dtype, fft_dtype: np.dtype) -> None:
    """
    Raise ValueError if the floating type of the FFT convolutions of a
    model is less precise than that of the model.
    """
    if fft_dtype.itemsize < dtype.itemsize:
        raise ValueError(
            f"the fft_dtype ({fft_dtype.name}) is less precise than the "
            f"dtype ({dtype.name})")


def _option_classes(
        cls: type[ObservationSky], name: str
) -> tuple[type, ...]:
    """
    Return the classes of the annotation of an option of the constructor
    of a kind of observation (but None): one, or the members of a union,
    in their order.
    """
    annotation = option_types(cls.__init__)[name]
    return tuple(
        x for x in typing.get_args(annotation) or (annotation,)
        if x is not type(None))
