"""
Views cut from cubes (see cut), wherever the cubes are from: what is
said of each (see answers), with its arrays.
"""

import dataclasses
from collections.abc import Hashable, Iterable, Mapping, Sequence

import numpy as np

from gbkfit import prep
from gbkfit.analysis import pv_diagram
from gbkfit.units import format_unit, parse_unit
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.model import Quantity, Unit, series
from gbkfit_server.scene.axes import KMS, SpectralAxis

from .answers import (
    PV,
    MaskKind,
    MomentMap,
    MomentsView,
    Plane,
    PlanesView,
    ProfilesView,
    PVView,
    RefusedView,
    SpectraView,
    Spectrum,
    ViewAnswer,
)
from .cubes import ArrayKind, Cube, Cubes
from .measures import (
    GROW,
    MomentMethod,
    channel_range,
    cube_extent,
    cube_range,
    error_of_sum,
    grown_signal,
    is_signal_alone,
    model_moments_of,
    moments_of,
    noise_of_spectra,
    sum_of,
)
from .requests import (
    LIGHT_KINDS,
    AnyView,
    Box,
    LightKind,
    MomentName,
    MomentsRequest,
    Pixel,
    PlanesRequest,
    ProfilesRequest,
    PVRequest,
    SpectraRequest,
)


__all__ = [
    'CutView',
    'CutViews',
    'cut',
    'joined'
]


# The moment maps that need a series fitted to every spectrum
_FITTED = ('h3', 'h4')

# The kinds whose signal is the mask of the views of an item: the first
# of them that it has
_MEASURED: tuple[ArrayKind, ...] = ('data', 'mock', 'model')

# What is said of a view, or of several, and their arrays by their names
type CutView = tuple[ViewAnswer, dict[str, np.ndarray]]
type CutViews = tuple[tuple[ViewAnswer, ...], dict[str, np.ndarray]]


def cut(
        cubes: Cubes, request: AnyView, masking: Cubes | None = None,
        prefix: str = ''
) -> CutView:
    """
    Return a view of cubes, and its arrays by their names.

    Parameters
    ----------
    cubes : Cubes
        The cubes.
    request : AnyView
        The view. Of the kinds that it asks for, it has those that are
        there.
    masking : Cubes, optional
        Those of the data whose signal is the mask of its moments or
        profiles; the same by default.
    prefix : str, optional
        What the names of its arrays begin with.
    """
    try:
        seen = _Seen.of(cubes, request.item, request.kinds, prefix)
        match request:
            case PlanesRequest():
                return _planes(seen, request)
            case SpectraRequest():
                return _spectra(seen, request)
            case MomentsRequest():
                return _moments(seen, request, _Signal(
                    masking or cubes, request.item, request.seed_snr))
            case ProfilesRequest():
                return _profiles(seen, _Signal(
                    masking or cubes, request.item, request.seed_snr))
            case PVRequest():
                return _pv(seen, request)
    except Invalid as e:
        return RefusedView(problem=str(e)), {}


def joined(views: Iterable[CutView]) -> CutViews:
    """Return views, whose arrays have names of their own, as one."""
    answers, arrays = [], {}
    for answer, own in views:
        answers.append(answer)
        arrays |= own
    return tuple(answers), arrays


@dataclasses.dataclass(frozen=True)
class _Seen:
    """
    What a view is of.

    Attributes
    ----------
    cubes : Cubes
        The cubes that it is cut from.
    kinds : dict
        The cubes of the kinds that it asks for and that are there.
    prefix : str
        What the names of its arrays begin with.
    """
    cubes: Cubes
    kinds: dict[ArrayKind, Cube]
    prefix: str

    @classmethod
    def of(
            cls, cubes: Cubes, item: str | None, asked: Sequence[ArrayKind],
            prefix: str
    ) -> _Seen:
        """
        Return what a view of an item and of some kinds is of.

        Raises
        ------
        Invalid
            If there is no such item, or none of the kinds.
        """
        there = cubes.items[cubes.item_name(item)]
        kinds: dict[ArrayKind, Cube] = {
            kind: there[kind] for kind in asked if kind in there}
        if not kinds:
            raise Invalid(
                f"no {' nor '.join(asked)} here, only {', '.join(there)}")
        return cls(cubes, kinds, prefix)

    @property
    def shape(self) -> tuple[int, ...]:
        """That of its cubes, all of one: (channels, ny, nx)."""
        return next(iter(self.kinds.values())).values.shape

    @property
    def spectral_axis(self) -> SpectralAxis | None:
        """That of its cubes, if it is known."""
        return next(iter(self.kinds.values())).spectral_axis


class _Signal:
    """
    The signal of the data of an item, which is the mask of views.

    Parameters
    ----------
    cubes : Cubes
        The cubes of the data; of those without data, a mock is as data,
        or else the model itself.
    item : str or None
        The item; the first by default.
    seed_snr : float
        The signal-to-noise ratio of the seeds of the mask; 0: every
        voxel is in it.
    """

    def __init__(self, cubes: Cubes, item: str | None, seed_snr: float):
        self._seed_snr = seed_snr
        kinds = cubes.items[cubes.item_name(item)]
        self._kind: ArrayKind = next(
            kind for kind in _MEASURED if kind in kinds)
        self._data = kinds[self._kind]
        self._error = kinds.get('error')
        self._model = kinds.get('model')

    @property
    def key(self) -> Hashable:
        """What it is, for what is measured with it."""
        return self._data.measures.cube_id, self._seed_snr

    @property
    def grown_to_snr(self) -> float:
        """
        The signal-to-noise ratio to which the mask grows from its
        seeds. The mask of regions does not grow.
        """
        return self._seed_snr * (1 if self._data.has_regions else GROW)

    @property
    def is_masked(self) -> bool:
        """Whether some voxels can be out of the mask."""
        return self._seed_snr > 0

    @property
    def is_alone(self) -> bool:
        """Whether the data have nothing but their signal."""
        if self._data.has_regions:
            # A few channels of a region can have no negative value, so
            # that their noise is not told by the sign
            return self._kind == 'model'
        return self._data.measures.get(
            'is_signal_alone',
            lambda: is_signal_alone(self._data.values, self._errors))

    @property
    def mask_kind(self) -> MaskKind:
        """Which voxels are in the mask."""
        if self.is_alone:
            return 'none' if self._kind == 'model' else 'data'
        return 'signal' if self.is_masked else 'none'

    def is_of(self, cube: Cube) -> bool:
        """Check whether it is the signal of a cube itself."""
        return cube is self._data

    @property
    def noise_is_given(self) -> bool:
        """Whether the errors of the data are given, not measured."""
        return self._error is not None

    def mask(self, cube: Cube) -> np.ndarray:
        """
        Return the voxels of a cube that are in the mask.

        Raises
        ------
        Invalid
            If the cube is not of the shape of the data.
        """
        if not self.is_masked:
            return np.ones(cube.values.shape, bool)
        self._check_shape(cube)

        def measure() -> np.ndarray:
            values = self._data.values
            if self.is_alone:
                return np.isfinite(values)
            if self._data.has_regions:
                # Two regions side by side in the array can be far apart
                # on the sky: the signal does not grow from one to the
                # other
                return values >= self._seed_snr * self.noise(cube)
            return grown_signal(values, self._seed_snr, self._errors)

        return self._data.measures.get(('signal', self._seed_snr), measure)

    def noise(self, cube: Cube) -> np.ndarray:
        """
        Return the noise of the data at the voxels of a cube.

        Raises
        ------
        Invalid
            If the cube is not of the shape of the data.
        """
        self._check_shape(cube)
        if self._errors is not None:
            return self._errors
        if self._data.has_regions:
            # Only evaluations have regions, and always with a model
            assert self._model is not None
            return noise_of_spectra(self._data.values, self._model.values)
        return prep.noise_errors(self._data.values)

    @property
    def _errors(self) -> np.ndarray | None:
        """The errors of the data, if they are given."""
        return None if self._error is None else self._error.values

    def _check_shape(self, cube: Cube) -> None:
        """Check that a cube is of the shape of the data."""
        expected, found = self._data.values.shape, cube.values.shape
        if found != expected:
            raise Invalid(
                f"of the shape {found}, not that of the data of the mask, "
                f"{expected}")


def _planes(seen: _Seen, request: PlanesRequest) -> CutView:
    """Return a channel of cubes."""
    channel = request.channel
    nchannels = next(iter(seen.kinds.values())).planes.shape[0]
    if channel >= nchannels:
        raise Invalid(f"no channel {channel}, only 0 to {nchannels - 1}")
    planes, arrays = [], {}
    for kind, cube in seen.kinds.items():
        name = f'{seen.prefix}{kind}'
        arrays[name] = cube.planes[channel]
        extent = cube.measures.get(
            'data_range', lambda cube=cube: cube_extent(cube.values))
        planes.append(Plane(
            kind=kind, array=name, unit=cube.unit, data_range=extent,
            display_range=None if extent is None or kind not in LIGHT_KINDS
            else cube.measures.get(
                'display_range', lambda cube=cube: cube_range(cube.values))))
    axis = seen.spectral_axis
    return PlanesView(
        channel=channel, nchannels=nchannels,
        position=None if axis is None or len(axis.values) != nchannels
        else Quantity(value=axis.values[channel], unit=axis.unit),
        planes=tuple(planes)), arrays


def _spectra(seen: _Seen, request: SpectraRequest) -> CutView:
    """Return the spectra of a region of cubes."""
    region = request.region
    _, ny, nx = seen.shape
    match region:
        case Pixel(x=x, y=y):
            x0, x1, y0, y1 = x, x, y, y
        case Box():
            x0, x1, y0, y1 = region.x0, region.x1, region.y0, region.y1
        case _:
            x0, x1, y0, y1 = 0, nx - 1, 0, ny - 1
    if not (0 <= x0 <= x1 < nx and 0 <= y0 <= y1 < ny):
        raise Invalid(
            f"x {x0} to {x1}, y {y0} to {y1} is not in the {nx} x {ny} "
            f"pixels")
    is_pixel = isinstance(region, Pixel)
    spectra = tuple(
        Spectrum(kind=kind, unit=cube.unit, values=series(
            cube.values[:, y0, x0] if is_pixel else _summed(
                cube, cube.values[:, y0:y1 + 1, x0:x1 + 1])))
        for kind, cube in seen.kinds.items())
    return SpectraView(
        spectral_axis=seen.spectral_axis,
        reduction='pixel' if is_pixel else 'sum',
        npixels=(x1 - x0 + 1) * (y1 - y0 + 1), spectra=spectra), {}


def _profiles(seen: _Seen, signal: _Signal) -> CutView:
    """Return the sums of cubes over the pixels of a signal."""
    footprint = signal.mask(next(iter(seen.kinds.values()))).any(axis=0)
    spectra = tuple(
        Spectrum(kind=kind, unit=cube.unit, values=series(
            _summed(cube, cube.values[:, footprint])))
        for kind, cube in seen.kinds.items())
    return ProfilesView(
        spectral_axis=seen.spectral_axis,
        npixels=int(np.count_nonzero(footprint)), spectra=spectra), {}


def _summed(cube: Cube, pixels: np.ndarray) -> np.ndarray:
    """
    Return the sum of some pixels of a cube in each channel; of errors,
    the error of that sum.
    """
    kind = cube.error_kind
    if kind is None:
        return sum_of(pixels)
    return np.array([error_of_sum(channel, kind) for channel in pixels])


def _moments(
        seen: _Seen, request: MomentsRequest, signal: _Signal) -> CutView:
    """Return moment maps of cubes, of the voxels of a signal."""
    channels = _Channels.of(seen, request)
    # Measured together, but for those that are fitted
    methods: set[MomentMethod] = {
        'gauss_hermite' if name in _FITTED else 'moments'
        for name in request.maps}
    maps, arrays = [], {}
    for kind in request.kinds:
        if kind not in seen.kinds:
            continue
        found: dict[str, np.ndarray] = {}
        for method in methods:
            found |= _moments_of(seen, kind, signal, channels, method)
        for name in request.maps:
            array = f'{seen.prefix}{kind}/{name}'
            arrays[array] = found[name]
            maps.append(MomentMap(
                kind=kind, name=name, array=array,
                unit=_moment_unit(name, seen.kinds[kind].unit)))
    needs_noise = signal.is_masked and (
        not signal.is_alone or any(
            _is_compared(kind, cube, signal)
            for kind, cube in seen.kinds.items()))
    return MomentsView(
        maps=tuple(maps),
        mask=signal.mask_kind,
        seed_snr=request.seed_snr, grown_to_snr=signal.grown_to_snr,
        noise=None if not needs_noise else
        'given' if signal.noise_is_given else 'measured',
        line=request.line,
        channels=(channels.part.start, channels.part.stop - 1)), arrays


@dataclasses.dataclass(frozen=True)
class _Channels:
    """
    The channels that moments are of.

    Attributes
    ----------
    line : str or None
        The line that they are about, if there are several.
    part : slice
        Which they are.
    velocities : ndarray
        Their velocities; of a line, as of its own rest (km/s).
    """
    line: str | None
    part: slice
    velocities: np.ndarray

    @classmethod
    def of(cls, seen: _Seen, request: MomentsRequest) -> _Channels:
        """
        Return the channels of the moments of cubes.

        Raises
        ------
        Invalid
            If they are not of velocities, or there are no such ones.
        """
        axis = seen.spectral_axis
        if axis is None or axis.quantity != 'velocity':
            raise Invalid(
                "moments need channels of velocities: those of wavelengths "
                "or frequencies are, with the rest of a line")
        if request.line is None:
            part = channel_range(len(axis.values), request.channels)
            return cls(None, part, np.array(axis.values)[part])
        for line in seen.cubes.lines:
            if line.name == request.line:
                return cls(line.name, line.channels, line.velocities)
        raise Invalid(f"no line '{request.line}' here")

    @property
    def key(self) -> Hashable:
        """What they are, for what is measured of them."""
        return self.line, self.part.start, self.part.stop


def _moments_of(
        seen: _Seen, kind: LightKind, signal: _Signal,
        channels: _Channels, method: MomentMethod
) -> Mapping[str, np.ndarray]:
    """
    Return the moment maps of a cube that a method measures, by their
    names.
    """
    cube, part = seen.kinds[kind], channels.part

    def measure() -> dict[str, np.ndarray]:
        values, mask = cube.values[part], signal.mask(cube)[part]
        if signal.is_masked and _is_compared(kind, cube, signal):
            return model_moments_of(
                values, channels.velocities, mask,
                signal.noise(cube)[part], method)
        return moments_of(values, channels.velocities, mask, method)

    return cube.measures.get(
        ('moments', signal.key, channels.key, method), measure)


def _is_compared(kind: ArrayKind, cube: Cube, signal: _Signal) -> bool:
    """
    Check whether the moments of a cube are compared with those of the
    data of a signal: those of a model of them.
    """
    return kind == 'model' and not signal.is_of(cube)


def _moment_unit(name: MomentName, unit: Unit) -> Unit:
    """Return the unit of a moment map of a cube of values of a unit."""
    if name == 'moment0':
        return None if unit is None \
            else format_unit(parse_unit(f'{unit} {KMS}'))
    return KMS if name in ('moment1', 'moment2') else ''


def _pv(seen: _Seen, request: PVRequest) -> CutView:
    """Return the position-velocity diagrams of cubes."""
    diagrams, arrays, positions = [], {}, np.empty(0)
    for kind, cube in seen.kinds.items():
        nchannels, ny, nx = cube.values.shape
        axis = cube.spectral_axis
        with input_errors(str):
            found = pv_diagram(
                cube.values,
                np.arange(nchannels, dtype=float) if axis is None
                else np.array(axis.values),
                request.centre_pixel or ((nx - 1) / 2, (ny - 1) / 2),
                request.position_angle, request.width)
        name = f'{seen.prefix}{kind}'
        positions, arrays[name] = found.positions, found.data
        diagrams.append(PV(kind=kind, array=name, unit=cube.unit))
    return PVView(
        positions=tuple(positions.tolist()),
        pixel_scale=seen.cubes.pixel_scale,
        spectral_axis=seen.spectral_axis, diagrams=tuple(diagrams)), arrays
