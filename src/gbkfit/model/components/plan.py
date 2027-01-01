"""
The evaluation of a component on a driver (ComponentPlan): what one
scene asks of it (SceneTarget), the grid it evaluates on (NativeGrid)
and its depth axis (DepthAxis), how it holds its fields for the march
of radiative transfer (FieldsLayout), the cubes of opacity of the dust
(OpacityCubes), and what a plan can do besides (Truncated, Absorbing).
"""

import abc
import dataclasses
from typing import (
    TYPE_CHECKING, Any, NamedTuple, NotRequired, Protocol, TypedDict,
    runtime_checkable)

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Grid
from gbkfit.params import ParamValues
from .stage import ComponentState
from .tracers import EmittedView, View

if TYPE_CHECKING:
    from ._units import DataUnit


__all__ = [
    'DepthAxis',
    'Truncated'
]


class DepthPlanes(NamedTuple):
    """
    The planes of a depth axis: the positions of their middles and their
    lengths along the line of sight (arcsec).
    """
    positions: np.ndarray
    lengths: np.ndarray


class DepthAxis(NamedTuple):
    """
    An axis along the line of sight (z): its number of voxels, their
    size and the position of the first (arcsec). It can go on beyond
    both ends of the voxels in planes of other lengths (ends, from the
    voxels outwards), for the light that fades out there (see Fading):
    it adds to the line of sight, and the extra outputs, which have the
    voxels alone, do not show it.
    """
    size: int
    step: float
    zero: float
    ends: tuple[float, ...] = ()

    def nplanes(self) -> int:
        """Return the number of its planes: its voxels and its ends."""
        return self.size + 2 * len(self.ends)

    def voxels(self) -> slice:
        """Return where its voxels are among its planes."""
        return slice(len(self.ends), len(self.ends) + self.size)

    def planes(self) -> DepthPlanes:
        """Return its planes, in the order of their positions."""
        sides = np.cumsum((0.0,) + self.ends)
        beyond = (sides[1:] + sides[:-1]) / 2
        near = self.zero - self.step / 2
        far = near + self.size * self.step
        return DepthPlanes(
            np.concatenate([
                near - beyond[::-1],
                self.zero + self.step * np.arange(self.size),
                far + beyond]),
            np.concatenate([
                self.ends[::-1], np.full(self.size, self.step), self.ends]))


class OpacityCubes(NamedTuple):
    """
    How the plan of a galaxy holds the dust that dims its light, in the
    cubes of opacity of its observation (see opacity_cubes): their
    number (0 without dust), the cube of each component of the galaxy
    with dust (an absorber, by index) and the factor of its optical
    depth at V there (an array of one value), and for each component
    whose light is evaluated (an emitter, by index), the ratios of the
    optical depths of the cubes to theirs at the wavelength of each of
    its lines or its band (an array of shape (nrows, ncubes)), or None
    without dust. The factors and the ratios follow the systemic
    velocities of the components: the model of the dust (None without
    dust) changes the arrays in place at each evaluation (its method
    update, of the values of the parameters of the galaxies), which the
    plans read then.
    """
    ncubes: int
    deposits: dict[int, tuple[int, np.ndarray]]
    ratios: dict[int, np.ndarray | None]
    model: Any = None


class NativeGrid(TypedDict):
    """
    The grid that component plans evaluate on, as the native evaluation
    functions take it: the 3d spatial grid (each in x, y, z order; the
    rotation in degrees) and the spectral axis. Without a depth axis,
    the z axis has size 1 (and step 0), and so does the spectral axis of
    an image. The grid can be a slab of planes of the depth axis: its
    planes from the plane slab_zero (0 for the whole axis) of an axis
    whose first plane is at spat_zero[2].

    A grid whose columns, rows or planes are not as far apart everywhere
    (see DepthAxis and peaks.PeakArea) has their positions, on the
    device, and the lengths of the planes along the line of sight (see
    the native GridArgs::spat_points). The planes are those of the whole
    depth axis, which the components evaluated on the host take from
    planes.
    """
    spat_size: tuple[int, int, int]
    spat_step: tuple[float, float, float]
    spat_zero: tuple[float, float, float]
    spat_rota: float
    slab_zero: int
    spec_size: int
    spec_step: float
    spec_zero: float
    points_x: NotRequired[DeviceArray]
    points_y: NotRequired[DeviceArray]
    points_z: NotRequired[DeviceArray]
    depths: NotRequired[DeviceArray]
    planes: NotRequired[DepthPlanes]


def native_arguments(grid: NativeGrid) -> dict[str, Any]:
    """Return the arguments of the native Grid of a grid."""
    return {key: value for key, value in grid.items() if key != 'planes'}


class PixelPoint(NamedTuple):
    """
    A point of each pixel of a grid where light is sampled: its offset
    from the centre of the pixel along x and y (in pixels), and its
    weight in the mean of the pixel.
    """
    x: float
    y: float
    weight: float

    def of(self, grid: NativeGrid) -> NativeGrid:
        """Return a grid moved so that its pixels are centred on it."""
        (x0, y0, z0), (dx, dy, _) = grid['spat_zero'], grid['spat_step']
        return grid | dict(
            spat_zero=(x0 + self.x * dx, y0 + self.y * dy, z0))


# The centre of the pixels, and that alone
PIXEL_CENTRE = PixelPoint(0.0, 0.0, 1.0)
PIXEL_CENTRES = (PIXEL_CENTRE,)


def pixel_points(subpixels: int) -> tuple[PixelPoint, ...]:
    """
    Return the points where the option subpixels of an observation
    samples each pixel (see ObservationSky): n x n of them of equal
    weights, one in each of the n x n squares of the pixel, on a grid
    turned by atan(1/n), so that no two share a row or a column (the
    centre alone for 1). An edge or a thin ridge of light along the rows
    or the columns then crosses the points one by one, in n^2 steps, not
    in n: the rotated grid of graphics cards and, for 2, that of
    GALACTUS.
    """
    n = subpixels
    return tuple(
        PixelPoint(
            (i + (j + 0.5) / n) / n - 0.5,
            (j + (n - 0.5 - i) / n) / n - 0.5, 1 / n ** 2)
        for j in range(n) for i in range(n))


class FieldsLayout(NamedTuple):
    """
    How an emitter holds its fields for the march of radiative transfer
    (see the native FieldsArgs::fields): nslots values in each voxel of
    the 3d grid (a volume, e.g. a thick disk: j, v, s, and with line
    opacity, the light times the coefficient of each line), or in each
    spaxel (a layer at a depth along each line of sight: j, v, s and the
    position along the depth axis, in voxels; e.g. a thin disk or a
    point).
    """
    layer: bool
    nslots: int
    line_opacity: bool = False

    def shape(self, grid: NativeGrid) -> tuple[int, ...]:
        """Return the shape of the fields on a grid."""
        size_x, size_y, size_z = grid['spat_size']
        planes = (size_y, size_x) if self.layer else (size_z, size_y, size_x)
        return (self.nslots,) + planes


@dataclasses.dataclass(frozen=True)
class SceneTarget:
    """
    What the plans of components are made for: a scene of an
    observation, or the light of the components alone (see GalaxyLight).

    Attributes
    ----------
    driver : Driver
        The driver of the evaluation.
    spatial : Grid or None
        The grid of the x and y axes. None for the light alone, whose
        grid comes with each evaluation.
    spectral : Grid
        The spectral axis, of one channel for an image.
    dtype : np.dtype
        The floating type of the evaluation.
    view : View or EmittedView
        What the observation sees of the light, on a spectral axis or in
        an image; or the light as the components emit it.
    data_unit : DataUnit or None
        The unit of the data of the observation, which the light takes
        (see Component.plan). None without data.
    smoothing : float or None
        The dispersion (km/s) by which the instrument smooths the
        spectra of the model. None for an image.
    lensed : bool
        Whether the grid is the source plane of a gravitational lens.
        The lens draws its image by sampling the grid at the rays of the
        image, so the light on the grid must be a surface brightness
        that the grid resolves.
    subpixels : int
        How finely each pixel is sampled (see pixel_points).
    """
    driver: Driver
    spatial: Grid | None
    spectral: Grid
    dtype: np.dtype
    view: View | EmittedView
    data_unit: DataUnit | None
    smoothing: float | None
    lensed: bool = False
    subpixels: int = 1


class ComponentPlan(abc.ABC):
    """
    The evaluation of a component on a driver and dtype, in two stages:
    the opacity of all the components of a galaxy (those whose opacity
    dims the others, see Opacity.dims_others, with Absorbing plans),
    then the light of those an observation sees, dimmed by that opacity;
    or, for the march of radiative transfer, the fields of the light
    instead of the light.
    """

    @abc.abstractmethod
    def samples_points(self) -> bool:
        """
        Return whether the light of each pixel is that at its centre (a
        smooth component), so that the mean of several points of the
        pixel is closer to that of the pixel (see pixel_points); or all
        that falls in it, wherever it does (e.g. clouds, particles or a
        point).
        """

    @abc.abstractmethod
    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        """
        Add the light of the component to the outputs.

        Parameters
        ----------
        params : dict
            The values of its parameters, by name.
        grid : NativeGrid
            The grid of the evaluation.
        outputs : dict
            The arrays the component adds to, which can be left out
            (None): the 'image' or 'scube', and on the 3d grid its
            brightness ('bdata') and brightness after the opacity
            ('obdata'); it reads the optical depth from the viewer to
            the far side of each voxel of each cube of opacity ('odata',
            of shape (ncubes, nz, ny, nx)), which it scales with its
            opacity_ratios (see Component.plan).
        out_extra : dict, optional
            Where its extra outputs (on the host) go, if wanted.
        state : ComponentState, optional
            Its state in the evaluation (see ComponentStage.state).
        point : PixelPoint, optional
            Where it samples its light in each pixel, if it does at
            points (see samples_points). Its weight multiplies the light
            that the component adds to the image or the cube, not its
            other outputs.
        """

    @abc.abstractmethod
    def fields_layout(self) -> FieldsLayout:
        """Return how it holds its fields (see evaluate_fields)."""

    @abc.abstractmethod
    def evaluate_fields(
            self,
            params: ParamValues,
            grid: NativeGrid,
            fields: DeviceArray,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        """
        Write the fields of its light that the march of radiative
        transfer reads (see FieldsLayout), instead of its light: its
        light without the flux of its lines (or the flux ratio of its
        band), its velocity and its dispersion, in each voxel or spaxel
        of the grid (0 where there is none).

        Parameters
        ----------
        params : dict
            The values of its parameters, by name.
        grid : NativeGrid
            The grid of the evaluation.
        fields : DeviceArray
            The fields, of the shape of its layout on the grid
            (see FieldsLayout.shape).
        out_extra : dict, optional
            Where its extra outputs (on the host) go, if wanted.
        state : ComponentState, optional
            Its state in the evaluation (see ComponentStage.state).
        point : PixelPoint, optional
            Where it samples its light in each pixel, if it does at
            points (see samples_points); without its weight.
        """

    @abc.abstractmethod
    def line_values(self, params: ParamValues) -> np.ndarray:
        """
        Return how the march of radiative transfer spreads the light of
        its fields (see evaluate_fields) along the spectral axis: the
        offset, scale and flux of each of its lines that it evaluates
        (an array of shape (nlines, 3); see the native GridArgs::lines),
        with the flux ratios of the given parameters; in an image, one
        row of the flux of its band (see Bands), whose offset and scale
        are 0.
        """


@runtime_checkable
class Truncated(Protocol):
    """
    A plan of a component that an option can shape rather than hold
    (e.g. the zmax of a height trait of a disk; see ComponentPlan).
    """

    def warn_truncation(
            self,
            params: ParamValues,
            state: ComponentState | None,
            label: str
    ) -> None:
        """
        Log a warning where an option of its component shapes it, at the
        values of its parameters and with what its galaxy gives it (its
        state, if any), with its label (its name, or its position) in
        the message.
        """


@runtime_checkable
class Absorbing(Protocol):
    """
    A plan of a component whose opacity dims the light of the others
    (see Opacity.dims_others; e.g. that of dust; see ComponentPlan).
    """

    def evaluate_opacity(
            self,
            params: ParamValues,
            grid: NativeGrid,
            odata: DeviceArray,
            scale: float,
            out_extra: dict[str, Any] | None,
            state: ComponentState | None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        """
        Add the optical depth of the component times scale to that of
        each voxel of a cube of opacity (odata), with what its galaxy
        gives it, its state, if any (see ComponentStage.state), at a
        point of each pixel (see ComponentPlan.evaluate_fields); its
        extra output 'odata' has its optical depth (at V).
        """
