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
    TYPE_CHECKING, Any, NamedTuple, Protocol, TypedDict,
    runtime_checkable)

import numpy as np

from gbkfit.driver import DeviceArray, Driver
from gbkfit.grid import Grid
from gbkfit.params import ParamValues
from .stage import ComponentState
from .tracers import View

if TYPE_CHECKING:
    from ._units import DataUnit


__all__ = [
    'DepthAxis',
    'LaidOut',
    'Truncated'
]


class DepthAxis(NamedTuple):
    """
    An axis along the line of sight (z): its number of voxels, their
    size and the position of the first (arcsec).
    """
    size: int
    step: float
    zero: float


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
    """
    spat_size: tuple[int, int, int]
    spat_step: tuple[float, float, float]
    spat_zero: tuple[float, float, float]
    spat_rota: float
    slab_zero: int
    spec_size: int
    spec_step: float
    spec_zero: float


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
    What one scene of an observation asks of each galaxy that it
    evaluates, and of their components: the driver of the evaluation,
    the grid of its x and y axes (spatial) and its spectral axis (one
    axis), the floating type, what the observation sees of the light
    (see View: its tracer, on a spectral axis or in an image), the unit
    of the data of the observation, which the light takes (None without
    data; see Component.plan), the dispersion (km/s) by which the
    instrument smooths the spectra of the model (None for an image), and
    whether the grid is the source plane of a gravitational lens
    (lensed), whose image the lens draws by sampling it at the rays of
    the image: light drawn on it must be a surface brightness that the
    grid resolves.
    """
    driver: Driver
    spatial: Grid
    spectral: Grid
    dtype: np.dtype
    view: View
    data_unit: DataUnit | None
    smoothing: float | None
    lensed: bool = False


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
    def evaluate_emission(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            state: ComponentState | None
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
            state: ComponentState | None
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
class LaidOut(Protocol):
    """
    A plan of a component that lays out once what it keeps for all
    evaluations, at the reference values of the parameters
    (see ParamSpace.reference; e.g. the start of a fit), given when its
    observation is planned (see ObservationGroup.plan): e.g. a disk of
    clouds splits its clouds among its rings by their flux there
    (see CloudDiskPlan). Without them, each evaluation lays it out at
    its own values (see ComponentPlan).
    """

    def lay_out(self, params: ParamValues) -> None:
        """
        Lay out what it keeps for all evaluations at the reference
        values of its parameters, by its own names.

        Raises
        ------
        ValueError
            If it cannot be laid out at those values (e.g. a flux that
            is not a finite number).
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
            state: ComponentState | None
    ) -> None:
        """
        Add the optical depth of the component times scale to that of
        each voxel of a cube of opacity (odata), with what its galaxy
        gives it, its state, if any (see ComponentStage.state); its
        extra output 'odata' has its optical depth (at V).
        """
