"""
The cones: shells around an apex, with traits (NodalCone), evaluated
smoothly (SmoothCone).
"""

import abc
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from gbkfit.driver import DeviceArray, Driver
from gbkfit.math.interpolation import Interpolator
from gbkfit.params import ParamDesc, ParamScalarDesc, ParamValues
from ...geometries import GEOMETRY_UNITS, Turn, geometry_pdesc
from .._native import BufferedPlan
from .._nodal import Nodal, evaluate_native_traits, native_traits
from ..peaks import Peak
from ..plan import PIXEL_CENTRE, NativeGrid, PixelPoint
from ..stage import ComponentState
from ..traits import Amplitude, Trait


# The kinds of traits of a cone: density (r), velocity (v) and
# dispersion (d) polar (p) and height (h) traits, selection (s) polar
# traits, and the polar traits of the coefficients of its line opacity
# (o)
TRAIT_KINDS = ('rpt', 'rht', 'vpt', 'vht', 'dpt', 'dht', 'spt', 'opt')

# The sides that a cone can have: both, or the positive one (along the
# positive side of its axis) or the negative one only
SIDES = ('both', 'positive', 'negative')

# The geometric parameters of a cone: its systemic velocity (only with
# velocity traits), its apex, its axis and its wall
GEOMETRY_PDESCS = {
    name: geometry_pdesc(name) for name in GEOMETRY_UNITS
} | dict(
    wall=ParamScalarDesc(
        title='Wall angle',
        desc="the angle of the mid-surface of the walls from the axis",
        min=0, max=90, unit='deg', default=30))


class NodalCone(Nodal):
    """
    A cone: its sides, its radial nodes (shells, spheres around its
    apex) and its traits (see traits), whose parameters are those of its
    traits and of its geometry: its apex (xpos, ypos), its axis, the
    spin axis of a disk of position angle posa and inclination incl, the
    angle of the mid-surface of its walls from the axis (wall), and with
    velocity traits, its systemic velocity (vsys).
    """

    def __init__(
            self,
            sides: str,
            rnodes: Sequence[float],
            rstep: float,
            interp: type[Interpolator],
            traits_: dict[str, Sequence[Trait]],
            prefixes: dict[str, str | Sequence[str]],
            amplitudes: dict[str, Amplitude],
            opacity_lines: Sequence[int] = (),
            places: Mapping[str, Sequence[tuple[str | int, ...]]] = {}
    ):
        """
        sides is one of SIDES; the others are as those of Nodal.
        """
        super().__init__(
            TRAIT_KINDS, rnodes, rstep, interp, traits_, prefixes,
            amplitudes, opacity_lines, places)
        self._sides = sides
        self._geometry_pdescs = {
            name: pdesc for name, pdesc in GEOMETRY_PDESCS.items()
            if name != 'vsys' or self.traits('vpt')}
        self._pdescs = self._geometry_pdescs | self._traits.pdescs()

    def sides(self) -> str:
        """Return its sides (see SIDES)."""
        return self._sides

    def geometry_pdescs(self) -> dict[str, ParamDesc]:
        return self._geometry_pdescs

    def pdescs(self) -> dict[str, ParamDesc]:
        return self._pdescs

    @abc.abstractmethod
    def plan(
            self,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ) -> BufferedPlan:
        """
        Plan the evaluation of the cone on the given driver and dtype,
        which owns the memory it needs. nlines is the number of light
        lines it adds to spectral cubes (0 without them), and
        opacity_rows the row of the line of each trait of line opacity
        among them (-1 for a line it does not evaluate; see LightSetup).
        turn is the turn of its galaxy, if that is seen from another
        side.
        """


class SmoothCone(NodalCone):
    """A cone evaluated smoothly: on the voxels of its grid."""

    def plan(
            self,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ) -> SmoothConePlan:
        return SmoothConePlan(
            self, driver, nlines, dtype, opacity_rows, turn)


class SmoothConePlan(BufferedPlan):
    """
    The evaluation of a SmoothCone on a driver and dtype: the native
    description of the cone, and its parameter values (geometry and
    traits, and the values of its emission lines) in one buffer
    (see BufferedPlan).
    """

    def __init__(
            self,
            cone: SmoothCone,
            driver: Driver,
            nlines: int,
            dtype: np.dtype,
            opacity_rows: Sequence[int] | None = None,
            turn: Turn | None = None
    ):
        # The number of values of each group of parameters: one for each
        # geometric parameter, and the values of all the traits of each
        # kind; and after a turn, the azimuth of its line of nodes
        geometry = (*cone.geometry_pdescs(),
                    *(('theta0',) if turn is not None else ()))
        super().__init__(
            driver, dtype,
            dict.fromkeys(geometry, 1) | cone.nodal_traits().sizes(),
            nlines, bool(cone.traits('opt')))
        buffer = self._buffer

        # Describe the cone to the native module: its sides, its
        # (sub)nodes, the device memory of its geometric parameters, and
        # its traits (with the row of the line of each trait of line
        # opacity)
        self._native_cone = driver.native_class('Cone', dtype)(
            positive=cone.sides() != 'negative',
            negative=cone.sides() != 'positive',
            rnodes=driver.mem_copy_h2d(np.array(cone.subrnodes(), dtype)),
            **{name: buffer.device(name) for name in geometry},
            **native_traits(
                driver, dtype, cone.nodal_traits(), buffer, opacity_rows))
        self._cone = cone
        self._geometry = geometry
        self._turn = turn

    def evaluate(
            self,
            params: ParamValues,
            grid: NativeGrid,
            outputs: dict[str, DeviceArray | None],
            out_extra: dict[str, Any] | None,
            density_key: str,
            lines: np.ndarray | None = None,
            rdata_scale: float = 1.0,
            image_scale: float = 1.0,
            state: ComponentState | None = None,
            point: PixelPoint = PIXEL_CENTRE
    ) -> None:
        self._write_params(params, lines)
        self._evaluate_native(
            lambda *native: self._backend.cone_evaluate(
                self._native_cone, *native),
            grid, point, self.peaks(params, grid), outputs, out_extra,
            density_key, rdata_scale, image_scale,
            velocity=bool(self._cone.traits('vpt')),
            dispersion=bool(self._cone.traits('dpt')))

    def peaks(self, params: ParamValues, grid: NativeGrid) -> Sequence[Peak]:
        # The traits of a cone peak at its apex
        cores = self._cone.cores(params)
        if cores is None:
            return ()
        return [Peak(
            params['xpos'], params['ypos'], 0.0, float(cores.width.min()))]

    def evaluate_polar_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            theta: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each polar trait of one kind ('rpt', 'vpt', 'dpt' or
        'spt') at points of the mid-surface of the walls of the cone, as
        the cone is evaluated: r the distance (arcsec) from its apex,
        and theta the azimuth (degrees) around its axis; the velocity
        traits give their speeds, each along its direction. A row for
        each trait, of the shape of the points
        (see _profiles.TraitsPlan).
        """
        r, theta = np.broadcast_arrays(r, theta)
        return self._evaluate_traits(
            self._backend.cone_ptraits_evaluate, params, kind,
            dict(r=r, theta=theta), wall=float(params['wall']))

    def evaluate_height_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each height trait of one kind ('rht', 'vht' or 'dht')
        at points of the cone, as the cone is evaluated: r the distance
        (arcsec) from its apex, and z the distance (arcsec) from the
        mid-surface of its walls. A row for each trait, of the shape of
        the points.
        """
        r, z = np.broadcast_arrays(r, z)
        return self._evaluate_traits(
            self._backend.cone_htraits_evaluate, params, kind,
            dict(r=r, z=z))

    def _evaluate_traits(
            self,
            function: Callable[..., None],
            params: ParamValues,
            kind: str,
            points: dict[str, np.ndarray],
            **options: Any
    ) -> np.ndarray:
        """
        Evaluate the traits of one kind with a native function of traits
        at points (see _nodal.evaluate_native_traits), of the values of
        the parameters of the cone.
        """
        self._write_params(params, None)
        return evaluate_native_traits(
            self._driver, self._dtype, function, self._native_cone,
            self._cone.nodal_traits(), kind, points, **options)

    def _write_params(
            self, params: ParamValues, lines: np.ndarray | None
    ) -> None:
        """
        Write the parameter values into the host memory, with the
        node-wise parameters at the subnodes (interpolated if given at
        the nodes), and the values of the lines if given, and copy them
        to the device at once.
        """
        buffer = self._buffer
        params = dict(params) if self._turn is None \
            else self._turn.axis(params)
        for name in self._geometry:
            buffer.host(name)[:] = params[name]
        self._cone.nodal_traits().fill(buffer, params)
        self._write_lines(lines)
        buffer.copy_to_device()
