"""
The evaluation of a component of a light profile (ProfiledPlan).
"""

import abc
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from gbkfit.driver import DeviceArray, Driver
from gbkfit.params import ParamValues
from ._motion import ComponentMotion, TraitsMotion
from ._native import BufferedPlan
from ._nodal import evaluate_native_traits, native_traits
from .light_profiles import LightProfile
from .plan import PIXEL_CENTRE, NativeGrid, PixelPoint
from .stage import ComponentState

if TYPE_CHECKING:
    from .profiled import ProfiledComponent


class ProfiledPlan(BufferedPlan):
    """
    The evaluation of a component of a light profile
    (see ProfiledComponent) on a driver and dtype: its native
    description, and the values of the parameters that place it and of
    its shape, of the terms of its profile and their function (and table
    or pieces, if any), and of the motion of its stars, if it evaluates
    it (see ComponentMotion), in one buffer (see BufferedPlan), written
    at each evaluation: those of its density on a grid with a depth
    axis, and those of its projection on a grid without one.

    Parameters
    ----------
    component : ProfiledComponent
        The component.
    driver : Driver
        The driver.
    dtype : np.dtype
        The floating type.
    placement : dict
        The number of values of each group of the buffer that places it
        or has its shape, by name (see _write_placement).
    nlines : int
        The number of the lines it adds to spectral cubes (0 without
        them; see the native GridArgs::lines), which need the motion of
        its stars.
    motion : ComponentMotion, optional
        The motion of its stars, if it evaluates it.
    opacity_rows : Sequence of int, optional
        The row of the line of each trait of its line opacity, if any,
        among the lines (-1 for a line it does not evaluate;
        see LightSetup).
    options : dict
        Other arguments of its native class.
    """

    # The name of its native class; the functions that evaluate it start
    # with that name in lower case
    NATIVE: str

    def __init__(
            self,
            component: ProfiledComponent,
            driver: Driver,
            dtype: np.dtype,
            placement: dict[str, int],
            nlines: int = 0,
            motion: ComponentMotion | None = None,
            opacity_rows: Sequence[int] | None = None,
            **options: Any
    ):
        # The groups of the buffer: those of where it is, those of its
        # profile, those of the motion, if any, and those of its line
        # opacity, if any
        profile = component.profile()
        opacity = component.opacity_traits()
        super().__init__(
            driver, dtype,
            placement | _profile_sizes(profile)
            | (motion.sizes() if motion is not None else {})
            | (opacity.sizes() if opacity is not None else {}),
            nlines, opacity is not None)
        buffer = self._buffer
        native_profile = driver.native_class('LightProfile', dtype)(
            **{name: buffer.device(name) for name in _profile_sizes(profile)},
            rmax=component.rmax(),
            projected_table=profile.tabulates_projection())
        self._native = driver.native_class(self.NATIVE, dtype)(
            **{name: buffer.device(name) for name in placement},
            profile=native_profile, **options,
            **(motion.native(driver, dtype, buffer)
               if motion is not None else {}),
            **(native_traits(driver, dtype, opacity, buffer, opacity_rows)
               if opacity is not None else {}))
        self._component = component
        self._motion = motion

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
        # Without a depth axis, the z axis of the grid has size 1 and
        # step 0, see NativeGrid
        projected = grid['spat_step'][2] == 0
        self._write_params(params, projected, lines, state)
        moves = self._motion is not None
        self._evaluate_native(
            lambda *native: self._function('evaluate')(
                self._native, *native, projected=projected),
            grid, point, self.peaks(params, grid), outputs, out_extra,
            density_key, rdata_scale, image_scale,
            velocity=moves, dispersion=moves)

    def evaluate_polar_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            theta: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each polar trait of one kind ('vpt' or 'dpt') of its
        motion at points of the midplane, as it is evaluated: r the
        radius (arcsec) and theta the azimuth (degrees) that the traits
        take; the velocity traits give their speeds, each along its
        direction. A row for each trait, of the shape of the points
        (see _profiles.TraitsPlan).
        """
        return self._trait_values('ptraits_evaluate', params, kind, dict(
            zip(('r', 'theta'), np.broadcast_arrays(r, theta))))

    def evaluate_height_traits(
            self,
            params: ParamValues,
            kind: str,
            r: npt.ArrayLike,
            z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Evaluate each height trait of one kind ('vht' or 'dht') of its
        motion at the radii r and the heights z (arcsec), as it is
        evaluated. A row for each trait, of the shape of the points.
        """
        return self._trait_values('htraits_evaluate', params, kind, dict(
            zip(('r', 'z'), np.broadcast_arrays(r, z))))

    def _trait_values(
            self,
            function: str,
            params: ParamValues,
            kind: str,
            points: dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Evaluate the traits of one kind of its motion with a native
        function of traits at points
        (see _nodal.evaluate_native_traits).

        Raises
        ------
        ValueError
            If its stars do not move as traits give.
        """
        if not isinstance(self._motion, TraitsMotion):
            raise ValueError(
                f"the {self._component.noun} does not move as traits give")
        self._write_params(params, False, None, None)
        return evaluate_native_traits(
            self._driver, self._dtype, self._function(function),
            self._native, self._motion.nodal_traits(), kind, points)

    def _function(self, name: str) -> Callable[..., None]:
        """Return a native function of its native class."""
        return getattr(self._backend, f'{self.NATIVE.lower()}_{name}')

    @abc.abstractmethod
    def _write_placement(self, params: ParamValues) -> ParamValues:
        """
        Write the values of the groups that place it and of its shape
        into the host memory, and return those of its parameters, as its
        galaxy is seen (see Turn).
        """

    def _takes_projection(
            self, params: ParamValues, projected: bool
    ) -> bool:
        """
        Check whether its kernels take the terms of the projection of
        its profile (see _terms), at the values of its parameters: where
        it is evaluated as its projection (projected), by default.
        """
        return projected

    @abc.abstractmethod
    def _terms(self, params: ParamValues, projection: bool) -> np.ndarray:
        """
        Return the terms of its profile, or of its projection, as its
        kernels take them (see LightProfile.terms).
        """

    def _write_params(
            self,
            params: ParamValues,
            projected: bool,
            lines: np.ndarray | None,
            state: ComponentState | None
    ) -> None:
        """
        Write the parameter values into the host memory: those that
        place it (see _write_placement), the terms of the profile, or of
        its projection, their function and table (or its pieces), the
        values of the lines, if given, and those of the motion of its
        stars, if it evaluates it (with its state), and copy them to the
        device at once.
        """
        buffer = self._buffer
        projection = self._takes_projection(params, projected)
        params = self._write_placement(params)
        profile = self._component.profile()
        buffer.host('terms')[:] = self._terms(params, projection).ravel()
        buffer.host('function')[:] = profile.function(params)
        if profile.ntable() \
                and (not projection or profile.tabulates_projection()):
            table, table_range = profile.table(params, projection)
            buffer.host('table')[:] = table
            buffer.host('table_range')[:] = table_range
        if profile.ends():
            buffer.host('edge')[:] = profile.edge(params, projection)
        if profile.npieces():
            buffer.host('pieces')[:] = profile.pieces(params)
        self._write_lines(lines)
        if self._motion is not None:
            self._motion.write(buffer, params, state)
        if (opacity := self._component.opacity_traits()) is not None:
            opacity.fill(buffer, dict(params))
        buffer.copy_to_device()


def _profile_sizes(profile: LightProfile) -> dict[str, int]:
    """
    Return the number of values of each group of the buffer of a light
    profile (see the native LightProfileArgs), by name.
    """
    sizes = dict(terms=3 * profile.nterms(), function=2)
    if ntable := profile.ntable():
        sizes |= dict(table=ntable, table_range=3)
    if profile.ends():
        sizes |= dict(edge=1)
    if npieces := profile.npieces():
        sizes |= dict(pieces=6 * npieces)
    return sizes
