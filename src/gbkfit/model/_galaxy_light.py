"""
The light of a galaxy alone, on any grid (GalaxyLight).
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from gbkfit.cosmology import Cosmology
from gbkfit.driver import Driver
from gbkfit.grid import Grid
from gbkfit.params import ParamValues
from ._galaxy_stage import GalaxyStage
from ._grids import galaxy_grid
from .components.depth import DepthAxis
from .components.plan import SceneTarget
from .components.tracers import EmittedView
from .scenes import IMAGE_SPECTRAL_AXIS

if TYPE_CHECKING:
    from .galaxy import Galaxy


class GalaxyLight:
    """
    The light that the components of a galaxy emit, on the grids of the
    caller (see evaluate). The plans of the components evaluate it, as
    for an observation (see Component.plan), but without an instrument
    and without opacity.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    driver : Driver
        The driver that evaluates it.
    sky_origin : tuple of float, optional
        The RA and Dec (degrees) of the origin of the frame of its
        parameters, which its image traits need (see Galaxy.plan_stage).
    cosmology : Cosmology, optional
        The cosmology of its setup (see Galaxy.plan_stage).
    dtype : dtype_like, optional
        The floating type of the light.

    Raises
    ------
    ValueError
        If the stage of the galaxy cannot be planned
        (see Galaxy.plan_light).
    """

    def __init__(
            self,
            galaxy: Galaxy,
            driver: Driver,
            sky_origin: tuple[float, float] | None = None,
            cosmology: Cosmology | None = None,
            dtype: npt.DTypeLike = np.float32
    ):
        self._galaxy = galaxy
        self._components = galaxy.components()
        self._driver = driver
        self._dtype = np.dtype(dtype)
        self._stage = GalaxyStage(galaxy, driver, sky_origin, cosmology)
        target = SceneTarget(
            driver, None, IMAGE_SPECTRAL_AXIS, self._dtype, EmittedView(),
            None, None)
        self._plans = {
            i: component.plan(
                target, True, None, galaxy.redshift(), galaxy.turn())
            for i, component in enumerate(self._components)
            if component.light() is not None}

    def evaluate(
            self,
            params: ParamValues,
            grid: Grid,
            depth: DepthAxis | None = None,
            components: Sequence[int] | None = None
    ) -> np.ndarray:
        """
        Evaluate the light on a grid.

        Each voxel holds the light that it adds to its line of sight. A
        cube that holds the whole galaxy adds up to the image along its
        depth. The light of a smooth component is that on the line of
        sight through the centre of the pixel, or the mean of the pixel
        around a peak that is narrower than that (e.g. the centre of a
        bulge). Neither dust nor self-absorption dims the light.

        The light of a thin disk is in the voxel where the plane of the
        disk crosses the line of sight. A thin disk seen edge-on has no
        light on a grid with depth.

        Parameters
        ----------
        params : ParamValues
            The values of the parameters of the galaxy
            (see Galaxy.pdescs).
        grid : Grid
            The grid of the pixels on the sky (arcsec).
        depth : DepthAxis, optional
            The axis of the voxels along the line of sight. Without it,
            the light is an image.
        components : Sequence of int, optional
            The indices of the components to evaluate. By default, all
            the components that emit light.

        Returns
        -------
        np.ndarray
            The sum of the light of the components, of the shape
            (nz, ny, nx), or (ny, nx) without depth. The light of a
            component is that of its first line or band, in the unit of
            its parameters.

        Raises
        ------
        ValueError
            If a component emits no light (e.g. dust), or if a thick
            component is evaluated without depth.
        ModelEvaluationError
            If the galaxy cannot be evaluated at the values of its
            parameters (see GalaxyStage.evaluate).
        """
        indices = tuple(self._plans if components is None else components)
        self._check(indices, depth)
        native, voxels, _ = galaxy_grid(
            self._driver, self._dtype, grid, IMAGE_SPECTRAL_AXIS, depth)
        light = self._driver.mem_alloc_d(
            native['spat_size'][::-1], self._dtype)
        self._driver.mem_fill(light, 0)
        # The other states (e.g. the motions of the stars of a spheroid)
        # can take seconds
        states = self._stage.evaluate(params, components=[
            i for i in indices
            if self._components[i].light_takes_state()]).states
        for i in indices:
            self._plans[i].evaluate_emission(
                self._galaxy.seen_values(i, params), native,
                dict(bdata=light), None, states.get(i))
        cube = self._driver.mem_copy_d2h(light)
        return cube[0] if depth is None else cube[voxels]

    def _check(
            self, indices: Sequence[int], depth: DepthAxis | None
    ) -> None:
        """
        Check that the components emit light, and that there is a depth
        axis if one of them needs it.
        """
        for i in indices:
            component = self._components[i]
            label = component.label(i)
            if i not in self._plans:
                raise ValueError(f"{label}: it emits no light")
            if depth is None and component.needs_depth(False):
                raise ValueError(f"{label}: its light needs a depth axis")
