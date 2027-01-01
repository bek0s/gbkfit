"""
The evaluation of a galaxy on the grid of an observation (GalaxyPlan).
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from gbkfit.driver import DeviceArray
from gbkfit.params import ParamValues
from ._component_plans import ComponentPlans
from ._grids import galaxy_grid
from ._transfer import LineResolution
from .components.depth import DepthAxis
from .components.plan import (
    PIXEL_CENTRES, OpacityCubes, PixelPoint, SceneTarget)
from .components.stage import ComponentState
from .extras import Extras

if TYPE_CHECKING:
    from .galaxy import Galaxy


class GalaxyPlan:
    """
    The evaluation of a galaxy on the grid of an observation, the
    additive counterpart of a march of radiative transfer
    (see TransferPlan): of its components (see ComponentPlans), in two
    stages: the optical depth of the absorbers in each voxel, then the
    light of the emitters, dimmed by the optical depth from the viewer
    to each voxel.

    The parameters are those of ComponentPlans; the target gives the
    spectral smoothing of the instrument (km/s;
    see ComponentPlans.light_resolution; None for an image).
    """

    def __init__(
            self,
            galaxy: Galaxy,
            target: SceneTarget,
            emitters: Sequence[int],
            cubes: OpacityCubes,
            depth: DepthAxis | None
    ):
        plans = ComponentPlans(galaxy, target, depth, emitters, cubes)
        self._plans = plans
        self._grid = galaxy_grid(
            target.driver, target.dtype, target.spatial, target.spectral,
            depth)
        self._smoothing = target.smoothing
        # The cubes of opacity, and the kernels that accumulate them
        self._odata = None
        self._transfer: Any = None
        if plans.ncubes:
            self._odata = target.driver.mem_alloc_d(
                (plans.ncubes,) + self._grid.native['spat_size'][::-1],
                target.dtype)
            self._transfer = target.driver.native_class(
                'Transfer', target.dtype)()

    def evaluate(
            self,
            params: ParamValues,
            states: dict[int, ComponentState],
            outputs: dict[str, DeviceArray | None],
            points: Sequence[PixelPoint],
            out_extra: Extras | None
    ) -> LineResolution | None:
        """
        Add the light of the emitters to the output array: its mean over
        the given points of each pixel, with the opacity at each point.
        Without opacity, an emitter that does not sample its light at
        points (see ComponentPlan.samples_points) is evaluated once for
        all of them.

        The extra outputs of each component have its label as the id
        'component' (see Component.label), and their totals over several
        components none (see ComponentPlans.add_extras): here of the
        light of several emitters, and with opacity of their dimmed
        light. With extra outputs, a warning says where zmax shapes a
        disk (see ComponentPlans.warn_light).

        Parameters
        ----------
        params : ParamValues
            The values of the parameters of the galaxy.
        states : dict of int to ComponentState
            What the galaxy gives each component, by index
            (see GalaxyStage.evaluate).
        outputs : dict of str to DeviceArray or None
            The output arrays: the 'image' or the 'scube'.
        points : Sequence of PixelPoint
            The points of each pixel.
        out_extra : Extras, optional
            Where the extra outputs go, with one point; None for none.

        Returns
        -------
        LineResolution or None
            With extra outputs, how finely it resolves the lines (their
            light only, see LineResolution); None otherwise.
        """
        plans = self._plans
        driver = plans.driver
        dtype = plans.dtype
        grid = self._grid.native
        shape = grid['spat_size'][::-1]
        odata = self._odata
        extras = {} if out_extra is not None else None
        bdata = None
        obdata = None
        if out_extra is not None and len(plans.emitters) > 1:
            bdata = driver.mem_alloc_d(shape, dtype)
            driver.mem_fill(bdata, 0)
            # Without opacity, the dimmed light is the light
            if odata is not None:
                obdata = driver.mem_alloc_d(shape, dtype)
                driver.mem_fill(obdata, 0)
        values = plans.params(params)
        if out_extra is not None:
            plans.warn_light(values, states)

        outputs = outputs | dict(bdata=bdata, odata=odata, obdata=obdata)

        def emit(i: int, point: PixelPoint) -> None:
            extra = {} if extras is not None else None
            plans.plans[i].evaluate_emission(
                values[i], grid, outputs, extra, states.get(i), point)
            if extras is not None:
                extras.setdefault(i, {}).update(extra)

        if odata is None:
            for i in plans.emitters:
                samples = plans.plans[i].samples_points()
                for point in points if samples else PIXEL_CENTRES:
                    emit(i, point)
        else:
            for point in points:
                # The absorbers write the optical depth of each voxel,
                # which then becomes the optical depth from the viewer
                # to the far side of each voxel, which the emitters read
                driver.mem_fill(odata, 0)
                plans.evaluate_opacity(
                    values, states, grid, point, odata, extras)
                for cube in odata:
                    self._transfer.opacity_accumulate(
                        spat_size=grid['spat_size'], opacity=cube)
                for i in plans.emitters:
                    emit(i, point)

        if out_extra is None:
            return None
        extras = {
            i: self._grid.on_voxels(extra) for i, extra in extras.items()}
        plans.add_extras(out_extra, extras, self._grid.on_voxels({
            name: driver.mem_copy_d2h(total)
            for name, total in dict(bdata=bdata, obdata=obdata).items()
            if total is not None}), self._grid.zero)
        light = 0.0 if self._smoothing is None \
            else plans.light_resolution(values, extras, self._smoothing)
        return LineResolution(0.0, 0.0, light)
