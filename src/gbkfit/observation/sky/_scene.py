"""
The scenes of an observation on the sky (see ObservationSky): the
components whose light it sees, of the galaxies it sees
(see SeenGalaxies), drawn in a scene for each of their planes
(make_scenes; see gbkfit.model.Scene), and their plans (plan_scenes).
The components decide how each scene is evaluated along the line of
sight (see Scene.evaluation): on the plane of the sky, on a depth axis
(see Depth), or by radiative transfer along it; the planes behind
lenses each on a grid of their own.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import astropy.units
import numpy as np

import gbkfit.units
from gbkfit.constants import C_MS
from gbkfit.driver import Driver
from gbkfit.grid import Grid, VelocityConvention
from gbkfit.lensing import (
    LensedPlane, LensedScene, SceneDrawing, SourceGrid, TracePlan)
from gbkfit.model import (
    AdditiveScenePlan, Component, DataUnit, DepthUnit, Galaxy, Reference,
    Scene, SceneEvaluation, ScenePlan, TransferScenePlan, View,
    check_data_unit)
from gbkfit.model.components.plan import DepthAxis
from gbkfit.params import ParamValues
from ..observation import SeenGalaxies, SeenPlane
from .depth import Depth


class SeenScenes(NamedTuple):
    """
    What an observation on the sky sees of the galaxies it sees
    (see make_scenes): the galaxies, the planes it draws, near to far
    (see SeenPlane), the scene of each, and the indices of the
    components of each galaxy whose light it sees.
    """
    seen: SeenGalaxies
    planes: tuple[SeenPlane, ...]
    scenes: tuple[Scene, ...]
    emitters: tuple[tuple[int, ...], ...]

    def lensed(self) -> bool:
        """
        Check whether a lens bends the light of a plane it draws: it
        then draws several.
        """
        return any(plane.traced is not None for plane in self.planes)

    def scene(self) -> Scene:
        """
        Return the one scene of an observation whose light no lens bends
        (see lensed): that of its one plane.

        Raises
        ------
        ValueError
            If a lens bends the light of a plane.
        """
        if self.lensed():
            raise ValueError(
                "the observation sees planes behind lenses, each a scene of "
                "its own")
        return self.scenes[0]

    def view(self) -> View:
        """Return what it sees of the light of the components."""
        return self.scenes[0].view()

    def data_unit(self) -> DataUnit | None:
        """
        Return the unit of its data, which the light of the components
        takes (None without data).
        """
        return self.scenes[0].data_unit()

    def components(self) -> list[tuple[int, int, Component]]:
        """
        Return the components whose light it sees, each with the index
        of its galaxy (among those it sees) and its own index.
        """
        return [
            (g, i, self.seen.galaxies[g].components()[i])
            for g, emitters in enumerate(self.emitters) for i in emitters]

    def orbit_emitters(self) -> tuple[tuple[int, int], ...]:
        """
        Return the components whose light it sees and whose stars move
        on orbits whose weights are solved (see Scene.orbit_emitters),
        each as the index of its galaxy (among those it sees) and its
        own index.
        """
        return tuple(
            (plane.galaxies[g], i)
            for plane, scene in zip(self.planes, self.scenes)
            for g, i in scene.orbit_emitters())


def make_scenes(
        seen: SeenGalaxies,
        view: View,
        data_unit: DataUnit | None = None
) -> SeenScenes:
    """
    Return the scenes of an observation of the galaxies it sees
    (see SeenScenes): a scene of the galaxies of each of their planes
    (see Scene and SeenPlane), of what it sees (see View: its tracer, on
    a spectral axis or in an image; see ObservationSky.view), and of the
    unit of its data, if any (see ObservationSky.data_unit). It sees the
    light of the components of each galaxy that the group chose for it
    (see SeenGalaxies), or of all those whose light its tracer traces
    (see Tracer.sees). The opacity of every component of the galaxies
    applies.

    It draws the planes whose galaxies emit what it sees, and those in
    front of them with opacity, which dims their light: every plane but
    the farthest has light from behind it (see Scene.behind).

    Raises
    ------
    ValueError
        If a chosen component does not emit what it sees, a component of
        what it sees would be seen only in part (see Tracer.sees), it
        sees nothing, its tracer cannot see what it sees
        (see Tracer.check; e.g. a line that none of the components it
        sees has), it sees a continuum with a unit of a galaxy whose
        redshift is not known (see _check_redshifts), it sees none of
        the light of galaxies behind a lens (nor of any behind them) and
        no other plane behind a lens, it sees several galaxies with
        opacity in a plane (which radiative transfer marches one after
        the other, see Scene.evaluation) that the order of the galaxies
        along the line of sight does not all place
        (see ObservationGroup: depth_order), or without data of light,
        it sees components of different units (its model is then in the
        unit of its components), or with data without a unit, a
        component whose light has one (see check_data_unit).
    """
    galaxies = seen.galaxies
    tracer = view.tracer
    kind = f"of the tracer {tracer.type()!r}"
    emitters = _select_emitters(seen, view, kind)
    if not any(emitters):
        # Why, if its tracer can say it: e.g. a line no component has
        tracer.check([
            component.light() for galaxy in galaxies
            for component in galaxy.components()
            if component.light() is not None])
        raise ValueError(
            f"the observation is {kind}; it sees none of the components")
    tracer.check([
        galaxy.components()[i].light()
        for galaxy, indices in zip(galaxies, emitters) for i in indices])
    _check_redshifts(galaxies, emitters, view)
    if data_unit is None:
        _check_one_unit(galaxies, emitters)
    # Here, before any plan: the copies of an observation with other
    # data, which can share its plan, are checked again,
    # see Observation.same_plan
    for galaxy, galaxy_emitters in zip(galaxies, emitters):
        for i in galaxy_emitters:
            component = galaxy.components()[i]
            try:
                check_data_unit(component.light().unit(), data_unit)
            except ValueError as e:
                raise ValueError(
                    f"component {_label(galaxy, i)}: {e}") from e
    # The planes drawn, far to near, each with whether one is behind it
    drawn = []
    for plane in reversed(seen.planes):
        behind = bool(drawn)
        if any(emitters[g] for g in plane.galaxies) or behind and any(
                galaxies[g].absorbers() for g in plane.galaxies):
            drawn.append((plane, behind))
    drawn_planes = [plane for plane, _ in drawn]
    left = [
        galaxies[g].name() for plane in seen.planes
        if plane not in drawn_planes for g in plane.galaxies]
    # The one scene of an image without planes behind lenses takes the
    # states of all the galaxies the observation sees
    if left and all(plane.traced is None for plane in drawn_planes):
        raise ValueError(
            f"the observation sees none of the light of the galaxies {left} "
            f"behind a lens, nor any behind them: leave them out of what it "
            f"sees (the option seen of its group)")
    scenes = []
    for plane, behind in reversed(drawn):
        plane_galaxies = [galaxies[g] for g in plane.galaxies]
        plane_emitters = [tuple(emitters[g]) for g in plane.galaxies]
        scene = Scene(
            plane_galaxies, [seen.mappings[g] for g in plane.galaxies],
            [seen.labels[g] for g in plane.galaxies], plane_emitters, view,
            plane.order, data_unit, behind,
            lensed=plane.traced is not None)
        if (len(plane_galaxies) > 1
                and scene.evaluation() is SceneEvaluation.TRANSFER):
            _check_order(plane_galaxies, plane.order)
        scenes.append(scene)
    return SeenScenes(
        seen, tuple(reversed(drawn_planes)), tuple(scenes),
        tuple(tuple(e) for e in emitters))


def check_scene(scene: Scene) -> None:
    """
    Check, without a driver, that a scene can be evaluated as it needs
    (see Scene.evaluation): by radiative transfer, the dust of all its
    galaxies in one set of cubes of opacity
    (see TransferScenePlan.check); otherwise each galaxy dimmed by its
    own dust (see AdditiveScenePlan.check).

    Raises
    ------
    ValueError
        If it cannot.
    """
    if scene.evaluation() is SceneEvaluation.TRANSFER:
        TransferScenePlan.check(scene)
    else:
        AdditiveScenePlan.check(scene)


def depth_axes(
        scene: Scene, depth: Depth, grid: Grid
) -> tuple[DepthAxis, ...]:
    """
    Return the depth axes on which a scene is evaluated on a grid, as it
    needs (see Scene.evaluation): none on the plane of the sky; one on a
    depth axis, for the largest of its galaxies (see Depth.axis); and by
    radiative transfer, one for each galaxy.

    Parameters
    ----------
    scene : Scene
        The scene.
    depth : Depth
        The depth axis of the observation.
    grid : Grid
        The grid of the image or of the spectral cube.

    Returns
    -------
    tuple of DepthAxis
        The axes.
    """
    spatial = grid.spatial()
    radii = scene.bounding_radii()
    match scene.evaluation():
        case SceneEvaluation.PLANE:
            return ()
        case SceneEvaluation.DEPTH:
            return (depth.axis(spatial, max(radii)),)
        case SceneEvaluation.TRANSFER:
            return tuple(depth.axis(spatial, radius) for radius in radii)


def plan_scene(
        scene: Scene,
        depth: Depth,
        axes: tuple[DepthAxis, ...],
        driver: Driver,
        grid: Grid,
        dtype: np.dtype,
        smoothing: float | None,
        reference: ParamValues | None = None
) -> ScenePlan:
    """
    Plan the evaluation of a scene as it needs (see Scene.evaluation),
    on its depth axes (see depth_axes), on a driver and dtype, on the
    grid of an image (no spectral axis) or a spectral cube, for an
    instrument that smooths the spectra of the model by the given
    dispersion (km/s; None for an image), against which the resolution
    of the light is checked, with the reference values of the
    parameters, if any (see ScenePlan):

    - on the plane of the sky, or on the depth axis of the scene: each
      galaxy adds its light to the image or the spectral cube, dimmed by
      its own opacity (see AdditiveScenePlan);
    - by radiative transfer, each galaxy on its depth axis
      (see TransferScenePlan), with the options slab and subchannels of
      the depth axis of the observation.

    Parameters
    ----------
    scene : Scene
        The scene.
    depth : Depth
        The depth axis of the observation.
    axes : tuple of DepthAxis
        The depth axes of the scene on the grid (see depth_axes).
    driver : Driver
        The driver of the evaluation.
    grid : Grid
        The grid of the image or of the spectral cube.
    dtype : np.dtype
        The floating type of the evaluation.
    smoothing : float or None
        The dispersion (km/s) by which the instrument smooths the
        spectra of the model; None for an image.
    reference : ParamValues, optional
        The reference values of the parameters of the group
        (see ParamSpace.reference).

    Returns
    -------
    ScenePlan
        The plan.
    """
    match scene.evaluation():
        case SceneEvaluation.PLANE:
            return AdditiveScenePlan(
                scene, driver, grid, None, dtype, smoothing, reference)
        case SceneEvaluation.DEPTH:
            return AdditiveScenePlan(
                scene, driver, grid, axes[0], dtype, smoothing, reference)
        case SceneEvaluation.TRANSFER:
            return TransferScenePlan(
                scene, driver, grid, list(axes), dtype, depth.slab(),
                depth.subchannels(), smoothing, reference)


def plan_scenes(
        scenes: SeenScenes,
        depth: Depth,
        source_grid: SourceGrid,
        driver: Driver,
        grid: Grid,
        dtype: np.dtype,
        smoothing: float | None,
        footprint: Callable[[], np.ndarray],
        reference: Reference | None
) -> SceneDrawing:
    """
    Plan the evaluation of the scenes of an observation (see SeenScenes)
    on the grid of an image (no spectral axis) or a spectral cube: its
    one scene as it needs (see plan_scene), or with planes behind
    lenses, each plane on a grid of its own (see SourceGrid), its light
    bent onto the grid through the lenses in front (see LensedScene and
    TracePlan); with the reference values of the parameters, if any,
    at which the components lay out what they keep for all evaluations
    (see LaidOut).

    Parameters
    ----------
    scenes : SeenScenes
        The scenes.
    depth : Depth
        The depth axis of the observation, for the scenes that need one.
    source_grid : SourceGrid
        How the grids of the planes behind lenses are laid out.
    driver : Driver
        The driver of the evaluation.
    grid : Grid
        The grid of the image or of the spectral cube.
    dtype : np.dtype
        The floating type of the evaluation.
    smoothing : float or None
        The dispersion (km/s) by which the instrument smooths the
        spectra of the model; None for an image.
    footprint : callable
        Return the pixels of the grid whose light can reach the data (a
        bool array of shape (ny, nx)), from which the rays through the
        lenses are traced; called with planes behind lenses only.
    reference : Reference, optional
        The values of the parameters at which the grids of the planes
        behind lenses are laid out (see ParamSpace.reference), and what
        the components keep for all evaluations, with the masses of
        galaxies there; required with planes behind lenses.

    Returns
    -------
    SceneDrawing
        The plan: a ScenePlan, or a LensedScenePlan.

    Raises
    ------
    ValueError
        If there are planes behind lenses and no reference values, the
        lenses have no deflection at their rays there (e.g. off a map),
        or dust in front of planes behind lenses has an extinction law
        that is not of the wavelengths at which the observation sees
        them.
    """
    values = None if reference is None else reference.values
    if not scenes.lensed():
        scene = scenes.scene()
        return plan_scene(
            scene, depth, depth_axes(scene, depth, grid), driver, grid,
            dtype, smoothing, values)
    if reference is None:
        raise ValueError(
            "an observation that sees planes behind lenses lays out their "
            "grids at reference values of the parameters (see "
            "ParamSpace.reference): plan its group with them (see "
            "ObservationGroup.plan)")
    _check_dust_behind(scenes, grid)
    seen = scenes.seen
    trace = TracePlan(
        seen.multiplane, seen.lens_mappings,
        [plane.traced for plane in scenes.planes if plane.traced is not None],
        grid, footprint(), seen.sky_origin, seen.shift.alignment,
        seen.shift.offsets[:2], reference, source_grid, driver, dtype)
    lensed = LensedScene([
        LensedPlane(scene, plane.galaxies, plane.traced)
        for plane, scene in zip(scenes.planes, scenes.scenes)])
    return lensed.plan(
        _PlanePlanner(depth, driver, dtype, smoothing, values), trace,
        driver, grid, dtype)


def _check_order(
        galaxies: Sequence[Galaxy], order: Sequence[DepthUnit] | None
) -> None:
    """
    Raise ValueError unless the order of the galaxies of a plane along
    the line of sight (in units, see ObservationGroup: depth_order)
    places every one of them: radiative transfer marches galaxies with
    opacity one after the other, front to back.
    """
    ordered = {g for unit in order or () for g in unit.galaxies}
    if missing := [
            galaxy.name() for g, galaxy in enumerate(galaxies)
            if g not in ordered]:
        raise ValueError(
            f"an observation of several galaxies with opacity marches them "
            f"by radiative transfer, one after the other, front to back: "
            f"the depth_order of the observation group must place the "
            f"galaxies {missing}")


def _label(galaxy: Galaxy, index: int) -> str:
    """Return the label of a component in messages."""
    name = galaxy.components()[index].name()
    label = repr(name) if name is not None else str(index)
    if galaxy.name() is None:
        return label
    return f"{label} of galaxy {galaxy.name()!r}"


def _select_emitters(
        seen: SeenGalaxies, view: View, kind: str
) -> list[list[int]]:
    """
    Return the indices of the components of each galaxy seen whose light
    is seen: those that the group chose (see SeenGalaxies), or all those
    whose light the tracer of the view traces (see Tracer.sees), in
    their order. kind describes the observation in messages.
    """
    def sees(galaxy: Galaxy, i: int) -> bool:
        cmp = galaxy.components()[i]
        if cmp.light() is None:
            return False
        try:
            return view.sees(cmp.light(), cmp.moves())
        except ValueError as e:
            raise ValueError(
                f"the observation is {kind}; component "
                f"{_label(galaxy, i)}: {e}") from e
    selected = []
    for galaxy, chosen in zip(seen.galaxies, seen.components):
        if chosen is None:
            selected.append([
                i for i in range(len(galaxy.components()))
                if sees(galaxy, i)])
            continue
        for i in chosen:
            if not sees(galaxy, i):
                raise ValueError(
                    f"the group chose component {_label(galaxy, i)} for "
                    f"the observation, which is {kind}: it does not see it")
        selected.append(list(chosen))
    return selected


def _check_redshifts(
        galaxies: Sequence[Galaxy],
        emitters: Sequence[Sequence[int]],
        view: View
) -> None:
    """
    Raise ValueError if the tracer of the view needs the redshift of
    the galaxy of a component whose light has a unit (see
    Tracer.needs_redshift), and neither the galaxy gives its redshift
    nor the component has a systemic velocity: the redshift is then not
    known.
    """
    if not view.tracer.needs_redshift():
        return
    for galaxy, indices in zip(galaxies, emitters):
        if galaxy.redshift_given():
            continue
        for i in indices:
            component = galaxy.components()[i]
            if (component.light().unit() is not None
                    and component.frame_params().vsys is None):
                raise ValueError(
                    f"the light of component {_label(galaxy, i)} is in a "
                    f"unit, as the galaxy emits it, which the observation "
                    f"sees dimmed by its redshift: give the galaxy its "
                    f"redshift (the option redshift; 0 for none)")


def _check_one_unit(
        galaxies: Sequence[Galaxy], emitters: Sequence[Sequence[int]]
) -> None:
    """
    Raise ValueError if the emitters of the galaxies (by index) have
    light of different units: without data of light (no data, or e.g.
    only velocity moments), the model of an observation is in the unit
    of the components it sees (and of none, if they have none).
    """
    units = {
        gbkfit.units.format_unit(unit): _label(galaxy, i)
        for galaxy, indices in zip(galaxies, emitters) for i in indices
        if (unit := galaxy.components()[i].light().unit()) is not None}
    if len(units) > 1:
        raise ValueError(
            f"without data of light (no data, or only velocity moments), "
            f"the model of an observation is in the unit of the components "
            f"it sees, which have several: "
            f"{', '.join(f'{u!r} ({c})' for u, c in units.items())}; give "
            f"the observation data of light in a unit, or see these "
            f"components in separate observations")


class _PlanePlanner:
    """
    How an observation plans the scene of each plane of a lensed scene
    on its grid (see ScenePlanner): on the depth axes of the observation
    (see depth_axes and plan_scene), with the sub-channels the plane
    takes, if given (one for a plane drawn on the sub-channels of one
    with line opacity), and the reference values of the parameters.
    """

    def __init__(
            self,
            depth: Depth,
            driver: Driver,
            dtype: np.dtype,
            smoothing: float | None,
            reference: ParamValues | None
    ):
        self._depth = depth
        self._driver = driver
        self._dtype = dtype
        self._smoothing = smoothing
        self._reference = reference

    def depth_axes(self, scene: Scene, grid: Grid) -> tuple[DepthAxis, ...]:
        """
        Return the depth axes of a scene on a grid (see depth_axes).
        """
        return depth_axes(scene, self._depth, grid)

    def plan(
            self,
            scene: Scene,
            grid: Grid,
            axes: tuple[DepthAxis, ...],
            subchannels: int | None
    ) -> ScenePlan:
        """
        Plan a scene on a grid, on its depth axes there, with the given
        sub-channels, if any (see plan_scene).
        """
        depth = self._depth
        if subchannels is not None:
            depth = Depth(
                depth.extent(), depth.step(), depth.slab(), subchannels)
        return plan_scene(
            scene, depth, axes, self._driver, grid, self._dtype,
            self._smoothing, self._reference)


def _check_dust_behind(scenes: SeenScenes, grid: Grid) -> None:
    """
    Raise ValueError if the extinction law of the dust of a galaxy that
    dims light from behind it (see Scene.behind) is not of the
    wavelengths at which an observation of the scenes sees that light,
    on the grid of an image (of the band of its view) or of a spectral
    cube (of its channels, of an axis of a rest): as far as the redshift
    of the galaxy tells, at its rest. Extinction laws are not
    extrapolated: the error says to leave the galaxy out of the
    observation (e.g. the lens galaxy of a joint fit of an observation
    in the optical and one at mm wavelengths, at which its dust and its
    light are negligible).
    """
    observed = _observed_wavelengths(grid, scenes.view())
    if observed is None:
        return
    seen = scenes.seen
    for plane, scene in zip(scenes.planes, scenes.scenes):
        if not scene.behind():
            continue
        for g in plane.galaxies:
            galaxy = seen.galaxies[g]
            rest = observed / (1 + galaxy.redshift())
            for i in galaxy.absorbers():
                law = galaxy.components()[i].opacity().law()
                if law is None:
                    continue
                low, high = law.range()
                if rest.min() < low or rest.max() > high:
                    raise ValueError(
                        f"the dust of galaxy {seen.labels[g]!r} dims the "
                        f"light from behind it (of the planes behind lenses), "
                        f"which the observation sees from {rest.min():.4g} to "
                        f"{rest.max():.4g} um at the rest of the galaxy; its "
                        f"extinction law ({law.type()!r}) is of {low:.4g} to "
                        f"{high:.4g} um: leave the galaxy out of the galaxies "
                        f"of the observation (e.g. at mm wavelengths, where "
                        f"its dust and its light are negligible), or give "
                        f"its dust a law of those wavelengths")


def _observed_wavelengths(grid: Grid, view: View) -> np.ndarray | None:
    """
    Return the wavelengths (um, in vacuum) at which an observation sees
    light on the grid of an image (that of the band of its view) or of a
    spectral cube (the edges of its channels); None if they are not
    known (a band, or a spectral axis, without them).
    """
    if grid.spectral_axis is None:
        return None if view.band() is None else np.array(
            [view.band().wavelength().to_value(astropy.units.um)])
    axis = grid.spectral_axis
    convention = VelocityConvention.of(grid.coords.spectral)
    if convention.rest() is None:
        return None
    edges = grid.edges(axis)
    return C_MS / convention.frequency(edges) * 1e6
