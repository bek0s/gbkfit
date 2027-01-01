"""
The maps of a galaxy: its light, velocity and dispersion, for each
component and for the whole galaxy. They come from ideal observations
(see ideal).
"""

from collections.abc import Mapping
from functools import partial
from typing import Literal, NamedTuple

import numpy as np
from pydantic import Field

from gbkfit.model import Extras, Galaxy
from gbkfit.model.extras import Extra
from gbkfit_server.arrays import Arrays
from gbkfit_server.model import Model, Point, Unit
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.scene.axes import KMS
from gbkfit_server.scene.placement import systemic_velocity
from gbkfit_server.workspace.subjects import GalaxyModel, GalaxyView

from .extra import LIGHT, ExtraOutput, extra_unit, outputs_of
from .field import field_width, galaxy_centre, load_galaxy, values_of
from .ideal import NoLight, draw_galaxy
from .projection import project


__all__ = [
    'GalaxyMap',
    'GalaxyMaps',
    'GalaxyMapsRequest',
    'MapOf',
    'component_maps',
    'maps_task'
]


type GalaxyQuantity = Literal[
    'surface_brightness', 'velocity', 'velocity_x', 'velocity_y',
    'dispersion']

# The names of the extra outputs that have each quantity of a component
# (see Extras). If there are several names, the first one that the
# component has is used. The velocity is along the line of sight, and
# velocity_x and velocity_y are in the plane of the sky.
_MAPS: Mapping[GalaxyQuantity, tuple[str, ...]] = {
    'surface_brightness': LIGHT,
    'velocity': ('vdata',),
    'velocity_x': ('vxdata',),
    'velocity_y': ('vydata',),
    'dispersion': ('ddata',)}


class GalaxyMapsRequest(GalaxyModel):
    """A request for the maps of a galaxy."""
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The number of pixels along each side."""
    field_width: float | None = Field(None, gt=0)
    """
    The width of the field, in arcsec. If it is null, the field is a
    little wider than the galaxy.
    """
    centre: Point | None = None
    """
    The centre of the field on the sky, in arcsec. If it is null, it is
    the centre of the galaxy.
    """


class GalaxyMap(Model):
    """
    A map of a galaxy. Velocities and dispersions are NaN where there is
    no light.
    """
    component: str | None
    """null if the map is of the whole galaxy."""
    quantity: GalaxyQuantity
    array: str
    """The name of the array (ny, nx) with the values."""
    unit: Unit


class GalaxyMaps(Arrays):
    """The maps of a galaxy."""
    maps: tuple[GalaxyMap, ...]
    """Empty if the galaxy emits no light."""
    size: int
    """The number of pixels along each side."""
    pixel_scale: float
    """The size of the pixels, in arcsec."""
    centre: Point
    """The centre of the field on the sky, in arcsec."""
    systemic_velocity: float | None
    """In km/s. null if the galaxy has none."""
    extras: tuple[ExtraOutput, ...]
    """The other outputs of the galaxy (see `/renders/galaxy-extra`)."""


class MapOf(NamedTuple):
    """The component and the quantity of a map (see GalaxyMap)."""
    component: str | None
    quantity: GalaxyQuantity

    @property
    def array(self) -> str:
        """The name of the array of the map."""
        return self.quantity if self.component is None \
            else f'{self.component}/{self.quantity}'


def maps_task(
        asked: GalaxyMapsRequest
) -> RenderTask[tuple[GalaxyMaps, dict[str, np.ndarray]]]:
    """Return the task that draws the maps of a galaxy."""
    return RenderTask(
        f"{asked.full_title}, {asked.view}", partial(_draw_maps, asked=asked))


def _draw_maps(
        context: RenderContext, asked: GalaxyMapsRequest
) -> tuple[GalaxyMaps, dict[str, np.ndarray]]:
    """Draw the maps of a galaxy."""
    try:
        drawn = draw_galaxy(
            context, asked, asked.view, asked.size, _draw_strip,
            asked.field_width, asked.centre)
    except NoLight:
        return _unlit(context, asked), {}
    # All strips have the same maps, units and extra outputs
    units, extras = drawn.strips[0].units, drawn.strips[0].extras
    maps = {
        of: np.concatenate([strip.maps[of] for strip in drawn.strips])
        for of in drawn.strips[0].maps}
    return GalaxyMaps(
        maps=tuple(
            GalaxyMap(
                component=of.component, quantity=of.quantity,
                array=of.array, unit=units[of.component]
                if of.quantity == 'surface_brightness' else KMS)
            for of in maps),
        size=asked.size, pixel_scale=drawn.step, centre=drawn.centre,
        systemic_velocity=systemic_velocity(drawn.galaxy, drawn.values),
        extras=extras
    ), {of.array: values for of, values in maps.items()}


class _DrawnStrip(NamedTuple):
    """
    What is drawn of a strip of the field: its maps (see
    component_maps), the units of the light (see _light_units), and its
    extra outputs.
    """
    maps: dict[MapOf, np.ndarray]
    units: dict[str | None, Unit]
    extras: tuple[ExtraOutput, ...]


def _draw_strip(galaxy: Galaxy, extras: Extras) -> _DrawnStrip:
    """Draw a strip of the field from its extra outputs."""
    return _DrawnStrip(
        component_maps(galaxy, extras), _light_units(galaxy, extras),
        outputs_of(extras))


def _unlit(context: RenderContext, asked: GalaxyMapsRequest) -> GalaxyMaps:
    """Return the answer for a galaxy without light, with no maps."""
    galaxy, radius = load_galaxy(context, asked.project, asked.content)
    values, _ = values_of(context, asked, galaxy)
    return GalaxyMaps(
        maps=(), size=asked.size,
        pixel_scale=(asked.field_width or field_width(radius)) / asked.size,
        centre=asked.centre or galaxy_centre(galaxy, values),
        systemic_velocity=systemic_velocity(galaxy, values), extras=())


def component_maps(
        galaxy: Galaxy, extras: Extras) -> dict[MapOf, np.ndarray]:
    """
    Return the maps of the components of a galaxy and of the whole
    galaxy, from the extra outputs of its ideal observations.

    The light of the whole galaxy is the sum over the components, dimmed
    by the dust of the galaxy. Its velocity and dispersion are means
    over the components that have a velocity, weighted by their light.
    Velocities and dispersions are NaN where there is no light.
    """
    maps: dict[MapOf, np.ndarray] = {}
    sums: dict[GalaxyQuantity, np.ndarray] = {}
    weights = None
    total = None
    for i, component in enumerate(galaxy.components()):
        # The extras name a component by its label
        name = component.label(i)
        found: dict[GalaxyQuantity, np.ndarray] = {
            quantity: np.asarray(extra.value.data)
            for quantity in _MAPS
            if (extra := _found(extras, quantity, name)) is not None}
        light = found.pop('surface_brightness', None)
        if light is None:
            continue
        own: dict[GalaxyQuantity, np.ndarray]
        if light.ndim == 3:
            light, own = project(light, found)
        else:
            light = light.astype(float)
            own = {
                quantity: value.astype(float)
                for quantity, value in found.items()}
        total = light if total is None else total + light
        maps[MapOf(name, 'surface_brightness')] = light
        weight = np.abs(light)
        for quantity, value in own.items():
            maps[MapOf(name, quantity)] = np.where(weight > 0, value, np.nan)
        if 'velocity' in own:
            weights = weight if weights is None else weights + weight
            for quantity, value in own.items():
                weighted = np.nan_to_num(value) * weight
                sums[quantity] = weighted if quantity not in sums \
                    else sums[quantity] + weighted
    if total is not None:
        maps[MapOf(None, 'surface_brightness')] = total
    if weights is not None:
        dark = ~(weights > 0)
        for quantity, value in sums.items():
            maps[MapOf(None, quantity)] = np.where(
                dark, np.nan, value / np.where(dark, 1, weights))
    return maps


def _light_units(galaxy: Galaxy, extras: Extras) -> dict[str | None, Unit]:
    """
    Return the unit of the light of each component of a galaxy, by the
    label of the component. The key None has the unit for the whole
    galaxy. This unit is None if the components have different units.
    """
    units: dict[str | None, Unit] = {
        name: extra_unit(found.value)
        for name in (
            component.label(i)
            for i, component in enumerate(galaxy.components()))
        if (found := _found(extras, 'surface_brightness', name)) is not None}
    several = set(units.values())
    return units | {None: several.pop() if len(several) == 1 else None}


def _found(
        extras: Extras, quantity: GalaxyQuantity, component: str
) -> Extra | None:
    """
    Return the extra output with a quantity of a component, which is
    given by its label. Return None if there is no such output.
    """
    return next((
        extra for name in _MAPS[quantity] for extra in extras
        if extra.name == name and extra.ids.get('component') == component),
        None)
