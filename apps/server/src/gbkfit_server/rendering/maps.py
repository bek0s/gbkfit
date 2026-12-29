"""
The maps of a galaxy, to see it as it is built: its light, velocity and
dispersion, of each component and of all, through an ideal observation
(see ideal).
"""

from collections.abc import Mapping
from typing import Literal, NamedTuple

import numpy as np
from pydantic import Field

from gbkfit.model import Extras, Galaxy
from gbkfit.model.extras import Extra
from gbkfit_server.arrays import Arrays
from gbkfit_server.describe.parameters import param_values
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Point, Unit
from gbkfit_server.scene.axes import KMS
from gbkfit_server.scene.placement import systemic_velocity
from gbkfit_server.workspace.subjects import GalaxyModel, GalaxyView

from .context import RenderContext
from .extra import ExtraOutput, extra_unit, outputs_of
from .field import field_width, galaxy_centre, load_galaxy
from .ideal import NoLight, evaluate_galaxy


__all__ = [
    'GalaxyMap',
    'GalaxyMaps',
    'GalaxyMapsRequest',
    'MapOf',
    'component_maps',
    'draw_maps'
]


type GalaxyQuantity = Literal[
    'surface_brightness', 'velocity', 'velocity_x', 'velocity_y',
    'dispersion']

# The maps of each component, by the names of the extra outputs of its
# plan (see Extras; the first of them it has): its light, after the
# opacity that dims it, if any, its velocity on the line of sight and in
# the plane of the sky (x, y), and its dispersion
_MAPS: Mapping[GalaxyQuantity, tuple[str, ...]] = {
    'surface_brightness': ('obdata', 'bdata'),
    'velocity': ('vdata',),
    'velocity_x': ('vxdata',),
    'velocity_y': ('vydata',),
    'dispersion': ('ddata',)}


class GalaxyMapsRequest(GalaxyModel):
    """A galaxy whose maps to draw."""
    view: GalaxyView = 'sky'
    size: int = Field(160, ge=16, le=512)
    """The pixels across."""
    field_width: float | None = Field(None, gt=0)
    """arcsec; null: as wide as the galaxy."""
    centre: Point | None = None
    """That of the field, arcsec; null: that of the galaxy."""


class GalaxyMap(Model):
    """A map of a galaxy; NaN where there is no light."""
    component: str | None
    """null: all of them together."""
    quantity: GalaxyQuantity
    array: str
    """Its name among the arrays; (ny, nx)."""
    unit: Unit


class GalaxyMaps(Arrays):
    """The maps of a galaxy; none, of one that emits no light."""
    maps: tuple[GalaxyMap, ...]
    size: int
    """The pixels across."""
    pixel_scale: float
    """arcsec"""
    centre: Point
    """That of the maps, arcsec."""
    systemic_velocity: float | None
    """km/s; null: it has none."""
    extras: tuple[ExtraOutput, ...]
    """What else its evaluation gives (see `/renders/galaxy-extra`)."""


class MapOf(NamedTuple):
    """What a map is of (see GalaxyMap)."""
    component: str | None
    quantity: GalaxyQuantity

    @property
    def array(self) -> str:
        """Its name among the arrays."""
        return self.quantity if self.component is None \
            else f'{self.component}/{self.quantity}'


def draw_maps(
        context: RenderContext, asked: GalaxyMapsRequest
) -> tuple[GalaxyMaps, dict[str, np.ndarray]]:
    """Draw the maps of a galaxy."""
    try:
        seen = evaluate_galaxy(
            context, asked, asked.view, asked.size, asked.field_width,
            asked.centre)
    except NoLight:
        return _unlit(context, asked), {}
    maps = component_maps(seen.galaxy, seen.extras)
    units = _light_units(seen.galaxy, seen.extras)
    return GalaxyMaps(
        maps=tuple(
            GalaxyMap(
                component=of.component, quantity=of.quantity,
                array=of.array, unit=units[of.component]
                if of.quantity == 'surface_brightness' else KMS)
            for of in maps),
        size=asked.size, pixel_scale=seen.step, centre=seen.centre,
        systemic_velocity=systemic_velocity(seen.galaxy, seen.values),
        extras=outputs_of(seen.extras)
    ), {of.array: values for of, values in maps.items()}


def _unlit(context: RenderContext, asked: GalaxyMapsRequest) -> GalaxyMaps:
    """Return what is said of the maps of a galaxy without light."""
    galaxy, radius = load_galaxy(context, asked.project, asked.content)
    with input_errors():
        values = param_values(galaxy, asked.values)
    return GalaxyMaps(
        maps=(), size=asked.size,
        pixel_scale=(asked.field_width or field_width(radius)) / asked.size,
        centre=asked.centre or galaxy_centre(galaxy, values),
        systemic_velocity=systemic_velocity(galaxy, values), extras=())


def component_maps(
        galaxy: Galaxy, extras: Extras) -> dict[MapOf, np.ndarray]:
    """
    Return the maps of the components of a galaxy from the extra outputs
    of its ideal observations, and those of all of them: their total
    light, as its dust dims it, and their velocities and dispersion
    weighted by the light of those that have them; NaN where there is no
    light.
    """
    maps: dict[MapOf, np.ndarray] = {}
    sums: dict[GalaxyQuantity, np.ndarray] = {}
    weights = None
    total = None
    for i, component in enumerate(galaxy.components()):
        # The label of the component in the extras
        name = component.label(i)
        found: dict[GalaxyQuantity, np.ndarray] = {
            quantity: np.asarray(extra.value.data)
            for quantity in _MAPS
            if (extra := _found(extras, quantity, name)) is not None}
        if 'surface_brightness' not in found:
            continue
        own: dict[GalaxyQuantity, np.ndarray]
        if found['surface_brightness'].ndim == 3:
            own = _projected(found)
        else:
            own = {
                quantity: value.astype(float)
                for quantity, value in found.items()}
        light = own['surface_brightness']
        total = light if total is None else total + light
        dark = ~(np.abs(light) > 0)
        for quantity, value in own.items():
            maps[MapOf(name, quantity)] = value \
                if quantity == 'surface_brightness' \
                else np.where(dark, np.nan, value)
        if 'velocity' in own:
            weight = np.abs(light)
            weights = weight if weights is None else weights + weight
            for quantity, value in own.items():
                if quantity == 'surface_brightness':
                    continue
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
    Return the unit of the light of each component of a galaxy, by its
    label, and by None that of all of them: None, if they have several.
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
    Return the extra output that is the map of a quantity of a
    component, by its label; None if it has none.
    """
    return next((
        extra for name in _MAPS[quantity] for extra in extras
        if extra.name == name and extra.ids.get('component') == component),
        None)


def _projected(
        cubes: Mapping[GalaxyQuantity, np.ndarray]
) -> dict[GalaxyQuantity, np.ndarray]:
    """
    Return the maps of a component on a 3d grid (z, y, x), projected
    along the line of sight: the sum of its light, and the means of the
    rest, weighted by the light of each voxel; NaN where there is none.
    A plane at a time: copies of whole cubes in double precision, which
    the sums need, take longer than the evaluation.
    """
    lights = cubes['surface_brightness']
    shape = lights.shape[1:]
    brightness, weights = np.zeros(shape), np.zeros(shape)
    sums: dict[GalaxyQuantity, np.ndarray] = {
        quantity: np.zeros(shape)
        for quantity in cubes if quantity != 'surface_brightness'}
    for z, light in enumerate(lights):
        weight = np.abs(light.astype(float))
        brightness += light
        weights += weight
        for quantity in sums:
            sums[quantity] += \
                np.nan_to_num(cubes[quantity][z].astype(float)) * weight
    dark = ~(weights > 0)
    maps: dict[GalaxyQuantity, np.ndarray] = {
        'surface_brightness': brightness}
    for quantity, total in sums.items():
        maps[quantity] = np.where(
            dark, np.nan, total / np.where(dark, 1, weights))
    return maps
