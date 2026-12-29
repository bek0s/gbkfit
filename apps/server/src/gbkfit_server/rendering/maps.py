"""
The maps of a galaxy, to see it as it is built: its light, velocity and
dispersion, of each component and of all, through an ideal observation
(see ideal), with its curves (see curves).
"""

import dataclasses
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel

from gbkfit.model import Extras, Galaxy
from gbkfit_server.describe.parameters import param_values
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, Point, Series
from gbkfit_server.processes.arrays import Arrays
from gbkfit_server.scene.placement import systemic_velocity

from .context import RenderContext
from .curves import MassScale, MassScaleInfo, curves_of, mass_scales_of
from .extra import extra_unit, extra_values
from .field import galaxy_centre, load_galaxy
from .ideal import NoLight, evaluate_galaxy
from .request import galaxy_title


__all__ = [
    'ExtraOutputInfo',
    'GalaxyRender',
    'GalaxyRenderInfo',
    'GalaxyRenderRequest',
    'component_maps'
]


# The maps of each component, by the names of the extra outputs of its
# plan (see Extras; the first of them it has): its light, after the
# opacity that dims it, if any, its velocity on the line of sight and in
# the plane of the sky (x, y), and its dispersion
_MAPS = dict(
    light=('obdata', 'bdata'),
    velocity=('vdata',),
    vx=('vxdata',),
    vy=('vydata',),
    dispersion=('ddata',))


class ExtraOutputInfo(Model):
    """An extra output of the evaluation of a galaxy, to ask for."""
    name: str
    ids: dict[str, str]
    title: str
    description: str
    unit: str
    ndim: int
    """The number of its dimensions."""


class GalaxyRenderInfo(Arrays):
    """
    A galaxy rendered: its maps by their names (ny, nx), and its curves
    (see GalaxyRender).
    """
    step: float
    """The size of the pixels; arcsec."""
    size: int
    """The pixels across."""
    centre: Point
    """That of the maps on the sky; arcsec."""
    vsys: float | None
    """The systemic velocity; km/s, null without one."""
    curves: dict[str, Series]
    problems: tuple[str, ...]
    """Those of the curves that could not be drawn."""
    extras: tuple[ExtraOutputInfo, ...]
    masses: tuple[MassScaleInfo, ...]


@dataclasses.dataclass
class GalaxyRender:
    """
    A galaxy rendered: the size of its pixels (arcsec) and their number
    across, the centre of its maps on the sky (x, y; arcsec, as the
    model measures positions), its systemic velocity (km/s; None without
    one), its maps by name (ny, nx; 'light',
    'velocity', 'vx', 'vy' and 'dispersion' of all its components, and
    '{component}/{map}' of each that has the map, by its name, or its
    position if it has none, e.g. 'component0/light'; NaN where there is
    no light; none, of a galaxy that emits no light), and its curves by
    name ('radius', arcsec, and the functions of radii of the galaxy at
    them, e.g. 'rotation_gas' and 'vcirc_halo'; see GalaxyFunctions; and
    of each disk its speeds along each direction it has traits along,
    'speed_gas:rad', and its dispersion along each direction if it is
    not isotropic, 'dispersion_gas:tan'), with the problems of the
    curves that could not be drawn; the extra outputs of the evaluation
    (see gbkfit.model.Extras: of each, its name, ids, title,
    description, unit and number of dimensions; see GalaxyExtraRequest);
    and the scales of the components of its mass.
    """
    step: float
    size: int
    centre: tuple[float, float]
    vsys: float | None
    maps: dict[str, np.ndarray]
    curves: dict[str, list[float | None]]
    problems: list[str]
    extras: list[dict[str, Any]]
    masses: list[MassScale]


class GalaxyRenderRequest(BaseModel):
    """
    A galaxy to render (see Renders.galaxy): the project of its piece,
    its options (its files relative to the project), the values of its
    parameters (numbers, or lists of them for vectors; the defaults for
    those not given), how it is seen ('sky', 'face-on' or 'edge-on'),
    the pixels across, and the width and the centre of its field
    (arcsec; x and y as the model measures them), if given (by default,
    about the galaxy, and as wide as it); and what it is, for the
    pages that show the renders that run long (e.g. the name of its
    piece).
    """
    project: str
    galaxy: dict[str, Any]
    properties: dict[str, Any] = {}
    view: Literal['sky', 'face-on', 'edge-on'] = 'sky'
    size: int = 160
    field: float | None = None
    centre: tuple[float, float] | None = None
    label: str | None = None

    kind: ClassVar[str] = 'galaxy'

    @property
    def title(self) -> str:
        return f"{galaxy_title(self.label)}, {self.view}"

    def render(self, context: RenderContext) -> GalaxyRender:
        """
        Render the maps and the curves of the galaxy; of one that emits
        no light (e.g. of mass alone), its curves.
        """
        try:
            seen = evaluate_galaxy(
                context, self.project, self.galaxy, self.properties,
                self.view, self.size, self.field, self.centre)
        except NoLight:
            return self._unlit(context)
        maps = component_maps(seen.galaxy, seen.extras)
        context.tell('drawing the curves')
        curves, problems = curves_of(seen.galaxy, seen.values, seen.radius)
        listed = [
            dict(name=x.name, ids=x.ids, title=x.title,
                 description=x.description, unit=extra_unit(x.value),
                 ndim=values.ndim)
            for x in seen.extras
            if (values := extra_values(x.value)) is not None]
        return GalaxyRender(
            seen.step, self.size, seen.centre,
            systemic_velocity(seen.galaxy, seen.values),
            maps, curves, problems, listed,
            mass_scales_of(seen.galaxy, seen.values, seen.radius))

    def _unlit(self, context: RenderContext) -> GalaxyRender:
        """
        Render a galaxy that emits no light (e.g. of mass alone, as the
        rotation curve of a galaxy is fitted by): its curves, to its
        largest radius (of the components it has, which only dim; else
        to the reach of curves_of), and no maps.
        """
        galaxy, radius, step = load_galaxy(
            context, self.project, self.galaxy, self.size)
        with input_errors():
            values = param_values(galaxy, self.properties)
        context.tell('drawing the curves')
        reach = radius if galaxy.components() else None
        curves, problems = curves_of(galaxy, values, reach)
        return GalaxyRender(
            step, self.size, galaxy_centre(galaxy, values),
            systemic_velocity(galaxy, values),
            {}, curves, problems, [], mass_scales_of(galaxy, values, reach))


def component_maps(galaxy: Galaxy, extras: Extras) -> dict[str, np.ndarray]:
    """
    Return the maps of the components of a galaxy from the extra outputs
    of its ideal observations, and those of all of them: their total
    light, as its dust dims it, and their velocities and dispersion
    weighted by the light of those that have them; NaN where there is no
    light.
    """
    maps: dict[str, np.ndarray] = {}
    sums: dict[str, np.ndarray] = {}
    weights = None
    total = None
    for i, component in enumerate(galaxy.components()):
        # The label of the component in the extras
        name = component.label(i)
        own = {}
        for key, names in _MAPS.items():
            found = [x for extra in names for x in extras
                     if x.name == extra and x.ids.get('component') == name]
            if found:
                own[key] = np.asarray(found[0].value.data, dtype=float)
        if 'light' not in own:
            continue
        light = own['light']
        if light.ndim == 3:
            own = {key: _projected(value, light) if key != 'light'
                   else value.sum(axis=0) for key, value in own.items()}
            light = own['light']
        total = light if total is None else total + light
        dark = ~(np.abs(light) > 0)
        for key, value in own.items():
            maps[f'{name}/{key}'] = value if key == 'light' \
                else np.where(dark, np.nan, value)
        if 'velocity' in own:
            weight = np.abs(light)
            weights = weight if weights is None else weights + weight
            for key in ('velocity', 'vx', 'vy', 'dispersion'):
                if key in own:
                    value = np.nan_to_num(own[key]) * weight
                    sums[key] = value if key not in sums else sums[key] + value
    if total is not None:
        maps['light'] = total
    if weights is not None:
        dark = ~(weights > 0)
        for key, value in sums.items():
            maps[key] = np.where(
                dark, np.nan, value / np.where(dark, 1, weights))
    return maps


def _projected(value: np.ndarray, light: np.ndarray) -> np.ndarray:
    """
    Return a map of a 3d grid (z, y, x) projected along the line of
    sight, weighted by the light of each voxel.
    """
    weight = np.abs(light)
    total = weight.sum(axis=0)
    return np.where(
        total > 0, (np.nan_to_num(value) * weight).sum(axis=0)
        / np.where(total > 0, total, 1), np.nan)
