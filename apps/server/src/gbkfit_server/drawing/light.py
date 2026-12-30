"""
The light of a galaxy alone, without an observation. A worker keeps the
loaded galaxy for other values of its parameters (see LoadedLight).
"""

import copy
from collections.abc import Sequence
from typing import Any

import numpy as np

from gbkfit.config import paths_relative_to
from gbkfit.driver import Driver, DriverHost
from gbkfit.grid import make_grid
from gbkfit.model import DepthAxis, galaxy_parser
from gbkfit.params import ParamValues
from gbkfit.project import Project
from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.kept import LoadedModel
from gbkfit_server.rendering.task import key_of
from gbkfit_server.scene.radius import largest_radius
from gbkfit_server.workspace.named_pieces import resolve_pieces
from gbkfit_server.workspace.subjects import GalaxyModel


__all__ = [
    'SKY_ORIGIN',
    'GalaxyLightModel',
    'LoadedLight',
    'light_key',
    'load_light'
]


class GalaxyLightModel(GalaxyModel):
    """A galaxy whose light is drawn, without the dust that dims it."""
    component: str | None = None
    """The component that is drawn alone; null for all components."""


# The right ascension and the declination of the origin of a galaxy that
# is drawn without an observation, in degrees. The maps have the same.
SKY_ORIGIN = (0.0, 0.0)


class LoadedLight(LoadedModel):
    """
    A loaded galaxy whose light can be evaluated at any values of its
    parameters, on any grid.

    Two evaluations at once would mix, because they use the same memory.
    A worker keeps this model for itself and does one render at a time,
    so it never makes two evaluations at once.

    Parameters
    ----------
    project : Project
        The project of the galaxy.
    asked : GalaxyLightModel
        The galaxy, by its name or by its options.
    driver : Driver
        The driver that evaluates the light.

    Attributes
    ----------
    galaxy : Galaxy
        The galaxy.
    flat_galaxy : Galaxy
        The galaxy to lay flat (see _with_maps).
    radius : float
        The largest radius of the galaxy, in arcsec.
    profiles : tuple of (ComponentProfiles or None)
        The radial profiles of each component. They give the angles of
        the rings of a component.

    Raises
    ------
    ConfigError
        If the galaxy is not valid.
    """

    def __init__(
            self, project: Project, asked: GalaxyLightModel, driver: Driver):
        resolved = resolve_pieces(project, dict(galaxies=[asked.content]))
        super().__init__(resolved.files)
        options = resolved.config['galaxies'][0]
        with paths_relative_to(project.path):
            self.galaxy = galaxy_parser.load(options)
            self.flat_galaxy = galaxy_parser.load(_with_maps(options)) \
                if _with_maps(options) != options else self.galaxy
        self.radius = largest_radius(self.galaxy)
        host = DriverHost()
        self.profiles = tuple(
            component.profiles(host)
            for component in self.galaxy.components())
        self._light, self._flat_light = (
            galaxy.plan_light(sky_origin=SKY_ORIGIN, driver=driver)
            for galaxy in (self.galaxy, self.flat_galaxy))

    def emitters(self, component: str | None) -> list[int]:
        """
        Return the indices of the components that emit light: of all, or
        of the one with a name.

        Raises
        ------
        Invalid
            If there is none.
        """
        found = [
            i for i, each in enumerate(self.galaxy.components())
            if each.light() is not None
            and component in (None, each.name())]
        if not found:
            raise Invalid(
                "the galaxy has no component that emits light"
                + (f" named {component}" if component else ""))
        return found

    def evaluate(
            self,
            values: ParamValues,
            components: Sequence[int],
            shape: Sequence[int] | np.ndarray,
            step: Sequence[float] | np.ndarray,
            first: Sequence[float] | np.ndarray,
            is_flat: bool = False
    ) -> np.ndarray:
        """
        Return the light of components on a grid. The value of a voxel
        is its part of the brightness that is seen along z.

        Parameters
        ----------
        values : dict
            The values of the parameters of the galaxy.
        components : Sequence of int
            The indices of the components.
        shape : Sequence of int or ndarray
            The number of voxels along x, y and z, or of pixels along x
            and y.
        step : Sequence of float or ndarray
            The size of a voxel along each axis, in arcsec.
        first : Sequence of float or ndarray
            The position of the centre of the first voxel, in arcsec.
        is_flat : bool, optional
            Whether the values are those of `flat_galaxy`.
        """
        grid = make_grid(
            list(shape[:2]), list(step[:2]),
            [-x / dx for x, dx in zip(first[:2], step[:2], strict=True)])
        depth = None if len(shape) == 2 \
            else DepthAxis(shape[2], float(step[2]), float(first[2]))
        light = self._flat_light if is_flat else self._light
        return light.evaluate(values, grid, depth, components)


def _with_maps(options: dict[str, Any]) -> dict[str, Any]:
    """
    Return the options of a galaxy with a map in place of each image on
    the sky, with the same cells. A disk whose light is an image takes
    the light from where the disk is on the sky, so it changes when the
    disk is laid flat. The light of a map stays in the plane.
    """
    options = copy.deepcopy(options)
    for component in options.get('components') or ():
        traits = component.get('rptraits') or ()
        for trait in [traits] if isinstance(traits, dict) else traits:
            if trait.get('type') == 'image':
                for name in ('file', 'psf', 'offsets'):
                    trait.pop(name, None)
                trait['type'] = 'map'
    return options


def light_key(asked: GalaxyLightModel) -> str:
    """
    Return the key of the loaded light of a galaxy (see RenderTask). It
    does not depend on the values of the parameters.
    """
    return key_of('light', **asked.model_dump(
        mode='json', include={'project', 'content'}))


def load_light(
        context: RenderContext, asked: GalaxyLightModel) -> LoadedLight:
    """
    Return the light of a galaxy. It is loaded if the worker does not
    keep it.

    Raises
    ------
    NotFound
        If the project does not exist.
    Invalid
        If the galaxy is not valid.
    """
    project = context.workspace.open_project(asked.project)
    with input_errors():
        return context.loaded(
            light_key(asked),
            lambda: LoadedLight(project, asked, context.driver))
