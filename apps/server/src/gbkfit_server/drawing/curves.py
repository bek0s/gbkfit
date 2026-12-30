"""
The curves of a galaxy, which are functions of the radius, and its mass
scales. Curves are, for example, the rotation and the dispersion of the
disks, and the circular velocity of the mass.
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

import numpy as np

import gbkfit.units
from gbkfit.model import Galaxy, GalaxyFunctions
from gbkfit.params import ParamValues
from gbkfit_server.describe.estimates import FitError
from gbkfit_server.errors import MISTAKES, message_of
from gbkfit_server.model import (
    Model,
    Problem,
    Problems,
    Series,
    Unit,
    finite,
    series,
)
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import RenderTask
from gbkfit_server.scene.radius import FIELD
from gbkfit_server.workspace.subjects import GalaxyModel

from .field import load_galaxy, values_of


__all__ = [
    'Band',
    'Curve',
    'CurveOf',
    'DrawnCurves',
    'GalaxyCurves',
    'MassScale',
    'curves_of',
    'curves_task',
    'mass_scales_of'
]


# The number of radii that a curve is drawn at. The first radius is not
# 0, because some functions are not defined there, e.g. the slope of a
# density.
_NCURVE = 96

# The largest radius of the curves of a galaxy that has only mass (kpc).
# Such a galaxy has no components that give a largest radius. This is
# about how far the rotation curve of a galaxy is measured.
_MASS_REACH = 30.0


class Curve(Model):
    """A function of the radius of a galaxy."""
    family: str
    """
    The family of the function in the library, e.g. 'rotation', 'vcirc'
    or 'speed'.
    """
    component: str | None
    """
    The component of the light or of the mass. null if the curve is of
    the whole galaxy, or of its only component, which has no name.
    """
    direction: str | None
    """
    The direction of a speed or a dispersion, e.g. 'rad', or the angle
    of an orientation, 'posa' or 'incl'. null if the curve has none.
    """
    unit: Unit
    values: Series
    """The value at each radius."""
    p16: Series | None
    """
    The 16th percentile over the samples of a fit. null if there are no
    samples.
    """
    p84: Series | None
    """The 84th percentile, as `p16`."""


class MassScale(Model):
    """
    A scale of a component of the mass of a galaxy. A halo has scales
    such as its mass M_200c. For any other component, the scale is its
    mass within the largest radius of the galaxy.
    """
    component: str
    name: str
    """
    The name of the scale in derived values, e.g. 'm200c_halo' or
    'mass_gas'.
    """
    unit: str
    value: float | None
    """null if the scale has no finite value."""
    radius: float | None
    """
    The radius that a mass is within, in arcsec. null for a scale of a
    halo.
    """
    error: FitError | None
    """null if there is no fit, or if the fit gives no error."""


class GalaxyCurves(Problems):
    """
    The curves of a galaxy. The problems are about the curves that
    cannot be drawn.
    """
    radii: tuple[float, ...]
    """The radii of all curves, in arcsec."""
    curves: tuple[Curve, ...]
    mass_scales: tuple[MassScale, ...]
    """In the order of the components of the mass."""
    kpc_per_arcsec: float | None
    """
    The length of an arcsec at the galaxy (kpc), at the values of its
    parameters; null if the galaxy has no distance.
    """


class CurveOf(NamedTuple):
    """The function that a curve shows (see Curve)."""
    family: str
    component: str | None
    direction: str | None


class Band(NamedTuple):
    """The 16th and the 84th percentile of a curve at each radius."""
    p16: np.ndarray
    p84: np.ndarray


class DrawnCurves(NamedTuple):
    """
    The curves of a galaxy as arrays.

    Attributes
    ----------
    radii : ndarray
        The radii of all curves, in arcsec.
    values : dict of CurveOf to ndarray
        The values of each curve at the radii. A value is not finite if
        the function is not defined there.
    problems : tuple of Problem
        The problems of the curves that cannot be drawn.
    kpc_per_arcsec : float or None
        The length of an arcsec at the galaxy (kpc); None if the galaxy
        has no distance.
    """
    radii: np.ndarray
    values: dict[CurveOf, np.ndarray]
    problems: tuple[Problem, ...]
    kpc_per_arcsec: float | None

    def curves(
            self, bands: Mapping[CurveOf, Band] | None = None
    ) -> tuple[Curve, ...]:
        """Return the curves for clients, with their bands."""
        bands = bands or {}
        return tuple(
            Curve(
                **of._asdict(), unit=_unit_of(of.family),
                values=series(values),
                p16=series(bands[of].p16) if of in bands else None,
                p84=series(bands[of].p84) if of in bands else None)
            for of, values in self.values.items())


def curves_task(asked: GalaxyModel) -> RenderTask[GalaxyCurves]:
    """Return the task that draws the curves of a galaxy."""
    return RenderTask(
        f"the curves of {asked.full_title}",
        partial(_draw_curves, asked=asked))


def _draw_curves(context: RenderContext, asked: GalaxyModel) -> GalaxyCurves:
    """
    Draw the curves of a galaxy up to its largest radius. The curves of
    a galaxy that has only mass go up to _reach.
    """
    context.tell('drawing the curves')
    galaxy, radius = load_galaxy(context, asked.project, asked.content)
    values, _ = values_of(context, asked, galaxy)
    reach = radius if galaxy.components() else None
    drawn = curves_of(galaxy, values, reach)
    return GalaxyCurves(
        problems=drawn.problems, radii=tuple(drawn.radii.tolist()),
        curves=drawn.curves(),
        mass_scales=tuple(mass_scales_of(galaxy, values, reach)),
        kpc_per_arcsec=drawn.kpc_per_arcsec)


def mass_scales_of(
        galaxy: Galaxy, values: ParamValues, radius: float | None,
        functions: GalaxyFunctions | None = None
) -> list[MassScale]:
    """
    Return the mass scales of a galaxy, in the order of the components
    of its mass.

    The list is empty if the functions of the galaxy cannot be
    evaluated. The problems of the curves then say why. A mass within a
    radius is left out if the galaxy has no distance.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of the parameters of the galaxy.
    radius : float or None
        The radius that the masses are within (arcsec); None for the
        radius of _reach.
    functions : GalaxyFunctions, optional
        The plan of the functions of the galaxy, if it was made before.
    """
    model = galaxy.mass_model()
    if model is None:
        return []
    try:
        functions = functions or galaxy.plan_functions()
        halos = functions.halo_scales()
        bound = functions.bind(values)
        kpc = bound.get('kpc_per_arcsec')
        radius = _reach(kpc) if radius is None else radius
        scales = []
        for component in model.components():
            name = component.name()
            if name in halos:
                scales += [
                    MassScale(
                        component=name, name=scale,
                        unit=gbkfit.units.format_unit(unit),
                        value=finite(bound[scale]), radius=None, error=None)
                    for scale, unit in halos[name].items()]
            elif kpc is not None and f'mass_{name}' in bound:
                [mass] = bound[f'mass_{name}'](np.array([radius * kpc]))
                unit = _unit_of('mass')
                assert unit is not None
                scales.append(MassScale(
                    component=name, name=f'mass_{name}', unit=unit,
                    value=finite(mass), radius=radius, error=None))
    except MISTAKES:
        return []
    return scales


def curves_of(
        galaxy: Galaxy, values: ParamValues, radius: float | None,
        functions: GalaxyFunctions | None = None
) -> DrawnCurves:
    """
    Draw all functions of the radius of a galaxy.

    There is one curve of the speed for each direction in which the
    galaxy moves. There is one curve of the dispersion for each
    direction if the dispersion is not isotropic. The functions of the
    mass are drawn at the same radii, which needs the distance of the
    galaxy. They are left out if the galaxy has no distance.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        The values of the parameters of the galaxy.
    radius : float or None
        The largest radius of the curves (arcsec); None for the radius
        of _reach.
    functions : GalaxyFunctions, optional
        The plan of the functions of the galaxy, if it was made before.
    """
    problems = []
    try:
        bound = (functions or galaxy.plan_functions()).bind(values)
    except MISTAKES as e:
        bound = {}
        problems.append(_problem(message_of(e)))
    kpc = bound.get('kpc_per_arcsec')
    if radius is None:
        radius = _reach(kpc)
    radii = np.linspace(radius / _NCURVE, radius, _NCURVE)
    curves: dict[CurveOf, np.ndarray] = {}
    for name, function in bound.items():
        family = GalaxyFunctions.family(name)
        units = GalaxyFunctions.radial_units(name)
        if family is None or units is None:
            continue
        at = radii
        if units[1].is_equivalent('kpc'):
            if kpc is None:
                continue
            at = radii * kpc
        component = name.removeprefix(family).removeprefix('_') or None
        try:
            for direction, drawn in _along(function, name, at).items():
                # A speed that is 0 everywhere is left out
                if family != 'speed' or np.any(
                        (drawn != 0) & np.isfinite(drawn)):
                    curves[CurveOf(family, component, direction)] = drawn
        except MISTAKES as e:
            problems.append(_problem(f"{name}: {message_of(e)}"))
    return DrawnCurves(
        radii, curves, tuple(problems), None if kpc is None else float(kpc))


def _along(
        function: Callable[..., np.ndarray], name: str, radii: np.ndarray
) -> dict[str | None, np.ndarray]:
    """
    Return the values of a function at radii, for each direction that
    the function takes. The key is None if it takes no direction.
    """
    family = GalaxyFunctions.family(name)
    if GalaxyFunctions.second_argument(name) is None:
        try:
            return {None: np.asarray(function(radii), dtype=float)}
        except ValueError:
            # A dispersion that is not isotropic needs a direction,
            # although its name does not say so
            if family != 'dispersion':
                raise
    directions = ('posa', 'incl') if family == 'orientation' \
        else GalaxyFunctions.directions(name) or ()
    return {
        direction: np.asarray(function(radii, direction), dtype=float)
        for direction in directions}


def _unit_of(family: str) -> Unit:
    """
    Return the unit of the functions of a family. Return None for a
    density, because its unit depends on the light of the component.
    """
    units = GalaxyFunctions.radial_units(family)
    return None if units is None or units[0] is None \
        else gbkfit.units.format_unit(units[0])


def _problem(message: str) -> Problem:
    """Return the problem of a curve that cannot be drawn."""
    return Problem(severity='error', path=(), message=message)


def _reach(kpc_per_arcsec: float | None) -> float:
    """
    Return the largest radius of the curves of a galaxy that has only
    mass (arcsec). It is _MASS_REACH kpc, or FIELD arcsec if the galaxy
    has no distance.
    """
    return _MASS_REACH / kpc_per_arcsec if kpc_per_arcsec else FIELD
