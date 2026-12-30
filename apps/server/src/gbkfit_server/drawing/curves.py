"""
The curves of a galaxy along its radius (the rotation and dispersion of
its disks, and the circular velocity of its mass), and the scales of its
mass.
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


# The radii a curve is drawn at, to the largest radius, from just off
# the centre (where some are not defined, e.g. the slope of a density)
_NCURVE = 96

# The reach of the curves of a galaxy of mass alone, which has no
# components to give it a largest radius (kpc): about that of the
# rotation curve of a galaxy
_MASS_REACH = 30.0


class Curve(Model):
    """A function of the radius."""
    family: str
    """That of the library: 'rotation', 'vcirc', 'speed', ..."""
    component: str | None
    """
    The component, of the light or of the mass, that it is of; null: the
    whole galaxy, or its one component without a name.
    """
    direction: str | None
    """
    Of a speed or a dispersion (e.g. 'rad'), or which angle of an
    orientation ('posa' or 'incl'); null: it has none.
    """
    unit: Unit
    values: Series
    """At each of the radii."""
    p16: Series | None
    """
    The 16th percentile over the samples of a fit; null: it has none.
    """
    p84: Series | None


class MassScale(Model):
    """
    A scale of a component of the mass of a galaxy: of its halo (e.g.
    its mass M_200c), or of any other its mass within the largest radius
    of the galaxy.
    """
    component: str
    name: str
    """As derived values call it, e.g. 'm200c_halo' or 'mass_gas'."""
    unit: str
    value: float | None
    """null: the component has none."""
    radius: float | None
    """That a mass is within, arcsec; null: it is a scale of a halo."""
    error: FitError | None
    """null: it is of no fit, or its fit gives it none."""


class GalaxyCurves(Problems):
    """The curves of a galaxy; its problems are those not drawn."""
    radii: tuple[float, ...]
    """arcsec"""
    curves: tuple[Curve, ...]
    mass_scales: tuple[MassScale, ...]
    """In the order of the components of the mass."""


class CurveOf(NamedTuple):
    """What a curve is of (see Curve)."""
    family: str
    component: str | None
    direction: str | None


class Band(NamedTuple):
    """The 16th and the 84th percentiles of a curve, at its radii."""
    p16: np.ndarray
    p84: np.ndarray


class DrawnCurves(NamedTuple):
    """
    The curves of a galaxy, drawn.

    Attributes
    ----------
    radii : ndarray
        arcsec.
    values : dict of CurveOf to ndarray
        Those of each curve at the radii; not finite where it has none.
    problems : tuple of Problem
        Those of the curves that cannot be drawn.
    """
    radii: np.ndarray
    values: dict[CurveOf, np.ndarray]
    problems: tuple[Problem, ...]

    def curves(
            self, bands: Mapping[CurveOf, Band] | None = None
    ) -> tuple[Curve, ...]:
        """Return the curves as clients have them, with their bands."""
        bands = bands or {}
        return tuple(
            Curve(
                **of._asdict(), unit=_unit_of(of.family),
                values=series(values),
                p16=series(bands[of].p16) if of in bands else None,
                p84=series(bands[of].p84) if of in bands else None)
            for of, values in self.values.items())


def curves_task(asked: GalaxyModel) -> RenderTask[GalaxyCurves]:
    """Return the task of drawing the curves of a galaxy."""
    return RenderTask(
        f"the curves of {asked.full_title}",
        partial(_draw_curves, asked=asked))


def _draw_curves(context: RenderContext, asked: GalaxyModel) -> GalaxyCurves:
    """
    Draw the curves of a galaxy to its largest radius, or, of one of
    mass alone, about as far as the rotation curve of a galaxy.
    """
    context.tell('drawing the curves')
    galaxy, radius = load_galaxy(context, asked.project, asked.content)
    values, _ = values_of(context, asked, galaxy)
    reach = radius if galaxy.components() else None
    drawn = curves_of(galaxy, values, reach)
    return GalaxyCurves(
        problems=drawn.problems, radii=tuple(drawn.radii.tolist()),
        curves=drawn.curves(),
        mass_scales=tuple(mass_scales_of(galaxy, values, reach)))


def mass_scales_of(
        galaxy: Galaxy, values: ParamValues, radius: float | None,
        functions: GalaxyFunctions | None = None
) -> list[MassScale]:
    """
    Return the scales of the components of the mass of a galaxy, in
    their order; none, if its functions cannot be evaluated: its curves
    say why. A mass within a radius needs the distance of the galaxy.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        Those of its parameters.
    radius : float or None
        That the masses are within (arcsec); None: see _reach.
    functions : GalaxyFunctions, optional
        The functions of the galaxy, if planned before.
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
    Draw the functions of the radius of a galaxy, from just off its
    centre: its speeds along each direction that it moves along, its
    dispersion along each if it is not isotropic, and those of its mass
    at the same radii on the sky.

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    values : dict
        Those of its parameters.
    radius : float or None
        That they are drawn to (arcsec); None: see _reach.
    functions : GalaxyFunctions, optional
        The functions of the galaxy, if planned before.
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
                # A speed only along the directions it moves along
                if family != 'speed' or np.any(
                        (drawn != 0) & np.isfinite(drawn)):
                    curves[CurveOf(family, component, direction)] = drawn
        except MISTAKES as e:
            problems.append(_problem(f"{name}: {message_of(e)}"))
    return DrawnCurves(radii, curves, tuple(problems))


def _along(
        function: Callable[..., np.ndarray], name: str, radii: np.ndarray
) -> dict[str | None, np.ndarray]:
    """
    Return the values at radii of a function of the radius, by its name:
    along each direction that it takes, or by None if it takes none.
    """
    family = GalaxyFunctions.family(name)
    if GalaxyFunctions.second_argument(name) is None:
        try:
            return {None: np.asarray(function(radii), dtype=float)}
        except ValueError:
            # A dispersion that is not isotropic has one along each
            if family != 'dispersion':
                raise
    directions = ('posa', 'incl') if family == 'orientation' \
        else GalaxyFunctions.directions(name) or ()
    return {
        direction: np.asarray(function(radii, direction), dtype=float)
        for direction in directions}


def _unit_of(family: str) -> Unit:
    """
    Return the unit of the values of the functions of a family; None of
    a density, which is that of the light of its component.
    """
    units = GalaxyFunctions.radial_units(family)
    return None if units is None or units[0] is None \
        else gbkfit.units.format_unit(units[0])


def _problem(message: str) -> Problem:
    """Return the problem of curves that cannot be drawn."""
    return Problem(severity='error', path=(), message=message)


def _reach(kpc_per_arcsec: float | None) -> float:
    """
    Return the radius that the curves of a galaxy of mass alone reach
    (arcsec): _MASS_REACH kpc, or FIELD arcsec without a distance.
    """
    return _MASS_REACH / kpc_per_arcsec if kpc_per_arcsec else FIELD
