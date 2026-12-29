"""
The curves of a galaxy (the rotation and dispersion of its disks, and
the circular velocity of its mass), and the scales of its mass.
"""

import dataclasses
import math
from collections.abc import Iterable

import numpy as np
from pydantic import BaseModel

import gbkfit.units
from gbkfit.config import error_message
from gbkfit.model import Galaxy, GalaxyFunctions
from gbkfit.params import ParamValues
from gbkfit_server.errors import MISTAKES
from gbkfit_server.scene.radius import FIELD


__all__ = [
    'MassScale',
    'MassScaleInfo',
    'curves_of',
    'finite_list',
    'mass_scales_of'
]


# The radii a curve is drawn at, to the largest radius, from just off
# the centre (where some are not defined, e.g. the slope of a density)
_NCURVE = 96

# The reach of the curves of a galaxy of mass alone, which has no
# components to give it a largest radius (kpc): about that of the
# rotation curve of a galaxy
_MASS_REACH = 30.0


class MassScaleInfo(BaseModel):
    """
    A scale of a component of the mass of a galaxy (see MassScale): the
    name of the component, that of the scale ('m200c_halo', or
    'mass_gas'), its unit, its value (none if the component has none),
    the radius that a mass is within (arcsec; none: a scale of a halo),
    and of a fit, its errors below and above (none if it has none).
    """
    component: str
    name: str
    unit: str
    value: float | None
    within: float | None
    below: float | None
    above: float | None


@dataclasses.dataclass
class MassScale:
    """
    A scale of a component of the mass of a galaxy, which its parameters
    give: of a halo, those of its density (e.g. its mass M_200c, of one
    given by its velocity; see GalaxyFunctions.halo_scales); of any
    other, its mass within the largest radius of the galaxy. The name of
    the component, that of the scale (as derived values call it:
    'm200c_halo', or the function 'mass_gas'), its unit and its value
    (None if the component has none); the radius that a mass is within
    (arcsec; None: a scale of a halo); and of a fit, its errors below
    and above (None if it has none).
    """
    component: str
    name: str
    unit: str
    value: float | None
    within: float | None = None
    below: float | None = None
    above: float | None = None


def mass_scales_of(
        galaxy: Galaxy, values: ParamValues, radius: float | None,
        functions: GalaxyFunctions | None = None
) -> list[MassScale]:
    """
    Return the scales of the components of the mass of a galaxy, in
    their order (none, if its functions cannot be evaluated: its curves
    say why): those of its halos, and the masses of the others within a
    radius (arcsec; None: see _reach), of those that give them, if it
    has a distance; of its functions planned, if given (else planned
    here).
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
                        name, scale, gbkfit.units.format_unit(unit),
                        *finite_list([float(bound[scale])]))
                    for scale, unit in halos[name].items()]
            elif kpc is not None and f'mass_{name}' in bound:
                mass = bound[f'mass_{name}'](np.array([radius * kpc]))
                units = GalaxyFunctions.radial_units(f'mass_{name}')
                assert units is not None and units[0] is not None
                scales.append(MassScale(
                    name, f'mass_{name}', gbkfit.units.format_unit(units[0]),
                    *finite_list(mass), within=radius))
    except MISTAKES:
        return []
    return scales


def _reach(kpc_per_arcsec: float | None) -> float:
    """
    Return the radius that the curves of a galaxy of mass alone reach
    (arcsec): _MASS_REACH kpc, or FIELD arcsec without a distance.
    """
    return _MASS_REACH / kpc_per_arcsec if kpc_per_arcsec else FIELD


def curves_of(
        galaxy: Galaxy, values: ParamValues, radius: float | None,
        functions: GalaxyFunctions | None = None
) -> tuple[dict[str, list[float | None]], list[str]]:
    """
    Return the curves of a galaxy from just off its centre to its
    largest radius (arcsec; None: see _reach): 'radius', and each of its
    functions of radii at them (e.g. the rotation of a disk; those of
    its mass, of radii in kpc, at the same radii on the sky), with
    the problems of those that failed: of a component, its speeds along
    each direction it has traits along (e.g. 'speed_gas:rad'), and its
    dispersion along each direction if it is not isotropic
    (e.g. 'dispersion_gas:tan'), and its position angle and inclination
    ('orientation_gas:posa', 'orientation_gas:incl'); of its functions
    planned, if given (else planned here).
    """
    problems = []
    try:
        bound = (functions or galaxy.plan_functions()).bind(values)
    except MISTAKES as e:
        bound, problems = {}, [error_message(e)]
    kpc = bound.get('kpc_per_arcsec')
    if radius is None:
        radius = _reach(kpc)
    radii = np.linspace(radius / _NCURVE, radius, _NCURVE)
    curves = dict(radius=finite_list(radii))
    for name, function in bound.items():
        units = GalaxyFunctions.radial_units(name)
        if units is None:
            continue
        at = radii
        if units[1].is_equivalent('kpc'):
            if kpc is None:
                continue
            at = radii * kpc
        family = GalaxyFunctions.family(name)
        if family == 'orientation':
            for which in ('posa', 'incl'):
                curves[f'{name}:{which}'] = finite_list(
                    np.asarray(function(at, which), dtype=float))
            continue
        if family == 'speed':
            for direction in GalaxyFunctions.directions(name) or ():
                try:
                    result = np.asarray(function(at, direction), dtype=float)
                except MISTAKES as e:
                    problems.append(f"{name}: {error_message(e)}")
                    break
                # Of the directions it moves along, where it is
                # defined
                if np.any((result != 0) & np.isfinite(result)):
                    curves[f'{name}:{direction}'] = finite_list(result)
            continue
        try:
            result = np.asarray(function(at), dtype=float)
        except MISTAKES as e:
            if family != 'dispersion' or not isinstance(e, ValueError):
                problems.append(f"{name}: {error_message(e)}")
                continue
            # That of a disk that is not isotropic, along each direction
            for direction in GalaxyFunctions.directions(name) or ():
                curves[f'{name}:{direction}'] = finite_list(
                    np.asarray(function(at, direction), dtype=float))
            continue
        curves[name] = finite_list(result)
    return curves, problems


def finite_list(values: Iterable[float]) -> list[float | None]:
    """Return values as a list, None where they are not finite."""
    return [float(v) if math.isfinite(v) else None for v in values]
