"""
The parameterisations of halos, and their overdensities.

A halo of density rho_s f(r / r_s) (f: the shape of its profile) has
the mass M(<r) = 4 pi rho_s r_s^3 m(r / r_s), with m(x) = int_0^x f(t)
t^2 dt. Its mass M_D and radius r_D are those of the sphere of mean
density D rho_ref, with D the overdensity and rho_ref the critical or
the mean matter density at the epoch of the galaxy; its velocity is
V_D^2 = G M_D / r_D, and its concentration c = r_D / r_s, where r_s is
the scale radius of its profile (each profile states which).

A halo is computed from (rho_s, r_s). It is given by those (log10
rho_s, r_s: 'density_radius'), by (log10 M_D, c: 'mass_concentration')
or by (V_D, c: 'velocity_concentration'), which convert to them
exactly; or by its dark matter fraction fdm = v^2 / (v^2 + v_b^2) at
the radius rfdm (of its squared circular velocity v^2 and that of its
baryons v_b^2), with c ('dark_fraction_concentration') or r_s
('dark_fraction_radius'), which its halo solves for the scale it sets
(see spheroids.Halo).
"""

import re
from collections.abc import Callable
from typing import Annotated, Literal, NamedTuple, TypeAlias

import numpy as np
import scipy.optimize

from gbkfit.config import Choices
from gbkfit.constants import G
from gbkfit.params import ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from .base import MassContext


__all__ = [
    'HaloScales',
    'Overdensity',
    'ParameterisationChoice'
]


PARAMETERISATIONS = (
    'mass_concentration', 'velocity_concentration', 'density_radius',
    'dark_fraction_concentration', 'dark_fraction_radius')

# The parameterisations of a dark matter fraction, by the
# parameterisation whose scale each sets (its mass, at the
# concentration; its scale density, at the scale radius)
DARK_FRACTIONS = dict(
    dark_fraction_concentration='mass_concentration',
    dark_fraction_radius='density_radius')

# The option of the parameterisation of a halo
ParameterisationChoice: TypeAlias = Annotated[
    Literal[PARAMETERISATIONS], Choices(
        mass_concentration='Mass and concentration',
        velocity_concentration='Velocity and concentration',
        density_radius='Scale density and radius',
        dark_fraction_concentration='Dark fraction and concentration',
        dark_fraction_radius='Dark fraction and scale radius')]


# The concentrations between which that of a halo is looked for
# (see overdensity_scales)
_CONCENTRATIONS = (1e-4, 1e6)


class HaloScales(NamedTuple):
    """
    The scales of a halo in every parameterisation (see the module
    docstring): its mass M_D (Msun), radius r_D (kpc), circular velocity
    V_D (km/s) and concentration c, all NaN if its mean density is below
    D rho_ref at any radius, and its scale density rho_s (Msun/kpc^3)
    and radius r_s (kpc).
    """
    mass: float
    radius: float
    velocity: float
    concentration: float
    scale_density: float
    scale_radius: float


class Overdensity:
    """
    An overdensity: '<D>c' (D times the critical density, e.g. '200c'),
    '<D>m' (D times the mean matter density, e.g. '200m') or 'vir' (the
    virial overdensity of Bryan & Norman 1998, for a flat universe:
    (18 pi^2 + 82 x - 39 x^2) times the critical density, with x =
    Omega_m(z) - 1).

    Parameters
    ----------
    spec : str
        The overdensity.

    Raises
    ------
    ValueError
        If the overdensity is not valid.
    """

    def __init__(self, spec: str):
        match = re.fullmatch(r'(\d+(?:\.\d+)?)([cm])', spec) \
            if isinstance(spec, str) else None
        if spec != 'vir' and (match is None or float(match[1]) <= 0):
            raise ValueError(
                f"overdensity must be '<number>c', '<number>m' or 'vir' "
                f"(e.g. '200c'); it is {spec!r}")
        self._spec = spec
        self._factor = float(match[1]) if match else None
        self._reference = match[2] if match else None

    def __str__(self) -> str:
        return self._spec

    def density(self, context: MassContext) -> float:
        """Return D rho_ref (Msun/kpc^3) at the epoch of the context."""
        if self._spec == 'vir':
            x = context.omega_m - 1
            return (18 * np.pi ** 2 + 82 * x - 39 * x ** 2) \
                * context.critical_density
        reference = context.critical_density if self._reference == 'c' \
            else context.omega_m * context.critical_density
        return self._factor * reference


def parameterisation_pdescs(
        parameterisation: str) -> dict[str, ParamScalarDesc]:
    """
    Return the parameters of a parameterisation, by name.

    Parameters
    ----------
    parameterisation : str
        The parameterisation.

    Returns
    -------
    dict of str to ParamScalarDesc
        The parameters.
    """
    c = ParamScalarDesc(
        title='Concentration', desc="the concentration, r_D / r_s",
        min=0, min_exclusive=True, unit='', default=10)
    rs = ParamScalarDesc(
        title='Scale radius', desc="the scale radius r_s",
        min=0, min_exclusive=True, unit='kpc', default=20)
    dark_fraction = dict(
        fdm=ParamScalarDesc(
            title='Dark matter fraction',
            desc="the dark matter fraction (of v^2) at rfdm",
            min=0, max=1, min_exclusive=True, max_exclusive=True,
            unit='', default=0.5),
        rfdm=ParamScalarDesc(
            title='Dark matter fraction radius',
            desc="the radius of the dark matter fraction",
            min=0, min_exclusive=True, unit='kpc', default=10))
    return dict(
        mass_concentration=dict(
            log_m=ParamScalarDesc(
                title='Log mass', desc="log10 of the mass M_D",
                unit='dex(solMass)', default=12),
            c=c),
        velocity_concentration=dict(
            v=ParamScalarDesc(
                title='Circular velocity',
                desc="the circular velocity V_D at r_D",
                min=0, min_exclusive=True, unit='km/s', default=150),
            c=c),
        density_radius=dict(
            log_rho=ParamScalarDesc(
                title='Log scale density',
                desc="log10 of the scale density rho_s",
                unit='dex(solMass / kpc3)', default=7),
            rs=rs),
        dark_fraction_concentration=dark_fraction | dict(c=c),
        dark_fraction_radius=dark_fraction | dict(rs=rs),
    )[parameterisation]


def halo_scales(
        parameterisation: str,
        params: ParamValues,
        overdensity_density: float | None,
        mass_shape: Callable[[float], float]
) -> tuple[float, float]:
    """
    Return (rho_s, r_s) of a halo from the values of the parameters of
    its parameterisation (not of a dark fraction, see DARK_FRACTIONS), D
    rho_ref (Msun/kpc^3; None for 'density_radius', which needs none),
    and m(x), its mass shape (see the module docstring).

    Parameters
    ----------
    parameterisation : str
        The parameterisation.
    params : ParamValues
        The values of its parameters.
    overdensity_density : float or None
        D rho_ref (Msun/kpc^3).
    mass_shape : Callable
        The mass shape m(x).

    Returns
    -------
    tuple of float
        rho_s (Msun/kpc^3) and r_s (kpc).
    """
    if parameterisation == 'density_radius':
        return 10 ** params['log_rho'], params['rs']
    mass, radius = _mass_and_radius(
        parameterisation, params, overdensity_density)
    c = params['c']
    r_s = radius / c
    return mass / (4 * np.pi * r_s ** 3 * mass_shape(c)), r_s


def overdensity_scales(
        rho_s: float,
        r_s: float,
        overdensity_density: float,
        mass_shape: Callable[[float], float]
) -> HaloScales:
    """
    Return the scales of a halo of the scale density rho_s (Msun/kpc^3)
    and radius r_s (kpc): the inverse of halo_scales (see it for the
    other parameters).

    Its concentration is that of the mean density D rho_ref within r_D,

        3 rho_s m(c) / c^3 = D rho_ref

    by Brent's method in ln c.
    """
    def excess(log_c: float) -> float:
        c = np.exp(log_c)
        return 3 * rho_s * mass_shape(c) / c ** 3 / overdensity_density - 1

    lower, upper = np.log(_CONCENTRATIONS)
    if not excess(lower) > 0 > excess(upper):
        return HaloScales(*[np.nan] * 4, rho_s, r_s)
    c = np.exp(scipy.optimize.brentq(excess, lower, upper, xtol=1e-13))
    radius = c * r_s
    mass = 4 / 3 * np.pi * overdensity_density * radius ** 3
    return HaloScales(
        mass, radius, np.sqrt(G * mass / radius), c, rho_s, r_s)


def _mass_and_radius(
        parameterisation: str,
        params: ParamValues,
        overdensity_density: float
) -> tuple[float, float]:
    """
    Return M_D (Msun) and r_D (kpc) of a halo of the parameterisation of
    a mass or of a velocity (see halo_scales).
    """
    if parameterisation == 'mass_concentration':
        mass = 10 ** params['log_m']
        radius = np.cbrt(3 * mass / (4 * np.pi * overdensity_density))
    else:
        # V^2 = G M / r and M = (4 / 3) pi D rho_ref r^3
        radius = params['v'] / np.sqrt(
            4 / 3 * np.pi * G * overdensity_density)
        mass = params['v'] ** 2 * radius / G
    return mass, radius
