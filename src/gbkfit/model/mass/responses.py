"""
The responses of spherical halos to the gravity of their baryons
(see spheroids.Halo): the adiabatic contractions of Blumenthal et al.
(1986) and Gnedin et al. (2004) and that of Cautun et al. (2020)
(see Contraction), and the isothermal core of self-interacting dark
matter (see sidm_vcirc2).
"""

import abc
from collections.abc import Callable
from typing import Any, NamedTuple

import astropy.units
import numpy as np
import scipy.integrate
import scipy.interpolate
from scipy.optimize import elementwise

from gbkfit.config import TypedParser, TypedSerializable
from gbkfit.constants import G
from gbkfit.params import ModelEvaluationError, ParamDesc, ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from .base import MassContext
from .halo_params import Overdensity


__all__ = [
    'Contraction',
    'ContractionBlumenthal86',
    'ContractionCautun20',
    'ContractionGnedin04',
    'contraction_parser'
]


# The virial radius of the contractions, within which the mean density
# of the halo is 180 times the mean matter density: that of the
# calibration of the orbit-averaged radii of Gnedin et al. (2004)
_VIRIAL = Overdensity('180m')

# The bisections of the virial radius of a halo, in ln r (kpc; to the
# precision of floats)
_VIRIAL_RANGE = (np.log(1e-3), np.log(1e5))
_VIRIAL_BISECTIONS = 60

# The bisections of the initial radius of a shell, in ln r within
# _CONTRACTION_RANGE of its final one (to the precision of floats): it
# was further out where the baryons pull the halo in, closer in where
# they hold less than their share (e.g. a hole) and it expands
_CONTRACTION_RANGE = 50.0
_CONTRACTION_BISECTIONS = 80

# A squared circular velocity of the radius (kpc)
_VCirc2 = Callable[[np.ndarray], np.ndarray]

# A mass (Msun) within spheres of the radii (kpc)
_Mass = Callable[[np.ndarray], np.ndarray]

# The units of the scattering rate of SIDM: the cross-section (cm^2/g)
# in kpc^2/Msun, and a velocity (km/s) times a time (Gyr) in kpc
_SIGMA_UNIT = (1 * astropy.units.Unit('cm2 / g')).to_value('kpc2 / solMass')
_TIME_UNIT = (1 * astropy.units.Unit('km Gyr / s')).to_value('kpc')

# The radii (kpc) at which the halo before its SIDM core is taken: its
# mass, density and velocity dispersion (of the Jeans equation)
_SIDM_RADII = np.geomspace(1e-4, 1e4, 801)

# The isothermal core of SIDM: integrated by Runge-Kutta in ln r, of
# these steps, from this fraction of r1 (uniform within, which holds for
# central densities up to START^-2 times that at r1); searched, in
# coarser steps, over this many densities to that one, then refined by
# Newton iterations to the tolerance (in ln; at most this many). A halo
# whose mass within r1 is that of a uniform sphere, to this fraction
# (the errors of the integration), has no other core
_SIDM_STEP = 0.05
_SIDM_START = 1e-4
_SIDM_SEARCH_STEP = 0.2
_SIDM_DENSITIES = 128
_SIDM_ITERATIONS = 50
_SIDM_TOLERANCE = 1e-10
_SIDM_UNIFORM = 1e-5

_SIDM_COLLAPSED = (
    "the SIDM core of the halo has collapsed: no isothermal core matches the "
    "halo at r1; lower sigma_m or age, or the mass of the baryons")

# The parameters of SIDM (see sidm_vcirc2)
SIDM_PDESCS = dict(
    sigma_m=ParamScalarDesc(
        title='Cross-section per unit mass',
        desc="the cross-section of SIDM per unit mass",
        min=0, unit='cm2 / g', default=1),
    age=ParamScalarDesc(
        title='Halo age', desc="the age of the halo", min=0, unit='Gyr',
        default=10))


class Contraction(TypedSerializable, abc.ABC):
    """
    The contraction of a spherical halo by the gravity of its baryons:
    its squared circular velocity after, of those of the halo before and
    of the baryons, and its parameters (of the halo, with those of its
    profile and shape).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def pdescs(self) -> dict[str, ParamDesc]:
        """Return its parameters, by name; none here."""
        return {}

    def takes_baryon_fraction(self) -> bool:
        """
        Check whether it takes the cosmic baryon fraction of the context
        (see MassContext); here, it does not.
        """
        return False

    @abc.abstractmethod
    def vcirc2(
            self,
            R: np.ndarray,
            halo_vcirc2: _VCirc2,
            baryons_mass: _Mass,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        """
        Return the squared circular velocity ((km/s)^2) of the halo
        after its contraction at the radii R (kpc; 1-D), of that of the
        halo before and the mass of the baryons within spheres
        (functions of the radius), the values of the parameters of its
        halo and its context (see MassComponent.vcirc2).

        Raises
        ------
        ModelEvaluationError
            If the halo before has no virial radius
            (see _virial_radius).
        """


class ContractionBlumenthal86(Contraction):
    """
    The adiabatic contraction of Blumenthal et al. 1986: the halo
    contracts in the pull of its baryons, each shell keeping r M(<r). It
    starts as a halo that holds the baryons that later cool, of the same
    profile: the dark matter within r' ends within r, with

        r' M(r') / (1 - f_b) = r (M(r') + M_b(r)),

    of the masses within spheres of the halo before (of dark matter,
    M = v^2 r / G) and of the baryons, and f_b the share of the baryons
    of the galaxy in its mass within the virial radius r_vir (within
    which the mean density of the halo is 180 times the mean matter
    density), M_b / (M_b + M) there. Then

        v^2(r) = G M(r') / r = v^2(r') r' / r,

    within r_vir; beyond it, as before. Burkert et al. 2010 (Eq. 19)
    leave out 1 - f_b, which contracts the halo more: a few % locally,
    about 20% at high redshift. Their Eq. 18, which DysmalPy's
    documentation quotes, writes v^2(r') for this term, smaller by
    r / r': it does not keep the mass that Eq. 19 moves within r.
    """

    @staticmethod
    def type() -> str:
        return 'blumenthal86'

    @staticmethod
    def type_title() -> str:
        return 'Adiabatic contraction (Blumenthal 1986)'

    def vcirc2(
            self,
            R: np.ndarray,
            halo_vcirc2: _VCirc2,
            baryons_mass: _Mass,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return _contracted(
            R, halo_vcirc2, baryons_mass,
            _virial_radius(halo_vcirc2, context))


class ContractionGnedin04(Contraction):
    """
    The adiabatic contraction of Gnedin et al. 2004: that of Blumenthal
    et al. 1986 on orbit-averaged radii, which contracts the halo less.
    Each shell keeps r M(r_bar), of the mass within its orbit-averaged
    radius r_bar = a0 r_vir (r / r_vir)^w: the dark matter within r'
    ends within r, with

        r' M(r_bar') / (1 - f_b) = r (M(r_bar') + M_b(r_bar))

    (Gnedin et al. 2011, Eqs. 2 and 7; the masses, f_b and v as in
    ContractionBlumenthal86), of the virial radius r_vir of their
    calibration (within which the mean density of the halo is 180 times
    the mean matter density). Its parameters: a0 and w, 0.85 and 0.8 by
    default (Gnedin et al. 2004). Gnedin et al. 2011 calibrate A0 = 1.6
    and w = 0.8 about r0 = 0.03 r_vir: here a0 = A0 0.03^(1 - w), about
    0.79.
    """

    @staticmethod
    def type() -> str:
        return 'gnedin04'

    @staticmethod
    def type_title() -> str:
        return 'Adiabatic contraction (Gnedin 2004)'

    def pdescs(self) -> dict[str, ParamDesc]:
        return dict(
            a0=ParamScalarDesc(
                title='Orbit-average scale',
                desc="the scale a0 of the orbit-averaged radii, r_bar = a0 "
                     "r_vir (r / r_vir)^w",
                min=0, min_exclusive=True, unit='', default=0.85),
            w=ParamScalarDesc(
                title='Orbit-average exponent',
                desc="the exponent w of the orbit-averaged radii, r_bar = "
                     "a0 r_vir (r / r_vir)^w",
                min=0, min_exclusive=True, unit='', default=0.8))

    def vcirc2(
            self,
            R: np.ndarray,
            halo_vcirc2: _VCirc2,
            baryons_mass: _Mass,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        return _contracted(
            R, halo_vcirc2, baryons_mass,
            _virial_radius(halo_vcirc2, context), params['a0'], params['w'])


class ContractionCautun20(Contraction):
    """
    The contraction of Cautun et al. 2020, fitted to simulations: the
    mass of the halo within each radius grows with that of the baryons.
    It is the mass of the halo within r times 0.45 + 0.38 (eta +
    1.16)^0.53 (their Eq. 11), eta = M_b (1 - f_b) / (f_b M) of the
    masses within the sphere of r of the halo before (of dark matter
    only, M = v^2 r / G) and of the baryons, f_b the cosmic baryon
    fraction of the cosmology of the galaxy (about 1 at eta = 1: baryons
    that follow the dark matter).
    """

    @staticmethod
    def type() -> str:
        return 'cautun20'

    @staticmethod
    def type_title() -> str:
        return 'Empirical contraction (Cautun 2020)'

    def takes_baryon_fraction(self) -> bool:
        return True

    def vcirc2(
            self,
            R: np.ndarray,
            halo_vcirc2: _VCirc2,
            baryons_mass: _Mass,
            params: ParamValues,
            context: MassContext
    ) -> np.ndarray:
        fraction = context.baryon_fraction
        # G M / r of both
        halo = halo_vcirc2(R)
        with np.errstate(divide='ignore', invalid='ignore'):
            baryons = G * baryons_mass(R) / R
            eta = baryons * (1 - fraction) / (fraction * halo)
            out = halo * (0.45 + 0.38 * (eta + 1.16) ** 0.53)
        out[R == 0] = 0
        return out


contraction_parser = TypedParser(Contraction, [
    ContractionBlumenthal86,
    ContractionGnedin04,
    ContractionCautun20], family='halo_contraction',
    family_title='Halo contraction')


class SIDMCore(NamedTuple):
    """
    The isothermal core of a halo of SIDM (see sidm_vcirc2): its radius
    r1 (kpc), its central density rho0 (Msun/kpc^3) and velocity
    dispersion v0 (km/s), and its mass (Msun) within radii below r1 (a
    function of the radii).
    """
    r1: float
    rho0: float
    v0: float
    mass: Callable[[np.ndarray], np.ndarray]


def sidm_vcirc2(
        R: np.ndarray,
        halo_vcirc2: _VCirc2,
        baryons_mass: _Mass,
        params: ParamValues
) -> np.ndarray:
    """
    Return the squared circular velocity ((km/s)^2) at the radii R (kpc;
    1-D) of a halo of self-interacting dark matter (SIDM; Kaplinghat et
    al. 2014, 2016; Jiang et al. 2023), of that of the halo before
    (after its contraction if it has one; Jiang et al. 2023 contract it
    as Gnedin et al. 2004), the mass of its baryons within spheres
    (functions of the radius) and the values of its parameters. Within
    the radius r1 where a particle of the halo has scattered once in the
    age of the halo,

        (4 / sqrt(pi)) rho(r1) v(r1) sigma_m age = 1

    (Jiang et al. 2023, Eq. 1; rho and v the density and the 1D velocity
    dispersion of the halo before, isotropic, of the Jeans equation in
    the potential of the halo and of the baryons), the dark matter is
    isothermal: rho = rho0 exp(-(Phi - Phi(0)) / v0^2) in the potential
    Phi of itself and of the baryons (Eq. 4-5), of rho0 and v0 such that
    its density and its mass match those of the halo before at r1 (the
    solution of the lower density: Elbert et al. 2018; Jiang et al.
    2023, Sect. 2.3). Outside r1, it is the halo before. A halo of a
    large sigma_m or age, or of massive and compact baryons, has no such
    core: it has collapsed, which this model does not follow (Jiang et
    al. 2023, Sect. 5.2). The baryons are taken spherical, of their mass
    within spheres (as the contractions take them; Jiang et al. 2023
    take a Hernquist sphere). Without scatterings within the age, the
    halo is that before. (Jiang et al. 2023 take v from a Dekel-Zhao
    profile fitted to the halo before, of dark matter alone, for speed.)

    Its parameters (SIDM_PDESCS): 'sigma_m', the cross-section per unit
    mass (cm^2/g), and 'age', the age of the halo (Gyr). The core is
    integrated by Runge-Kutta in ln r (steps of 0.05, from 1e-4 r1, to
    some 1e-6) and matched by Newton iterations (to 1e-10, from a grid
    search of the lowest density that matches); some 0.05 s.

    Parameters
    ----------
    R : ndarray
        The radii (kpc; 1-D).
    halo_vcirc2 : Callable
        The squared circular velocity of the halo before, of the radius.
    baryons_mass : Callable
        The mass of the baryons within spheres, of the radius.
    params : ParamValues
        The values of the parameters of the halo.

    Returns
    -------
    ndarray
        The squared circular velocity ((km/s)^2).

    Raises
    ------
    ModelEvaluationError
        If the halo scatters at every radius (to 1e4 kpc), or its core
        has collapsed.
    """
    out = halo_vcirc2(R)
    core = sidm_core(halo_vcirc2, baryons_mass, params)
    if core is not None:
        inside = (R > 0) & (R < core.r1)
        out[inside] = G * core.mass(R[inside]) / R[inside]
    return out


def sidm_core(
        halo_vcirc2: _VCirc2,
        baryons_mass: _Mass,
        params: ParamValues
) -> SIDMCore | None:
    """
    Return the isothermal core of a halo of SIDM (see sidm_vcirc2 for
    the arguments); None without scatterings within the age of the halo,
    or if it is already uniform where it scatters.

    Parameters
    ----------
    halo_vcirc2, baryons_mass, params
        See sidm_vcirc2.

    Returns
    -------
    SIDMCore or None
        The core, if any.

    Raises
    ------
    ModelEvaluationError
        If the halo scatters at every radius (to 1e4 kpc), or its core
        has collapsed.
    """
    rate = (4 / np.sqrt(np.pi) * params['sigma_m'] * _SIGMA_UNIT
            * params['age'] * _TIME_UNIT)
    return _sidm_core(halo_vcirc2, baryons_mass, rate)


def _sidm_core(
        before: _VCirc2,
        baryons_mass: _Mass,
        rate: float
) -> SIDMCore | None:
    """
    Return the isothermal core of SIDM of a halo (see sidm_vcirc2), of
    the squared circular velocity of the halo before, the mass of the
    baryons within spheres and rate = (4 / sqrt(pi)) sigma_m age
    (kpc^3/Msun / (km/s)); None without scatterings within the age, or
    if the halo is already uniform where it scatters.

    Raises
    ------
    ModelEvaluationError
        If the halo scatters at every radius of the grid, or its core
        has collapsed.
    """
    radii = _SIDM_RADII
    lnr = np.log(radii)
    mass = scipy.interpolate.CubicSpline(lnr, before(radii) * radii / G)
    baryons = baryons_mass(radii)
    density = mass(lnr, 1) / (4 * np.pi * radii ** 3)
    # Rho v^2 = int_r^inf rho G (M + M_b) / r'^2 dr', in ln r'
    integrand = density * G * (mass(lnr) + baryons) / radii
    pressure = scipy.integrate.cumulative_trapezoid(
        integrand[::-1], -lnr[::-1], initial=0)[::-1]
    with np.errstate(invalid='ignore', divide='ignore'):
        dispersion = np.sqrt(pressure / density)
    scatterings = rate * density * dispersion
    # r1: the outermost radius of one scattering in the age
    once = np.flatnonzero(scatterings >= 1)
    if once.size == 0:
        return None
    last = once[-1]
    if last + 1 == radii.size:
        raise ModelEvaluationError(
            "the halo scatters within its age at every radius: it has no "
            "SIDM core of an outer halo")
    t = np.log(scatterings[last]) / np.log(
        scatterings[last] / scatterings[last + 1])
    ln_r1 = lnr[last] + t * (lnr[last + 1] - lnr[last])
    r1 = float(np.exp(ln_r1))
    rho1 = float(np.exp(np.interp(ln_r1, lnr, np.log(density))))
    mass1 = float(mass(ln_r1))
    if mass1 < (1 + _SIDM_UNIFORM) * 4 * np.pi / 3 * rho1 * r1 ** 3:
        return None
    core = _IsothermalCore(r1, baryons_mass, _SIDM_STEP)
    x, ln_v0 = _sidm_match(
        core, _IsothermalCore(r1, baryons_mass, _SIDM_SEARCH_STEP),
        rho1, mass1)
    rho0, v0 = rho1 * np.exp(x), np.exp(ln_v0)
    return SIDMCore(
        r1, float(rho0), float(v0), core.mass_function(rho0, v0))


class _IsothermalCore:
    """
    The isothermal cores of SIDM to the radius r1 in the potential of
    the baryons (of their mass within spheres): the depth of the
    potential and their mass within the radii, of their central density
    rho0 and velocity dispersion v0 (arrays of several), by Runge-Kutta
    in ln r, in steps of about the given one.
    """

    def __init__(self, r1: float, baryons_mass: _Mass, step: float):
        nsteps = int(np.ceil(-np.log(_SIDM_START) / step))
        # The radii of the steps and of their middles
        self.radii = r1 * np.exp(np.linspace(
            np.log(_SIDM_START), 0, 2 * nsteps + 1))
        self.baryons = baryons_mass(self.radii)
        self.step = -np.log(_SIDM_START) / nsteps

    def integrate(
            self, rho0: np.ndarray, v0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return y = (Phi(r1) - Phi(0)) / v0^2, by which the density at r1
        is rho0 exp(-y), and the masses within the radii of the steps
        (one row each) of cores of rho0 and v0.
        """
        r, mb = self.radii, self.baryons

        def slopes(
                i: int, y: np.ndarray, m: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            # y = (Phi - Phi(0)) / v0^2, m the mass of the core
            return (G * (m + mb[i]) / (r[i] * v0 ** 2),
                    4 * np.pi * r[i] ** 3 * rho0 * np.exp(-y))

        # Uniform within the first radius: Phi - Phi(0) = G M / (2 r)
        m = 4 * np.pi / 3 * rho0 * r[0] ** 3
        y = G * (m + mb[0]) / (2 * r[0] * v0 ** 2)
        masses = [m]
        h = self.step
        for i in range(0, r.size - 1, 2):
            k1 = slopes(i, y, m)
            k2 = slopes(i + 1, y + h / 2 * k1[0], m + h / 2 * k1[1])
            k3 = slopes(i + 1, y + h / 2 * k2[0], m + h / 2 * k2[1])
            k4 = slopes(i + 2, y + h * k3[0], m + h * k3[1])
            y = y + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            m = m + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            masses.append(m)
        return y, np.array(masses)

    def mass_function(
            self, rho0: float, v0: float
    ) -> Callable[[np.ndarray], np.ndarray]:
        """
        Return the mass within the radii (< r1) of the core of rho0 and
        v0: uniform within the first step, interpolated in ln r beyond.
        """
        _, masses = self.integrate(np.array([rho0]), np.array([v0]))
        steps = self.radii[::2]
        spline = scipy.interpolate.CubicSpline(
            np.log(steps), np.log(masses[:, 0]))

        def mass(R: np.ndarray) -> np.ndarray:
            return np.where(
                R < steps[0], 4 * np.pi / 3 * rho0 * R ** 3,
                np.exp(spline(np.log(np.maximum(R, steps[0])))))

        return mass


def _sidm_match(
        core: _IsothermalCore,
        search: _IsothermalCore,
        rho1: float,
        mass1: float
) -> tuple[float, float]:
    """
    Return x = ln(rho0 / rho1) and ln v0 of the isothermal core whose
    density and mass at r1 are those of the halo before (rho1, mass1),
    of the lowest rho0 that matches.

    The density at r1 gives v0 for each x: v0^2 x is the depth of the
    potential, Phi(r1) - Phi(0), that of the baryons plus that of the
    core, which is between those of uniform spheres of rho1 and of rho0.
    The mass at r1 then grows with x, from that of a uniform sphere of
    rho1 (x = 0; below mass1, as the density of a halo falls with the
    radius) to a peak. Either it reaches mass1 before the peak, or the
    core has collapsed: the isothermal cores beyond are not those of
    halos (Jiang et al. 2023, Sect. 5.2).

    The core is found on a grid of x, of the coarser steps of search,
    and refined by Newton iterations of core.

    Raises
    ------
    ModelEvaluationError
        If the core has collapsed.
    """
    r1 = core.radii[-1]
    uniform_mass = 4 * np.pi / 3 * rho1 * r1 ** 3
    uniform_depth = G * uniform_mass / (2 * r1)
    baryons_depth = search.integrate(np.zeros(1), np.ones(1))[0][0]

    def density_misfit(ln_depth: np.ndarray, x: np.ndarray) -> np.ndarray:
        return x - search.integrate(
            rho1 * np.exp(x), np.sqrt(np.exp(ln_depth) / x))[0]

    x, spacing = np.linspace(
        0, -2 * np.log(_SIDM_START), _SIDM_DENSITIES, retstep=True)
    # The bounds of the depth (one value at x = 0, where v0 is
    # infinite), with a margin for the errors of the integration
    low = np.log(baryons_depth + uniform_depth)
    high = np.log(baryons_depth + uniform_depth * np.exp(x[1:]))
    ln_depth = np.append(low, elementwise.find_root(
        density_misfit, (low - 0.01, high + 0.01), args=(x[1:],),
        tolerances=dict(xatol=1e-8)).x)
    v0 = np.append(np.inf, np.sqrt(np.exp(ln_depth[1:]) / x[1:]))
    mass = search.integrate(rho1 * np.exp(x), v0)[1][-1]
    # Relative to the uniform sphere, whose mass is known: the errors of
    # the coarse steps cancel
    misfit = np.log(mass / mass[0] * uniform_mass / mass1)
    # The first interval where the mass reaches mass1, or falls
    ends = np.flatnonzero((misfit[1:] >= 0) | (np.diff(misfit) < 0))
    if ends.size == 0 or misfit[ends[0] + 1] < 0:
        raise ModelEvaluationError(_SIDM_COLLAPSED)
    j = ends[0]
    t = misfit[j] / (misfit[j] - misfit[j + 1])
    x0 = x[j] + t * spacing
    depth0 = ln_depth[j] + t * (ln_depth[j + 1] - ln_depth[j])
    point = np.array([x0, (depth0 - np.log(x0)) / 2])
    # Newton, of the Jacobian by forward differences, in one
    # integration; it leaves the interval only where the core merges
    # with those beyond the peak: where it collapses
    h = 1e-6
    for _ in range(_SIDM_ITERATIONS):
        x = point[0] + np.array([0, h, 0])
        y, masses = core.integrate(
            rho1 * np.exp(x), np.exp(point[1] + np.array([0, 0, h])))
        f = np.array([x - y, np.log(masses[-1] / mass1)])
        jacobian = (f[:, 1:] - f[:, :1]) / h
        step = np.linalg.solve(jacobian, -f[:, 0])
        point = point + step
        if np.max(np.abs(step)) < _SIDM_TOLERANCE:
            return float(point[0]), float(point[1])
        if abs(point[0] - x0) > spacing:
            break
    raise ModelEvaluationError(_SIDM_COLLAPSED)


def _virial_radius(halo_vcirc2: _VCirc2, context: MassContext) -> float:
    """
    Return the virial radius (kpc) of a halo (of its squared circular
    velocity before its response): that within which its mean density,
    3 v^2 / (4 pi G r^2), is 180 times the mean matter density of the
    epoch of the galaxy (_VIRIAL), by bisection in ln r.

    Raises
    ------
    ModelEvaluationError
        If the halo is not that dense anywhere in _VIRIAL_RANGE, or
        denser everywhere (at the values of its parameters).
    """
    target = _VIRIAL.density(context)

    def excess(x: float) -> float:
        r = np.exp(x)
        mean = 3 * float(halo_vcirc2(np.array([r]))[0]) \
            / (4 * np.pi * G * r ** 2)
        return mean - target
    lo, hi = _VIRIAL_RANGE
    if not excess(lo) > 0 > excess(hi):
        raise ModelEvaluationError(
            f"the halo has no virial radius (of the overdensity {_VIRIAL}) "
            f"between {np.exp(lo):g} and {np.exp(hi):g} kpc, which its "
            f"contraction takes")
    for _ in range(_VIRIAL_BISECTIONS):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return float(np.exp((lo + hi) / 2))


def _contracted(
        R: np.ndarray,
        halo_vcirc2: _VCirc2,
        baryons_mass: _Mass,
        r_vir: float,
        a0: float = 1.0,
        w: float = 1.0
) -> np.ndarray:
    """
    Return the squared circular velocity at the radii R of a halo
    contracted adiabatically by baryons, of the virial radius r_vir, of
    the orbit-averaged radii r_bar = a0 r_vir (r / r_vir)^w (Gnedin et
    al. 2004; r_bar = r, a0 = w = 1: Blumenthal et al. 1986): the dark
    matter within r' ends within r, with r' M(r_bar') / (1 - f_b) =
    r (M(r_bar') + M_b(r_bar)), of the masses within spheres of the halo
    before (M = v^2 r / G, of halo_vcirc2) and of the baryons
    (baryons_mass), functions of the radius, and the share of the
    baryons in the mass within r_vir, f_b = M_b / (M_b + M) there: at
    R = r, v^2 = G M(r') / R. Within r_vir only, where f_b is defined;
    beyond it, as before (there the equation would take the baryons that
    never fell in for gone and expand the halo; at r_vir it gives the
    halo before, to some 0.1% of v where r_bar is not r).
    """
    out = np.zeros_like(R)
    beyond = R >= r_vir
    out[beyond] = halo_vcirc2(R[beyond])
    valid = (R > 0) & ~beyond
    r = R[valid]

    def averaged(x: np.ndarray) -> np.ndarray:
        return a0 * r_vir * (x / r_vir) ** w

    def halo_mass(x: np.ndarray) -> np.ndarray:
        # G M, as that of the baryons
        return halo_vcirc2(x) * x
    baryons = G * baryons_mass(averaged(r))
    virial = np.array([r_vir])
    halo_vir = float(halo_mass(virial)[0])
    baryons_vir = G * float(baryons_mass(virial)[0])
    keep = 1 - baryons_vir / (baryons_vir + halo_vir)
    lo = np.log(r) - _CONTRACTION_RANGE
    hi = np.log(r) + _CONTRACTION_RANGE
    for _ in range(_CONTRACTION_BISECTIONS):
        mid = (lo + hi) / 2
        x = np.exp(mid)
        halo = halo_mass(averaged(x))
        inside = x * halo / keep < r * (halo + baryons)
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    out[valid] = halo_mass(np.exp((lo + hi) / 2)) / r
    return out
