"""
The spiral density waves in the gas of disks: their option (Spiral),
and their density (RPTraitSpiral) and velocity (VPTraitSpiral) traits,
which share it (see SpiralWave).

References
----------
Binney J., Tremaine S., 2008, Galactic Dynamics, 2nd ed., Princeton
University Press (ch. 6, the linear theory of tightly wound arms)
Davies R. I. et al., 2009, ApJ 702, 114
"""

import dataclasses
from collections.abc import Sequence
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

import numpy as np
import scipy.integrate
from pydantic import PositiveInt

from gbkfit.config import Choices, check_options
from gbkfit.params.pdescs import ParamDesc, ParamScalarDesc, ParamVectorDesc
from .base import RPTrait, VPTraitPlanar, WaveInput
from .density import harmonic_cloud_flux, nodewise_log_slope
from .options import TraitOption


__all__ = [
    'RPTraitSpiral',
    'Spiral',
    'SpiralWavenumber',
    'SpiralWinding',
    'VPTraitSpiral'
]


# Their uids in the native kernels: of the density (of densities alone,
# from 201: see images for the other) and of the velocities (see
# velocity for the others)
RPT_UID_SPIRAL = 201
VPT_UID_SPIRAL = 215

# The options of the winding and of the wavenumber of a spiral density
# wave (see Spiral)
SpiralWinding: TypeAlias = Annotated[
    Literal['trailing', 'leading'],
    Choices(trailing='Trailing arms', leading='Leading arms')]
SpiralWavenumber: TypeAlias = Annotated[
    Literal['dispersion', 'given'],
    Choices(dispersion='From the dispersion relation', given='Given (k)')]

# The titles, the descriptions and the units of the tables of the spiral
# density waves, by name (see WaveInput, and the method wave of the
# spiral traits); the unit of the density is that of its component
# (see RPTrait.amplitudes)
_SPIRAL_TABLES = dict(
    a=('Density amplitude',
       'the amplitude of the density of the wave, e Sigma_0', None),
    ar=('Radial amplitude',
        'the amplitude of the radial velocity of the wave', 'km/s'),
    at=('Tangential amplitude',
        'the amplitude of the tangential velocity of the wave', 'km/s'),
    f=('Radial phase', 'the phase f of the arms, the integral of k', 'rad'))


@dataclasses.dataclass(frozen=True)
class Spiral(TraitOption):
    """
    A spiral density wave of m arms (the option order) in the gas of a
    disk: the options, parameters and wavenumber of the spiral traits
    (see VPTraitSpiral and RPTraitSpiral).

    The wave is the response of a gas of the sound speed c to a
    perturbation of the relative density e (epsilon) rotating at the
    pattern speed o (Omega_p), in the rotation V(R) of the disk, in the
    linear theory of tightly wound arms (Davies et al. 2009, appendix).
    Its density is e rho_0 cos(phi), phi = m (theta - p) - f(R), which
    peaks on the arms m (theta - p) = f(R) + 2 pi n: f(R) is the
    integral from the first node of the radial wavenumber k = df/dR of
    the arms, whose azimuth changes outwards by k / m (radians per
    arcsec). Omega = V / R and kappa^2 = 2 (V / R) (dV/dR + V / R) are
    the angular and the epicyclic frequency of the rotation.

    k follows from the dispersion relation of a gas without its own
    gravity (the option wavenumber 'dispersion', the default),
    k^2 c^2 = m^2 (Omega - o)^2 - kappa^2: there is no wave where
    k^2 < 0 (between the Lindblad resonances,
    m^2 (Omega - o)^2 < kappa^2), where the disk does not rotate, and at
    its centre. The arms trail (the option winding 'trailing', the
    default) or lead ('leading') the rotation of the disk: their outer
    parts lag behind it or run ahead of it, k of the sign of -Omega or
    of Omega (theta increases in the direction of a positive rotation).
    Or k is given (the wavenumber 'given'), of any shape: a node-wise
    parameter at the subnodes (e.g. a formula of them:
    k = -m / (R tan(a)) winds trailing arms of the pitch angle a into a
    logarithmic spiral in a positive rotation), whose sign winds the
    arms; there is no wave at the centre.

    The rotation V(R) is that of the disk at its midplane (the azimuthal
    mean of the sum of its tangential velocity traits, parametric or
    'mass'), which the dispersion relation and the velocities of the
    wave take: the disk must then have tangential velocity traits. Its
    galaxy computes the tables of the wave at each evaluation, at the
    subnodes of the disk, with dV/dR by the second-order three-point
    formula and f by the trapezoid rule; they are interpolated linearly
    between them, so that the subnodes must follow f where the arms wind
    tightly (rstep). The density and the velocities of one wave are two
    traits, which share its parameters (e.g. tied by expressions,
    'disk_vpt2_p': 'disk_rpt2_p').

    Its parameters: p (degrees), the azimuth of the arms where f = 0; c
    (km/s, positive), with the wavenumber of the dispersion relation; e;
    o (km/s per arcsec, positive in the direction of a positive
    rotation), with the wavenumber of the dispersion relation or for the
    velocities; and k (1/arcsec, node-wise at the subnodes), with a
    given wavenumber. The tables of the wave are not parameters
    (see WaveInput).

    Raises
    ------
    ValueError
        If a given wavenumber has a winding.
    """
    order: int
    winding: str | None = None
    wavenumber: str = 'dispersion'

    # The pattern speed o: a parameter of the wavenumber of the
    # dispersion relation, and of the velocities of the wave
    PATTERN_SPEED: ClassVar[ParamScalarDesc] = ParamScalarDesc(
        title='Pattern speed',
        desc='the angular speed of the arms, positive in the direction of '
             'a positive rotation',
        unit='km / (s arcsec)', default=0)

    def __post_init__(self) -> None:
        if self.wavenumber == 'given' and self.winding is not None:
            raise ValueError(
                "a given wavenumber winds the arms by its sign: winding is "
                "for the wavenumber of the dispersion relation")

    def dump(self) -> dict[str, Any]:
        info: dict[str, Any] = dict(order=self.order)
        if self.wavenumber != 'dispersion':
            info['wavenumber'] = self.wavenumber
        if self.winding not in (None, 'trailing'):
            info['winding'] = self.winding
        return info

    def consts(self) -> tuple[float, ...]:
        """Return its constant that the kernels read: its order."""
        return (self.order,)

    def params_sm(self) -> dict[str, ParamDesc]:
        """
        Return its parameters that are not node-wise, p first (the
        kernels read it there): c and o with the wavenumber of the
        dispersion relation, which takes them (see PATTERN_SPEED, for a
        trait that takes o otherwise).
        """
        dispersion = self.wavenumber == 'dispersion'
        # m arms: the pattern repeats every 360 / m degrees
        params = dict(p=ParamScalarDesc(
            title='Arm azimuth', desc='the azimuth of the arms where f = 0',
            unit='deg', default=0, period=360 / self.order))
        if dispersion:
            params['c'] = ParamScalarDesc(
                title='Sound speed', desc='the sound speed of the gas',
                min=0, min_exclusive=True, unit='km/s', default=10)
        params['e'] = ParamScalarDesc(
            title='Relative amplitude',
            desc='the amplitude of the density of the wave, relative to '
                 'that of the disk', unit='', default=0.1)
        if dispersion:
            params['o'] = self.PATTERN_SPEED
        return params

    def params_rnw(
            self, tables: Sequence[str], nnodes: int
    ) -> dict[str, ParamDesc]:
        """
        Return its node-wise parameters: its tables (see WaveInput),
        first (the kernels read them there), and k
        with a given wavenumber.
        """
        params = {
            name: ParamVectorDesc(
                nnodes, title=_SPIRAL_TABLES[name][0],
                desc=_SPIRAL_TABLES[name][1], unit=_SPIRAL_TABLES[name][2],
                default=0)
            for name in tables}
        if self.wavenumber == 'given':
            params['k'] = ParamVectorDesc(
                nnodes, title='Radial wavenumber',
                desc='the radial wavenumber of the arms, whose sign winds '
                     'them', unit='1 / arcsec', default=1)
        return params

    def wavenumber_at(
            self,
            r: np.ndarray,
            v: np.ndarray,
            dv: np.ndarray,
            params: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return Omega, kappa^2 and k of the wave at the radii r (arcsec,
        increasing: the subnodes of its disk), in the rotation v of its
        disk there (km/s) of the derivative dv (km/s per arcsec), for
        the values of its parameters (c and o, or k), and where there is
        a wave (k is 0 elsewhere).
        """
        r = np.asarray(r, dtype=float)
        rotating = (r > 0) & (v != 0)
        omega = np.divide(v, r, out=np.zeros_like(r), where=rotating)
        kappa2 = 2 * omega * (dv + omega)
        if self.wavenumber == 'given':
            waves = r > 0
            k = np.where(waves, np.asarray(params['k'], dtype=float), 0)
            return omega, kappa2, k, waves
        m = self.order
        c, o = float(params['c']), float(params['o'])
        k2 = (m ** 2 * (omega - o) ** 2 - kappa2) / c ** 2
        waves = rotating & (k2 > 0)
        sense = 1 if self.winding == 'leading' else -1
        k = sense * np.sign(omega) * np.sqrt(np.where(waves, k2, 0))
        return omega, kappa2, k, waves

    @staticmethod
    def phase(r: np.ndarray, k: np.ndarray) -> np.ndarray:
        """
        Return f, the integral of k from the first of the radii r
        (arcsec, increasing) to each, by the trapezoid rule.
        """
        return scipy.integrate.cumulative_trapezoid(k, r, initial=0)


class SpiralWave:
    """
    What the density and the velocity traits of a spiral density wave
    share (see Spiral, the option they hold): their options and type,
    their sampling, their constants (the order of the wave, and the
    number of its parameters that are not node-wise, after which the
    kernels read its tables), and its node-wise parameters.

    Parameters
    ----------
    order : int
        The number m of arms, at least 1.
    winding : str, optional
        How the arms wind with the wavenumber of the dispersion
        relation: 'trailing' (the default) or 'leading'.
    wavenumber : str, optional
        Where the wavenumber comes from: 'dispersion' (the dispersion
        relation, the default) or 'given' (the parameter k).
    name : str, optional
        Its name, which prefixes its parameters (see Trait).

    Raises
    ------
    ValueError
        If an option is not valid.
    """

    config_titles = dict(
        order='Arms',
        winding='Winding',
        wavenumber='Wavenumber')
    config_start = dict(order=2)

    @staticmethod
    def type() -> str:
        return 'spiral'

    @staticmethod
    def type_title() -> str:
        return 'Spiral density wave'

    def __init__(
            self,
            order: PositiveInt,
            winding: SpiralWinding | None = None,
            wavenumber: SpiralWavenumber = 'dispersion',
            name: str | None = None
    ):
        check_options(SpiralWave.__init__, locals())
        super().__init__(Spiral(order, winding, wavenumber), name=name)

    def sampling(self) -> str:
        return 'subrings'

    def consts(self) -> tuple[float, ...]:
        nparams_sm = sum(desc.size() for desc in self.params_sm().values())
        return self._option(Spiral).order, nparams_sm

    def params_rnw(self, nnodes: int) -> dict[str, ParamDesc]:
        return self._option(Spiral).params_rnw(
            self.from_galaxy().params, nnodes)


class RPTraitSpiral(SpiralWave, RPTrait):
    """
    The density of a spiral density wave in a disk:
    e Sigma_0(R) cos(phi), Sigma_0 the density of the disk without its
    waves. It is as DysmalPy's SpiralDensityWave with light (see
    Spiral): Sigma_0 is the azimuthal mean of the sum of the other
    density polar traits of the disk, and the density is 0 where there
    is no wave. It is negative between the arms (with e <= 1, the
    density of the disk stays positive), and its azimuthal mean is 0, so
    that the gravity of its galaxy does not take it. Its velocities are
    the velocity trait 'spiral' (see VPTraitSpiral). The Monte Carlo
    disks draw its clouds as those of a harmonic in each ring (see
    RPTraitNWHarmonic), of the phase f of the ring. With a given
    wavenumber, it does not take the rotation of its disk (e.g. the arms
    of an image).
    """

    @staticmethod
    def uid() -> int:
        return RPT_UID_SPIRAL

    def axisymmetric(self) -> bool:
        return False

    def takes_rotation(self) -> bool:
        """
        Check whether the wave takes the rotation of its disk: with the
        wavenumber of the dispersion relation (see Spiral).
        """
        return self._option(Spiral).wavenumber == 'dispersion'

    def params_sm(self) -> dict[str, ParamDesc]:
        return self._option(Spiral).params_sm()

    def from_galaxy(self) -> WaveInput:
        return WaveInput(('a', 'f'))

    def wave(
            self,
            r: np.ndarray,
            v: np.ndarray,
            dv: np.ndarray,
            density: np.ndarray | None,
            params: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """
        Return the tables of the wave (see Spiral.wavenumber_at),
        in the density of its disk without its waves at the radii r
        (density): its amplitude ('a', e Sigma_0, 0 where there is no
        wave) and f ('f', radians), by name.
        """
        _, _, k, waves = self._option(Spiral).wavenumber_at(r, v, dv, params)
        return dict(
            a=np.where(waves, float(params['e']) * density, 0),
            f=Spiral.phase(r, k))

    def has_analytical_integral(self) -> bool:
        return False

    def cloud_flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> np.ndarray:
        return harmonic_cloud_flux(
            self, params, subrnodes, edge, self._option(Spiral).order)

    def flux(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray,
            edge: float
    ) -> float:
        # Its arms and the gaps between them cancel around each circle
        return 0.0

    def _log_slope(
            self, params: dict[str, np.ndarray], subrnodes: np.ndarray
    ) -> float:
        return nodewise_log_slope(params['a'], subrnodes)


class VPTraitSpiral(SpiralWave, VPTraitPlanar):
    """
    The velocities of a spiral density wave in the gas of a disk, radial
    and tangential. They are v_R = e m (Omega - o) / k cos(phi) and v_t
    = -e kappa^2 / (2 k Omega) sin(phi) (see Spiral), those of the
    linearised continuity and Euler equations of tightly wound arms with
    the phase phi = m (theta - p) - f; 0 where there is no wave, where k
    is 0 or where the disk does not rotate. Inside corotation, the gas
    flows inwards along trailing arms. DysmalPy's SpiralDensityWave
    (after Davies et al. 2009, eqs. A10 and A11) takes the same phase
    with the opposite signs, which do not satisfy the continuity
    equation with it. Towards the edges of the radii of a wave of the
    dispersion relation, k tends to 0 and the velocity grows without
    bound (|v_R| = e c / |eta|, eta = k c / (m |Omega - o|)): the linear
    theory does not hold there. Its density is the density trait
    'spiral' (see RPTraitSpiral).
    """

    @staticmethod
    def uid() -> int:
        return VPT_UID_SPIRAL

    def takes_rotation(self) -> bool:
        """
        Check whether the wave takes the rotation of its disk: always,
        as its velocities do (see Spiral).
        """
        return True

    def params_sm(self) -> dict[str, ParamDesc]:
        return self._option(Spiral).params_sm() | dict(
            o=Spiral.PATTERN_SPEED)

    def from_galaxy(self) -> WaveInput:
        return WaveInput(('ar', 'at', 'f'))

    def wave(
            self,
            r: np.ndarray,
            v: np.ndarray,
            dv: np.ndarray,
            density: np.ndarray | None,
            params: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """
        Return the tables of the wave (see Spiral.wavenumber_at; it does
        not take the density): the amplitudes of its radial and
        tangential velocities ('ar' and 'at', km/s; v_R = ar cos(phi)
        and v_t = at sin(phi)) and f ('f', radians), by name.
        """
        spiral = self._option(Spiral)
        m, e, o = spiral.order, float(params['e']), float(params['o'])
        omega, kappa2, k, waves = spiral.wavenumber_at(r, v, dv, params)
        moving = waves & (k != 0) & (omega != 0)
        return dict(
            ar=np.divide(
                e * m * (omega - o), k, out=np.zeros_like(k), where=moving),
            at=np.divide(
                -e * kappa2, 2 * k * omega, out=np.zeros_like(k),
                where=moving),
            f=Spiral.phase(r, k))
