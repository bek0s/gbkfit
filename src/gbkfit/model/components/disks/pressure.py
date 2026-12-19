"""
How the rotation of a disk is corrected for the pressure of its gas
(the option pressure_support of a disk; see PressureSupport).
"""

import abc
from typing import Any

from gbkfit.config import TypedParser, TypedSerializable


__all__ = [
    'PressureSupport',
    'PressureSupportJeans',
    'pressure_support_parser'
]


class PressureSupport(TypedSerializable, abc.ABC):
    """
    How the rotation of a disk is corrected for its pressure (the option
    pressure_support of a disk): that of its velocity trait 'mass' in
    the gravity of its galaxy (see traits.VPTraitMass), or without it,
    the sum of its tangential velocity traits, taken as a fitted
    circular velocity v_c, at each point
    sign(v_c) sqrt(max(0, v_c^2 + P)), P the support at its midplane at
    its subnodes, linear between them (the rotation that the kernels
    draw). It takes the density of the disk, or that of its fluid, the
    mass disks of its option fluid, whose densities add up (e.g. its
    atomic and its molecular gas), with the dispersion of the disk. A
    disk whose dispersion is not isotropic (see traits) takes the Jeans
    equation of its velocity ellipsoid,

        v^2 = v_c^2 + (R / rho) d(rho sigma_R^2)/dR
              + sigma_R^2 - sigma_phi^2.

    The dispersion is that of its dispersion traits, with that of its
    vertical equilibrium in quadrature, if any
    (see traits.DispersionEquilibrium); the azimuthal means are those of
    mass.SurfaceComponent, and the derivative is by the second-order
    three-point formula on the rings; NaN without density
    (see _profiles.pressure_support).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())


class PressureSupportJeans(PressureSupport):
    """
    The pressure support of an isotropic gas at the midplane of its
    disk, the radial Jeans equation:
    v^2 = v_c^2 + (R / rho) d(rho sigma^2)/dR, with the azimuthal means
    of the density rho at the midplane and of rho sigma^2, sigma its
    velocity dispersion at the midplane. The density is that of its
    fluid at their midplane, if it has one (as DysmalPy's pressure
    support of type 3), or of the disk: its density traits times its
    density height traits at z = 0; of a thin disk, its density traits,
    the equation of a thin disk, times the density at its midplane per
    unit surface density of its vertical equilibrium, if any
    (see traits.RHTraitEquilibrium). A thin disk in the equilibrium
    'sheet' is then the disk whose thickness its own gravity sets,
    rho ~ Sigma^2 / sigma^2, so that
    v^2 = v_c^2 + 2 sigma^2 dln Sigma / dln R for an axisymmetric disk
    of a uniform dispersion (Burkert et al. 2010; DysmalPy's pressure
    support of types 1 and 2, for an exponential and a Sersic Sigma).
    See PressureSupport.

    References
    ----------
    Burkert, A., et al. 2010, ApJ, 725, 2324
    """

    @staticmethod
    def type() -> str:
        return 'jeans'

    @staticmethod
    def type_title() -> str:
        return 'Jeans equation'


pressure_support_parser = TypedParser(
    PressureSupport, [PressureSupportJeans], family='pressure_support',
    family_title='Pressure support')
