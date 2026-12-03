"""
Physical constants, as plain floats in the units that the library
computes in (from astropy, once): numpy code takes floats, not
quantities.

The speeds of light say their units in their names. G is in those of
the gravity of the library: masses in Msun, lengths in kpc and speeds
in km/s (densities in Msun/kpc^3, potentials in (km/s)^2 and forces
per unit mass in (km/s)^2/kpc).
"""

import astropy.constants
import astropy.units


__all__ = [
    'ARCSEC_PER_RADIAN',
    'C_KMS',
    'C_MS',
    'G'
]


# The speed of light (km/s and m/s)
C_KMS = float(astropy.constants.c.to_value('km/s'))
C_MS = float(astropy.constants.c.to_value('m/s'))

# The gravitational constant (kpc (km/s)^2 / Msun)
G = float(astropy.constants.G.to_value('kpc km2 / (s2 solMass)'))

ARCSEC_PER_RADIAN = float(astropy.units.rad.to(astropy.units.arcsec))
