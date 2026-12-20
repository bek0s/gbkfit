"""
The cosmology of a setup: the background universe of the epochs of its
galaxies, of their distances given by their redshifts and of the
quantities of their mass and gravity that depend on it (e.g. the
overdensities that define the masses of halos). It is a published one
(a realization of astropy: Planck18 by default) or a flat Lambda-CDM
one of given parameters.

A galaxy evaluated on its own, without a setup (e.g. to preview it),
takes the cosmology by default (DEFAULT).
"""

import abc
from typing import Annotated, Any, Literal, TypeAlias

import astropy.cosmology
import numpy as np
from annotated_types import Gt, Le

from gbkfit.config import (
    Choices, TypedParser, TypedSerializable, Unit, check_options)
from gbkfit.constants import C_KMS, G


__all__ = [
    'DEFAULT',
    'Cosmology',
    'CosmologyFlatLambdaCDM',
    'CosmologyPublished',
    'DistanceMpc',
    'cosmology_parser'
]


# A distance (e.g. of a galaxy), in Mpc
DistanceMpc: TypeAlias = Annotated[float, Gt(0), Unit('Mpc')]

_PUBLISHED = tuple(astropy.cosmology.realizations.available)

# The titles of the published cosmologies (of those astropy may add,
# their names)
_TITLES = dict(
    WMAP1='WMAP 1-year',
    WMAP3='WMAP 3-year',
    WMAP5='WMAP 5-year',
    WMAP7='WMAP 7-year',
    WMAP9='WMAP 9-year',
    Planck13='Planck 2013',
    Planck15='Planck 2015',
    Planck18='Planck 2018')

# The option of a published cosmology
_Published: TypeAlias = Annotated[Literal[_PUBLISHED], Choices({
    name: _TITLES.get(name, name) for name in _PUBLISHED})]


class Cosmology(TypedSerializable, abc.ABC):
    """
    A cosmology: the quantities of the background universe at the epochs
    of galaxies (their redshifts), those of a cosmology of astropy
    (see astropy_cosmology).
    """

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    @abc.abstractmethod
    def astropy_cosmology(self) -> astropy.cosmology.FLRW:
        """Return the cosmology of astropy that it is."""

    def h(self) -> float:
        """
        Return its Hubble constant in units of 100 km/s/Mpc.

        Returns
        -------
        float
            The Hubble constant over 100 km/s/Mpc.
        """
        return float(self.astropy_cosmology().h)

    def angular_diameter_distance(self, redshift: float) -> float:
        """
        Return the angular diameter distance at a redshift.

        Parameters
        ----------
        redshift : float
            The redshift.

        Returns
        -------
        float
            The distance (Mpc).
        """
        return float(self.astropy_cosmology().angular_diameter_distance(
            redshift).to_value('Mpc'))

    def angular_diameter_distance_between(
            self, near: float, far: float
    ) -> float:
        """
        Return the angular diameter distance between two redshifts: of a
        length at the far one, seen from the near one (e.g. D_ls, of a
        source seen from a lens).

        Parameters
        ----------
        near, far : float
            The redshifts.

        Returns
        -------
        float
            The distance (Mpc).

        Raises
        ------
        ValueError
            If near is beyond far.
        """
        if near > far:
            raise ValueError(
                f"the near redshift ({near}) is beyond the far one ({far})")
        return float(self.astropy_cosmology().angular_diameter_distance(
            near, far).to_value('Mpc'))

    def critical_density(self, redshift: float) -> float:
        """
        Return the critical density at a redshift.

        Parameters
        ----------
        redshift : float
            The redshift.

        Returns
        -------
        float
            The critical density (Msun/kpc^3).
        """
        return float(self.astropy_cosmology().critical_density(
            redshift).to_value('solMass / kpc3'))

    def omega_m(self, redshift: float) -> float:
        """
        Return the matter density parameter at a redshift, with the
        neutrinos, which astropy keeps apart from the matter, as
        Planck's Omega_m has its massive ones (astropy counts the
        massless ones too: radiation, some 3e-5 today).

        Parameters
        ----------
        redshift : float
            The redshift.

        Returns
        -------
        float
            Omega_m.
        """
        cosmology = self.astropy_cosmology()
        return float(cosmology.Om(redshift) + cosmology.Onu(redshift))

    def ricci_scalar(self, redshift: float) -> float:
        """
        Return the Ricci scalar of the background universe at a
        redshift: 8 pi G (rho_m + (1 - 3 w) rho_de) / c^2, of its matter
        (with the massive neutrinos, see omega_m) and its dark energy
        (radiation is traceless).

        Parameters
        ----------
        redshift : float
            The redshift.

        Returns
        -------
        float
            The Ricci scalar (kpc^-2).
        """
        cosmology = self.astropy_cosmology()
        density = self.critical_density(redshift) * (
            self.omega_m(redshift)
            + (1 - 3 * cosmology.w(redshift)) * cosmology.Ode(redshift))
        return float(8 * np.pi * G * density / C_KMS ** 2)

    def baryon_fraction(self) -> float | None:
        """
        Return the cosmic baryon fraction, Omega_b / Omega_m (the same
        at every epoch), of Omega_m with the massive neutrinos
        (see omega_m).

        Returns
        -------
        float or None
            The baryon fraction, or None if it has no Omega_b.
        """
        # astropy gives 0 or None for no baryons, by its version
        baryons = self.astropy_cosmology().Ob0
        return float(baryons / self.omega_m(0.0)) if baryons else None


class CosmologyPublished(Cosmology):
    """
    A published cosmology: one of the realizations of astropy, by name
    (e.g. 'Planck18', the default: Planck Collaboration 2020, Table 2;
    or 'WMAP9').

    Parameters
    ----------
    name : str, optional
        Its name.

    Raises
    ------
    ValueError
        If the name is not that of a realization.

    References
    ----------
    Planck Collaboration, 2020, A&A 641, A6
    (doi:10.1051/0004-6361/201833910)
    """

    @staticmethod
    def type() -> str:
        return 'published'

    @staticmethod
    def type_title() -> str:
        return 'Published'

    def dump(self) -> dict[str, Any]:
        return super().dump() | dict(name=self._name)

    def __init__(self, name: _Published = 'Planck18'):
        check_options(CosmologyPublished.__init__, locals())
        self._name = name
        self._cosmology = getattr(astropy.cosmology.realizations, name)

    def name(self) -> str:
        """Return its name."""
        return self._name

    def astropy_cosmology(self) -> astropy.cosmology.FLRW:
        return self._cosmology


class CosmologyFlatLambdaCDM(Cosmology):
    """
    A flat Lambda-CDM cosmology of given parameters: its Hubble constant
    H0, and its matter density parameter Omega_m (all of its matter) and
    baryon density parameter Omega_b today; no radiation.

    Parameters
    ----------
    hubble_constant : float
        H0 (km/s/Mpc).
    omega_matter : float
        Omega_m, in (0, 1].
    omega_baryon : float, optional
        Omega_b, in (0, Omega_m]; without it, no baryon fraction (which
        the contraction cautun20 takes).

    Raises
    ------
    ValueError
        If the parameters are not valid.
    """

    @staticmethod
    def type() -> str:
        return 'flat_lambda_cdm'

    @staticmethod
    def type_title() -> str:
        return 'Flat Lambda-CDM'

    def dump(self) -> dict[str, Any]:
        info = super().dump() | dict(
            hubble_constant=self._hubble_constant,
            omega_matter=self._omega_matter)
        if self._omega_baryon is not None:
            info['omega_baryon'] = self._omega_baryon
        return info

    def __init__(
            self,
            hubble_constant: Annotated[float, Gt(0), Unit('km / (s Mpc)')],
            omega_matter: Annotated[float, Gt(0), Le(1)],
            omega_baryon: Annotated[float, Gt(0)] | None = None
    ):
        check_options(CosmologyFlatLambdaCDM.__init__, locals())
        if omega_baryon is not None and not omega_baryon <= omega_matter:
            raise ValueError(
                f"omega_baryon ({omega_baryon}) cannot exceed omega_matter "
                f"({omega_matter})")
        self._hubble_constant = hubble_constant
        self._omega_matter = omega_matter
        self._omega_baryon = omega_baryon
        baryons = {} if omega_baryon is None else dict(Ob0=omega_baryon)
        self._cosmology = astropy.cosmology.FlatLambdaCDM(
            H0=hubble_constant, Om0=omega_matter, **baryons)

    def astropy_cosmology(self) -> astropy.cosmology.FLRW:
        return self._cosmology


cosmology_parser = TypedParser(Cosmology, [
    CosmologyPublished,
    CosmologyFlatLambdaCDM], family='cosmology', family_title='Cosmology')

# The cosmology of galaxies evaluated on their own, without a setup
DEFAULT = CosmologyPublished()
