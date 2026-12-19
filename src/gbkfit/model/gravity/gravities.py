"""
The gravity of a galaxy: how its mass (see MassModel) pulls, in
Newtonian gravity (GravityNewton, by default), in MOND (GravityMOND), in
the f(R) gravity of Hu & Sawicki (GravityHuSawicki) or in Palatini f(R)
gravity (GravityPalatini). Each gravity gives the field of the mass in
one evaluation (see GravityField): its circular velocity in the plane,
and what else the gravity says it gives (see Gravity.gives).
"""

import abc
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, TypeAlias

import astropy.units
import numpy as np
import numpy.typing as npt
from annotated_types import Gt

from gbkfit.config import (
    Choices, TypedParser, TypedSerializable, check_options, config_path)
from gbkfit.constants import C_KMS, G
from gbkfit.params import ParamValues
from gbkfit.params.pdescs import ParamScalarDesc
from .._capabilities import Capability
from ..mass import (
    MassContext, MassModel, forces_in_plane, height_potential)
from ._field_grid import CellMasses, VectorField
from ._hu_sawicki import field_gradient
from ._qumond import phantom_gradient


__all__ = [
    'MOND_FORMS',
    'MOND_INTERPOLATIONS',
    'Gravity',
    'GravityField',
    'GravityHuSawicki',
    'GravityMOND',
    'GravityNewton',
    'GravityPalatini',
    'MONDForm',
    'MONDInterpolation',
    'gravity_parser'
]


# An interpolation function nu(y) of MOND, of y = |g_N| / a0
_Nu: TypeAlias = Callable[[np.ndarray], np.ndarray]

# The density of a mass (Msun/kpc^3) at points (R, z) (kpc)
_Density: TypeAlias = Callable[[np.ndarray, np.ndarray], np.ndarray]

# The interpolation functions of MOND (see GravityMOND), by name:
# infinite at y = 0, 1 at y = inf
_MOND_NU: dict[str, _Nu] = dict(
    simple=lambda y: 0.5 + np.sqrt(0.25 + 1 / y),
    standard=lambda y: np.sqrt(0.5 + np.sqrt(0.25 + 1 / y ** 2)),
    rar=lambda y: 1 / -np.expm1(-np.sqrt(y)))

# The names of the interpolation functions of MOND, and their option
MOND_INTERPOLATIONS = tuple(_MOND_NU)
MONDInterpolation: TypeAlias = Annotated[
    Literal[MOND_INTERPOLATIONS], Choices(
        simple='Simple', standard='Standard',
        rar='Radial acceleration relation')]

# The forms of MOND (see GravityMOND), and their option
MOND_FORMS = ('qumond', 'algebraic')
MONDForm: TypeAlias = Annotated[Literal[MOND_FORMS], Choices(
    qumond='QUMOND', algebraic='Algebraic')]

# The unit of the acceleration a0 of MOND, 1e-10 m/s^2, in (km/s)^2/kpc
_A0_UNIT = (1e-10 * astropy.units.Unit('m / s2')).to_value('km2 / (s2 kpc)')

# The central differences of the gradient of the density of Palatini
# f(R): their steps, of this fraction of R and of |z|, and at least this
# much (kpc)
_PALATINI_STEP = 1e-4
_PALATINI_MIN_STEP = 1e-9

# The outer radius of the field of f(R) (kpc): this many of its Compton
# wavelengths (beyond which it is in equilibrium with the density), and
# at least this much
_FR_RMAX_COMPTON = 10.0
_FR_RMAX_MIN = 1000.0


class GravityField(abc.ABC):
    """
    The gravity of the mass of a galaxy in one evaluation
    (see Gravity.field).
    """

    @abc.abstractmethod
    def vcirc2(self, R: npt.ArrayLike) -> np.ndarray:
        """
        Return the squared circular velocity in the plane, signed:
        negative where the mass pulls outwards.

        Parameters
        ----------
        R : array_like
            The radii (kpc).

        Returns
        -------
        ndarray
            The squared circular velocity ((km/s)^2), of the shape of R.
        """

    @abc.abstractmethod
    def forces(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the forces per unit mass, if its gravity gives them
        (see Gravity.gives).

        Parameters
        ----------
        R, z : array_like
            The points (kpc), broadcast together.

        Returns
        -------
        force_R, force_z : ndarray
            The radial and the vertical force ((km/s)^2/kpc).
        """

    def vertical_force(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> np.ndarray:
        """
        Return the vertical force per unit mass ((km/s)^2/kpc) at the
        points (R, z) (kpc), if its gravity gives it; by default, that
        of its forces.
        """
        return self.forces(R, z)[1]

    def height_potential(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        """
        Return the height potential Phi(R, z) - Phi(R, 0), if its
        gravity gives its forces off the plane; by default, of its
        vertical force (see mass.height_potential).

        Parameters
        ----------
        R : ndarray
            The radii (kpc).
        z : ndarray
            The heights (kpc, increasing from 0).

        Returns
        -------
        ndarray
            The height potential ((km/s)^2), of shape (len(R), len(z)).
        """
        return height_potential(self.vertical_force, R, z)


class Gravity(TypedSerializable, abc.ABC):
    """
    How the mass of a galaxy pulls: its parameters, and the field of the
    mass in each evaluation (see GravityField). Every field gives the
    circular velocity in the plane; what else it gives (see Capability),
    each gravity says (see gives).
    """

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        """Return its parameters, by name; none here."""
        return {}

    @abc.abstractmethod
    def field(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ) -> GravityField:
        """
        Return the field of a mass model in one evaluation.

        Parameters
        ----------
        mass_model : MassModel
            The mass model of its galaxy.
        params : ParamValues
            The values of the parameters of the galaxy, those of the
            gravity among them.
        context : MassContext
            What the mass components need besides their parameters.

        Returns
        -------
        GravityField
            The field.
        """

    def additive(self) -> bool:
        """
        Check whether its field is the sum of the fields of the
        components of the mass (as in Newtonian gravity), which can then
        be computed apart; not here.
        """
        return False

    def check_mass_model(self, mass_model: MassModel) -> None:
        """
        Check that it takes the mass model of its galaxy (e.g. the names
        of mass components it refers to, or what it takes of them,
        see MassModel.gives_density); here, it does.

        Raises
        ------
        ValueError
            If it does not, saying why.
        """

    @abc.abstractmethod
    def gives(self, mass_model: MassModel) -> dict[Capability, str | None]:
        """
        Return what its fields give of a mass model besides the circular
        velocity (see Capability; all but the mass and the distance,
        which are those of the galaxy): of each, None if they give it,
        or else why not.

        Parameters
        ----------
        mass_model : MassModel
            The mass model of its galaxy.

        Returns
        -------
        dict
            None, or why not, by capability.
        """


class GravityNewton(Gravity):
    """
    Newtonian gravity, by default: the fields of the components of the
    mass add up, and so do their squared circular velocities.
    """

    @staticmethod
    def type() -> str:
        return 'newton'

    @staticmethod
    def type_title() -> str:
        return 'Newtonian'

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def field(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ) -> GravityField:
        return _NewtonField(mass_model, params, context)

    def additive(self) -> bool:
        return True

    def gives(self, mass_model: MassModel) -> dict[Capability, str | None]:
        return _newtonian_gives(mass_model)


class GravityMOND(Gravity):
    """
    MOND (Milgrom 1983): gravity stronger than Newtonian where it is
    weaker than the acceleration a0. About spherical mass, it is

        nu(|g_N| / a0) g_N

    of the Newtonian gravity g_N of all the mass (see GravityNewton).
    Its parameter: 'gravity_a0', a0 in units of 1e-10 m/s^2 (a0 = 0 is
    Newtonian gravity). Its interpolation function nu, of
    y = |g_N| / a0, one of those of Famaey & McGaugh (2012):

    - 'simple': nu(y) = 1/2 + sqrt(1/4 + 1/y) (their eq. 43)
    - 'standard': nu(y) = sqrt(1/2 + sqrt(1/4 + 1/y^2)) (their eq. 50
      of n = 2; that of GIPSY ROTMAS)
    - 'rar': nu(y) = 1 / (1 - exp(-sqrt(y))) (their eq. 53 of
      delta = 1), of the radial acceleration relation of
      McGaugh, Lelli & Schombert (2016)

    Its form, about any mass:

    - 'qumond' (by default): QUMOND (Milgrom 2010), a theory of a field:
      its gravity is -grad(Phi), of

          laplacian(Phi) = -div[nu(|g_N| / a0) g_N]

      solved in each evaluation (some 10 ms). Its forces anywhere are
      those of a potential, in which orbits keep their energy. It is
      sourced by where the mass is: it takes the mass components that
      give their mass in cells (see MassComponent.gives_cell_masses),
      not tables of the circular velocity or user components (give
      their density instead: e.g. disks of 'nodewise' surfaces, of the
      photometry). In the plane of a disk, it differs from the algebraic
      form most near the centre of thin disks, where just above the disk
      |g_N| holds its vertical pull 2 pi G Sigma: e.g. a circular
      velocity 11% lower at one scale length of a thin exponential disk
      of 1e9 Msun and a scale length of 3 kpc ('simple', a0 = 1.2).
    - 'algebraic': the circular velocity in the plane of
      nu(|g_N| / a0) g_N, of the radial Newtonian acceleration
      g_N = v_N^2 / R there, so that v^2 = nu v_N^2, signed as v_N^2:
      the radial acceleration relation of rotation curve fits (e.g. of
      SPARC), exact about spherical mass only. It takes any mass
      component (e.g. tables of the circular velocity), but gives the
      circular velocity in the plane only: off it, nu g_N has curl,
      unlike the gravity of a field.

    Neither gives the vertical structure of self-gravitating sheets, the
    shares of the components (the squared circular velocities of MOND do
    not add up), or the bending of light (that of MOND is of a
    relativistic theory of it, e.g. TeVeS or AeST, which is not
    modelled); and there is no external field effect.

    Parameters
    ----------
    interpolation : {'simple', 'standard', 'rar'}
        The interpolation function.
    form : {'qumond', 'algebraic'}, optional
        The form ('qumond' by default).

    Raises
    ------
    ValueError
        If the interpolation function or the form is not one of them.

    References
    ----------
    Milgrom M., 1983, ApJ 270, 365
    Milgrom M., 2010, MNRAS 403, 886 (arXiv:0911.5464)
    Famaey B., McGaugh S. S., 2012, LRR 15, 10 (arXiv:1112.3960)
    McGaugh S. S., Lelli F., Schombert J. M., 2016, PRL 117, 201101
    (arXiv:1609.05917)
    """

    config_titles = dict(interpolation='Interpolation', form='Form')
    config_start = dict(interpolation='simple')

    @staticmethod
    def type() -> str:
        return 'mond'

    @staticmethod
    def type_title() -> str:
        return 'MOND'

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), interpolation=self._interpolation,
            form=self._form)

    def __init__(
            self,
            interpolation: MONDInterpolation,
            form: MONDForm = 'qumond'
    ):
        check_options(GravityMOND.__init__, locals())
        self._interpolation = interpolation
        self._form = form

    def interpolation(self) -> MONDInterpolation:
        """Return the name of its interpolation function."""
        return self._interpolation

    def form(self) -> MONDForm:
        """Return the name of its form."""
        return self._form

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        return dict(gravity_a0=ParamScalarDesc(
            title='Acceleration scale', desc="the acceleration a0 of MOND",
            min=0, unit='1e-10 m / s2', default=1.2))

    def field(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ) -> GravityField:
        newton = _NewtonField(mass_model, params, context)
        nu = _MOND_NU[self._interpolation]
        a0 = float(params['gravity_a0']) * _A0_UNIT
        if self._form == 'algebraic':
            return _AlgebraicMONDField(newton, nu, a0)
        if a0 == 0:
            return newton

        def boost(size: np.ndarray) -> np.ndarray:
            # Nu - 1, 0 where g_N = 0, where (nu - 1) g_N is 0
            with np.errstate(divide='ignore'):
                return np.where(size > 0, nu(size / a0) - 1, 0.0)

        masses = _cell_masses(
            mass_model, params, context, _all_names(mass_model),
            "the field of QUMOND (the form 'qumond' of MOND) is sourced by "
            "where the mass is")
        return _GradientField(
            newton, phantom_gradient(masses, newton.forces, boost), 1.0)

    def check_mass_model(self, mass_model: MassModel) -> None:
        if self._form != 'qumond':
            return
        if cellless := _without_cell_masses(
                mass_model, _all_names(mass_model)):
            raise ValueError(
                f"the field of QUMOND (the form 'qumond' of MOND) is "
                f"sourced by where the mass is; the mass components "
                f"{cellless} do not give it (e.g. tables of the circular "
                f"velocity, or user components): give them by their "
                f"density (e.g. disks of 'nodewise' surfaces), or take the "
                f"form 'algebraic' of MOND")

    def gives(self, mass_model: MassModel) -> dict[Capability, str | None]:
        gives = _newtonian_gives(mass_model) | {
            Capability.SHEETS:
                "the self-gravitating sheets of MOND are not those of "
                "Newtonian gravity",
            Capability.SHARES:
                "the squared circular velocities of the components do not "
                "add up in MOND",
            Capability.LENSING:
                "the bending of light in MOND is that of a relativistic "
                "theory of it (e.g. TeVeS or AeST), which is not modelled"}
        if self._form == 'algebraic':
            in_plane = (
                "the algebraic form of MOND gives the circular velocity in "
                "the plane only (off it, nu g_N has curl, unlike the "
                "gravity of a field): take the form 'qumond' of MOND")
            gives[Capability.FORCES] = gives[Capability.POTENTIAL] = in_plane
        return gives


class GravityHuSawicki(Gravity):
    """
    The f(R) gravity of Hu & Sawicki (2007): Newtonian gravity plus a
    fifth force, screened where the density is high (chameleon
    screening).

    Its field is the Newtonian field of all the mass, plus the fifth
    force (c^2 / 2) grad(f_R) of the scalar field f_R, of the
    quasi-static equation

        laplacian(f_R) = (R(f_R) - Rbar) / 3 - 8 pi G rho / (3 c^2)

    with R(f_R) the Ricci scalar at a field f_R (of high curvature) and
    fbar_R the field of the background at the epoch of the galaxy, of
    its Ricci scalar Rbar then and Rbar_0 today, and the field today
    f_R0:

        R(f_R) = Rbar (fbar_R / f_R)^(1/(n+1))
        fbar_R = f_R0 (Rbar_0 / Rbar)^(n+1)

    The density rho is that of the galaxy (an overdensity in a universe
    of mean density, so far from it f_R is in equilibrium with its
    density, and fbar_R where there is none). Where the field is
    unscreened, the fifth force is a third of the Newtonian one within
    the Compton wavelength lambda_C (some Mpc for |f_R0| = 1e-6, at the
    epoch 0); where the density is high enough, the field is screened
    and the gravity Newtonian. Its parameter: 'gravity_log_fr0',
    log10 |f_R0|.

    The field is solved in each evaluation, on a grid of the meridional
    plane to beyond lambda_C, as SPAM (Naik et al. 2019) does: some
    0.1 to 1 s (more where the screening is partial). It is sourced by
    the mass of the mass components (in each cell of the grid; thin
    disks in the cells next to the plane), but of those screened
    (e.g. the stars, as SPAM can: each star screens itself; tables and
    user components, which do not give where their mass is, must be),
    and but within 10 pc of the centre (e.g. a point mass, compact,
    screens itself). With the environment, its parameter
    'gravity_log_phi_ext' is log10 of the depth of the Newtonian
    potential of the environment of the galaxy, -Phi_ext / c^2 (e.g. of
    the screening maps of Desmond et al. 2018), which also sources the
    field as SPAM models it: a sphere of uniform density and of radius
    lambda_C about the galaxy, of potential Phi_ext at its centre (which
    only sources the field: its Newtonian force is left out).

    Its forces anywhere are the Newtonian forces of all the mass plus
    the fifth force, those of the potential Phi_N - c^2 f_R / 2; it does
    not give the vertical structure of self-gravitating sheets, or the
    shares of the components (the fifth force is not a sum over them).
    Its light bends as in Newtonian gravity, by the mass laid out on the
    sky (see MassModel.sky_mass): light couples to the metric
    conformally, so that the potential of lensing, (Phi + Psi) / 2, is
    sourced by the density alone and the fifth force bends no light,
    screened or not (Zhao, Li & Koyama 2011), to relative corrections of
    the order of |f_R| <= |f_R0|.

    Parameters
    ----------
    n : float, optional
        The index n of Hu & Sawicki (1 by default, as SPAM).
    screened : sequence of str, optional
        The names of the mass components that do not source the field.
    environment : bool, optional
        Whether the environment of the galaxy sources the field.

    Raises
    ------
    ValueError
        If n is not positive.

    References
    ----------
    Hu W., Sawicki I., 2007, PRD 76, 064004 (arXiv:0705.1158)
    Zhao G.-B., Li B., Koyama K., 2011, PRL 107, 071303
    (arXiv:1105.0922)
    Desmond H. et al., 2018, MNRAS 474, 3152 (arXiv:1705.02420)
    Naik A. P. et al., 2019, MNRAS 489, 771 (arXiv:1905.13330)
    """

    config_titles = dict(
        n='Index',
        screened='Screened mass',
        environment='Environment sources')
    config_references = dict(screened='mass')

    @staticmethod
    def type() -> str:
        return 'hu_sawicki'

    @staticmethod
    def type_title() -> str:
        return 'Hu-Sawicki f(R)'

    def dump(self) -> dict[str, Any]:
        return dict(
            type=self.type(), n=self._n, screened=list(self._screened),
            environment=self._environment)

    def __init__(
            self,
            n: Annotated[float, Gt(0)] = 1,
            screened: Sequence[str] = (),
            environment: bool = False
    ):
        check_options(GravityHuSawicki.__init__, locals())
        self._n = float(n)
        self._screened = tuple(screened)
        self._environment = bool(environment)

    def n(self) -> float:
        """Return the index n of Hu & Sawicki."""
        return self._n

    def screened(self) -> tuple[str, ...]:
        """
        Return the names of the mass components that do not source it.
        """
        return self._screened

    def environment(self) -> bool:
        """Return whether the environment of the galaxy sources it."""
        return self._environment

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        pdescs = dict(gravity_log_fr0=ParamScalarDesc(
            title='Log background field',
            desc="log10 of |f_R0|, the scalar field of the background "
                 "today", unit='dex', default=-6))
        if self._environment:
            pdescs['gravity_log_phi_ext'] = ParamScalarDesc(
                title='Log environment potential',
                desc="log10 of -Phi_ext / c^2, the depth of the Newtonian "
                     "potential of the environment", unit='dex', default=-6)
        return pdescs

    def field(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ) -> GravityField:
        n, ricci = self._n, context.ricci_scalar
        background = 10 ** float(params['gravity_log_fr0']) * (
            context.ricci_scalar_today / ricci) ** (n + 1)
        a = ricci / (3 * background)
        b = 8 * np.pi * G / (3 * C_KMS ** 2 * background)
        compton = np.sqrt((n + 1) / a)
        # The density of the uniform sphere of the environment, of its
        # potential at the centre:
        #
        #     Phi(0) = -2 pi G rho lambda_C^2
        environment = 0.0
        if self._environment:
            environment = (
                10 ** float(params['gravity_log_phi_ext']) * C_KMS ** 2
                / (2 * np.pi * G * compton ** 2))
        galaxy = _cell_masses(
            mass_model, params, context, self._sources(mass_model),
            "the field of f(R) gravity is sourced by the mass of the mass "
            "components that are not screened")

        def masses(r_edges: np.ndarray, b_edges: np.ndarray) -> np.ndarray:
            # Of the galaxy, and of the sphere of the environment (at
            # both sides of the plane, as the galaxy)
            cubes = np.diff(np.minimum(r_edges, compton) ** 3)
            sines = np.diff(np.sin(b_edges))
            sphere = 4 * np.pi / 3 * environment * np.outer(cubes, sines)
            return galaxy(r_edges, b_edges) + sphere

        rmax = max(_FR_RMAX_COMPTON * compton, _FR_RMAX_MIN)
        return _GradientField(
            _NewtonField(mass_model, params, context),
            field_gradient(rmax, masses, a, b, n),
            C_KMS ** 2 * background / 2)

    def check_mass_model(self, mass_model: MassModel) -> None:
        names = _all_names(mass_model)
        if unknown := [name for name in self._screened if name not in names]:
            with config_path('screened'):
                raise ValueError(
                    f"the screened mass components {unknown} are not in "
                    f"the mass model; its components: {names}")
        if cellless := _without_cell_masses(
                mass_model, self._sources(mass_model)):
            raise ValueError(
                f"the field of f(R) gravity is sourced by the mass of the "
                f"mass components that are not screened; the mass "
                f"components {cellless} do not give where their mass is "
                f"(e.g. tables or user components): screen them")

    def gives(self, mass_model: MassModel) -> dict[Capability, str | None]:
        return _newtonian_gives(mass_model) | {
            Capability.SHEETS:
                "the self-gravitating sheets of f(R) gravity are not those "
                "of Newtonian gravity",
            Capability.SHARES:
                "the fifth force of f(R) gravity is not a sum over the "
                "components"}

    def _sources(self, mass_model: MassModel) -> list[str]:
        """
        Return the names of the mass components that source the field,
        those not screened.
        """
        return [
            name for name in _all_names(mass_model)
            if name not in self._screened]


class GravityPalatini(Gravity):
    """
    Palatini f(R) gravity in its weak-field limit, of any

        f(R) = R + alpha R^2 + O(R^3)

    Newtonian gravity, corrected where there is mass. Its metric is
    g = gbar / f'(R), of the metric gbar of general relativity of the
    mass and f'(R) = 1 + 16 pi G alpha rho / c^2, so that the potential
    of the motion and its laplacian are, of the density rho of all the
    mass,

        Phi = Phi_N - 8 pi G alpha rho
        laplacian(Phi) = 4 pi G (rho - 2 alpha laplacian(rho))

    (Toniato, Rodrigues & Wojnar 2020, eqs. 32 and 64;
    Hernandez-Arboleda et al. 2024 write the opposite sign in their
    eqs. 16 and 32, against their own metric, eq. 18). Its correction
    is local: where there is mass (in vacuum, it is Newtonian gravity).
    Its squared circular velocity (at z = 0) and its forces are

        v^2 = v_N^2 - 8 pi G alpha R drho/dR
        F = F_N + 8 pi G alpha grad(rho)

    Its parameter: 'gravity_alpha', alpha (kpc^2; disks are stable for
    alpha > 0, which pulls inwards where the density falls outwards).

    The gradient of the density is numerical: central differences of
    steps of 1e-4 of R and of |z| (relative truncation errors of about
    (1e-4 R / L)^2 / 6, for a density that changes on scales L). Every
    mass component must give its density (see check_mass_model): thin
    disks do not (the correction in their plane depends on Sigma(R) Z(0)
    of a vertical law Z, infinite for a thin disk), nor do tables, user
    components and halos that respond to their baryons; point masses
    have none away from the centre. Its forces are those of a potential;
    it does not give the vertical structure of self-gravitating sheets,
    or the shares of the components (those of the dark fraction are
    Newtonian). Its light bends as in Newtonian gravity, by the mass
    laid out on the sky (see MassModel.sky_mass): the potential of
    lensing, (Phi + Psi) / 2, is Phi_N, as the terms of the density in
    Phi and Psi cancel (Toniato et al. 2020, eqs. 32-33), inside the
    mass too (Toniato & Rodrigues 2021).

    References
    ----------
    Toniato J. D., Rodrigues D. C., Wojnar A., 2020, PRD 101, 064050
    (arXiv:1912.12234)
    Toniato J. D., Rodrigues D. C., 2021, PRD 104, 044020
    (arXiv:2106.12542)
    Hernandez-Arboleda A. et al., 2024, Int. J. Geom. Methods Mod.
    Phys. (doi:10.1142/S0219887824500282)
    """

    @staticmethod
    def type() -> str:
        return 'palatini'

    @staticmethod
    def type_title() -> str:
        return 'Palatini f(R)'

    def dump(self) -> dict[str, Any]:
        return dict(type=self.type())

    def pdescs(self) -> dict[str, ParamScalarDesc]:
        return dict(gravity_alpha=ParamScalarDesc(
            title='Coefficient of R^2', desc="alpha of f(R) = R + alpha R^2",
            unit='kpc2', default=0))

    def field(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ) -> GravityField:
        newton = _NewtonField(mass_model, params, context)
        alpha = float(params['gravity_alpha'])
        if alpha == 0:
            return newton

        def density(R: np.ndarray, z: np.ndarray) -> np.ndarray:
            try:
                return mass_model.density(R, z, params, context)
            except NotImplementedError as e:
                raise NotImplementedError(
                    f"Palatini f(R) gravity takes the density of the mass "
                    f"components: {e}") from e

        return _PalatiniField(newton, density, alpha)

    def check_mass_model(self, mass_model: MassModel) -> None:
        if densityless := [
                name for name in _all_names(mass_model)
                if not mass_model.gives_density(name)]:
            raise ValueError(
                f"Palatini f(R) gravity takes the density of every mass "
                f"component; the mass components {densityless} do not give "
                f"it (e.g. thin disks, tables, user components or halos "
                f"that respond to their baryons)")

    def gives(self, mass_model: MassModel) -> dict[Capability, str | None]:
        return _newtonian_gives(mass_model) | {
            Capability.SHEETS:
                "the self-gravitating sheets of Palatini f(R) gravity are "
                "not those of Newtonian gravity",
            Capability.SHARES:
                "the shares of the components that the dark fraction takes "
                "are Newtonian, not those of Palatini f(R) gravity"}


gravity_parser = TypedParser(
    Gravity, [GravityNewton, GravityMOND, GravityHuSawicki, GravityPalatini],
    family='gravity', family_title='Gravity')


class _NewtonField(GravityField):
    """
    The field of a mass model in Newtonian gravity (see GravityNewton).
    """

    def __init__(
            self,
            mass_model: MassModel,
            params: ParamValues,
            context: MassContext
    ):
        self._mass_model = mass_model
        self._params = params
        self._context = context

    def vcirc2(self, R: npt.ArrayLike) -> np.ndarray:
        return self._mass_model.vcirc2(R, self._params, self._context)

    def forces(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._mass_model.forces(R, z, self._params, self._context)

    def vertical_force(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> np.ndarray:
        return self._mass_model.vertical_force(
            R, z, self._params, self._context)

    def height_potential(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        # That of each component, e.g. of a table, see MassModel
        return self._mass_model.height_potential(
            R, z, self._params, self._context)


class _AlgebraicMONDField(GravityField):
    """
    The field of a mass model in the algebraic form of MOND
    (see GravityMOND), in its plane: of its Newtonian field, its
    interpolation function nu and a0 ((km/s)^2/kpc).
    """

    def __init__(self, newton: GravityField, nu: _Nu, a0: float):
        self._newton = newton
        self._nu = nu
        self._a0 = a0

    def vcirc2(self, R: npt.ArrayLike) -> np.ndarray:
        R = np.asarray(R, dtype=float)
        v2 = self._newton.vcirc2(R)
        # y = |g_N| / a0 is infinite at the centre and with a0 = 0,
        # where nu is 1; where g_N = 0, nu v_N^2 is 0
        scale = R * self._a0
        y = np.divide(
            np.abs(v2), scale, out=np.full_like(v2, np.inf), where=scale > 0)
        with np.errstate(divide='ignore'):
            nu = self._nu(y)
        return np.where(v2 == 0, 0.0, nu * v2)

    def forces(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        return forces_in_plane(
            R, z, self.vcirc2, "the algebraic form of MOND")


class _GradientField(GravityField):
    """
    The field of a mass model of its Newtonian field, plus the force
    -scale grad(w) of a field w, of the gradient of w at any points
    (R, z): in GravityHuSawicki, the fifth force of w = f_R / fbar_R
    (scale = c^2 |fbar_R| / 2, in (km/s)^2); in GravityPalatini, of the
    density of the mass (scale = -8 pi G alpha, see _PalatiniField); in
    GravityMOND, the gravity of the phantom of QUMOND, of its potential
    (scale = 1, see phantom_gradient).
    """

    def __init__(
            self, newton: GravityField, gradient: VectorField, scale: float
    ):
        self._newton = newton
        self._gradient = gradient
        self._scale = scale

    def vcirc2(self, R: npt.ArrayLike) -> np.ndarray:
        R = np.asarray(R, dtype=float)
        grad_R, _ = self._gradient(R, np.zeros_like(R))
        return self._newton.vcirc2(R) + self._scale * R * grad_R

    def forces(
            self, R: npt.ArrayLike, z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        force_R, force_z = self._newton.forces(R, z)
        grad_R, grad_z = self._gradient(R, z)
        return (force_R - self._scale * grad_R,
                force_z - self._scale * grad_z)

    def height_potential(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        # The Newtonian one, as its field gives it, plus that of
        # -scale grad(w)
        return self._newton.height_potential(R, z) + height_potential(
            lambda r, h: -self._scale * self._gradient(r, h)[1], R, z)


class _PalatiniField(_GradientField):
    """
    The field of a mass model in Palatini f(R) gravity of alpha other
    than 0 (see GravityPalatini), of its Newtonian field and its
    density: of the numerical gradient of the density, and of its
    potential Phi_N - 8 pi G alpha rho, its height potential exactly, of
    the density itself (the integral of its numerical gradient would be
    off by its truncation, and noisy by its rounding, about 1e-11).
    """

    def __init__(self, newton: GravityField, density: _Density, alpha: float):
        super().__init__(
            newton, _density_gradient(density), -8 * np.pi * G * alpha)
        self._density = density

    def height_potential(self, R: np.ndarray, z: np.ndarray) -> np.ndarray:
        potential = self._newton.height_potential(R, z)
        R, z = np.broadcast_arrays(np.asarray(R, dtype=float)[:, None], z)
        return potential + self._scale * (
            self._density(R, z) - self._density(R, np.zeros_like(z)))


def _newtonian_gives(mass_model: MassModel) -> dict[Capability, str | None]:
    """
    Return what Newtonian gravity gives of a mass model
    (see Gravity.gives): its forces, of a potential, where its
    components give them; the sheets and the shares; its lensing, where
    it can be laid out on the sky.
    """
    forces = _forces_of_components(mass_model)
    return {
        Capability.FORCES: forces,
        Capability.POTENTIAL: forces,
        Capability.SHEETS: None,
        Capability.SHARES: None,
        Capability.LENSING: mass_model.projection_gaps()}


def _forces_of_components(mass_model: MassModel) -> str | None:
    """
    Return None if every component of the mass model gives its forces
    off its plane (see MassComponent.gives_forces), or else why not.
    """
    if forceless := [
            component.name() for component in mass_model.components()
            if not component.gives_forces()]:
        return (
            f"the mass components {forceless} do not give their forces off "
            f"their plane (user components give them by a function of the "
            f"forces, see MassUser)")
    return None


def _all_names(mass_model: MassModel) -> list[str]:
    """Return the names of the components of a mass model."""
    return [component.name() for component in mass_model.components()]


def _without_cell_masses(
        mass_model: MassModel, names: Sequence[str]
) -> list[str]:
    """
    Return the names of the mass components among names that do not give
    their masses in cells (see MassModel.gives_cell_masses).
    """
    return [name for name in names if not mass_model.gives_cell_masses(name)]


def _cell_masses(
        mass_model: MassModel,
        params: ParamValues,
        context: MassContext,
        names: Sequence[str],
        sourced: str
) -> CellMasses:
    """
    Return the masses in cells of some components of a mass model
    (see MassModel.cell_masses), whose error, if a component cannot give
    them in this evaluation, says what they source.
    """

    def masses(r_edges: np.ndarray, b_edges: np.ndarray) -> np.ndarray:
        try:
            return mass_model.cell_masses(
                r_edges, b_edges, params, context, names)
        except NotImplementedError as e:
            raise NotImplementedError(f"{sourced}: {e}") from e

    return masses


def _density_gradient(density: _Density) -> VectorField:
    """
    Return the gradient of an axisymmetric density, (drho/dR, drho/dz)
    at any points (R, z), by central differences.
    """

    def gradient(
            R: npt.ArrayLike, z: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        R, z = np.broadcast_arrays(
            np.asarray(R, dtype=float), np.asarray(z, dtype=float))
        step_R = _PALATINI_STEP * np.maximum(R, _PALATINI_MIN_STEP)
        step_z = _PALATINI_STEP * np.maximum(np.abs(z), _PALATINI_MIN_STEP)
        # The density is axisymmetric: at R - step < 0, it is that at
        # |R - step| (so the gradient is 0 on the axis)
        grad_R = (density(R + step_R, z)
                  - density(np.abs(R - step_R), z)) / (2 * step_R)
        grad_z = (density(R, z + step_z)
                  - density(R, z - step_z)) / (2 * step_z)
        return grad_R, grad_z

    return gradient
