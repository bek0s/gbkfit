"""
The functions of a galaxy (GalaxyFunctions) that the derived values of
its parameters can use (see ParamSpace): the circular velocity, the
enclosed mass and the density slope of its mass, and the rotation, the
speeds, the dispersion and the density of its components, at any
radius; and the flux and the magnitude of its light.
"""

import functools
import typing
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np
import numpy.typing as npt

from gbkfit.cosmology import Cosmology
from gbkfit.driver import Driver
from gbkfit.grid import doppler
from gbkfit.params import ParamValues
from ._galaxy_stage import GalaxyStage, GalaxyState
from .components import DISPERSION_DIRECTIONS, ComponentProfiles
from .components.stage import ComponentState, GalaxyMass
from .components.traits import VPT_DIRECTIONS
from .geometries import systemic_velocity
from .mass import Halo

if TYPE_CHECKING:
    from .galaxy import Galaxy


# The step in ln r of the differences of the density slopes
# (see _density_slope): their error, about 1e-6, and that of masses of
# quadratures (to about 1e-10) amplified by 1 / step^2
_SLOPE_STEP = 1e-3

# The functions of radii by family (see GalaxyFunctions.family): the
# units of their values (None: that of the density of the component,
# which the name does not tell) and of their radii, and whether the
# family has one for each mass component or disk ('vcirc_halo')
_RADIAL_FAMILIES = dict(
    vcirc=(u.km / u.s, u.kpc, True),
    vnewton=(u.km / u.s, u.kpc, False),
    mass=(u.Msun, u.kpc, True),
    slope=(u.dimensionless_unscaled, u.kpc, True),
    rotation=(u.km / u.s, u.arcsec, True),
    speed=(u.km / u.s, u.arcsec, True),
    dispersion=(u.km / u.s, u.arcsec, True),
    density=(None, u.arcsec, True),
    orientation=(u.deg, u.arcsec, True))

# The families of functions of the mass of the galaxy
_MASS_FAMILIES = ('vcirc', 'vnewton', 'mass', 'slope')

# The flux density of the magnitude 0 of the AB system (Jy)
_AB_ZERO = 3631.0

# The scales of a halo (see HaloScales), by the letters of their names
# (see GalaxyFunctions), followed by its overdensity, or, of those of
# its profile, not: with their units
_OVERDENSITY_SCALES = dict(
    m=('mass', u.Msun),
    r=('radius', u.kpc),
    v=('velocity', u.km / u.s),
    c=('concentration', u.dimensionless_unscaled))
_PROFILE_SCALES = dict(
    rhos=('scale_density', u.Msun / u.kpc ** 3),
    rs=('scale_radius', u.kpc))

# The families of functions of radii that take a second argument, by the
# name of the argument (e.g. speed_disk(R, direction))
_SECOND_ARGUMENTS = dict(speed='direction', orientation='which')

# The directions that the families of functions of radii take: those of
# the speeds of the velocity traits, and those of a dispersion that is
# not isotropic
_DIRECTIONS = dict(
    speed=tuple(VPT_DIRECTIONS),
    dispersion=DISPERSION_DIRECTIONS)


class GalaxyFunctions:
    """
    The functions of a galaxy that the derived values of its parameters
    can use (see ParamSpace), by name, at the values of its parameters
    (see bind). With mass:

    - vcirc(R): the circular velocity of its mass (km/s) at the radii R
      (kpc, in the plane of its disks), in its gravity (see Gravity),
      signed as in the rotation tables of its disks: negative where its
      square is (see DiskStage.state)
    - vnewton(R): that of its mass in Newtonian gravity (vcirc(R), with
      Newtonian gravity), signed
    - vcirc_{name}(R): that of its mass component of the name in
      Newtonian gravity, signed (negative where it pulls outwards)
    - mass(r): its mass (Msun) within the spheres of the radii r (kpc)
      about its centre, in any gravity (see MassModel.enclosed_mass), if
      every mass component gives it
    - mass_{name}(r): that of its mass component of the name, if it
      gives it (a user component without a function of it does not;
      see MassUser)
    - slope(r): the logarithmic slope d ln rho / d ln r of the
      spherically averaged density of its mass,

          rho(r) = (dM / dr) / (4 pi r^2)

      at the radii r > 0 (kpc), from its enclosed mass M (see mass): of
      a spherical mass (e.g. a halo), that of its density; NaN where it
      has none (e.g. about a point mass alone)
    - slope_{name}(r): that of its mass component of the name, if it
      gives its enclosed mass
    - the scales of each of its halos of a scale density and radius
      (not of nodes), in whichever parameterisation it is given, as
      numbers (see Halo.scales): of a halo of the name 'halo' and the
      overdensity '200c', its mass m200c_halo (Msun), radius r200c_halo
      (kpc), circular velocity v200c_halo (km/s) and concentration
      c200c_halo (NaN if its mean density is below the overdensity at
      any radius), and its scale density rhos_halo (Msun/kpc^3) and
      radius rs_halo (kpc)
    - kpc_per_arcsec: the length of an arcsec in it (kpc), if it has a
      distance (with or without mass)
    - redshift_at(v): its redshift at the systemic velocities v (km/s;
      e.g. that of a component, vsys), (1 + z) D(v) - 1, of its redshift
      z and the relativistic Doppler factor D (see LinePlacement)

    For each of its components with profiles (see ComponentProfiles),
    named after it ('rotation_gas'; 'rotation' for one without a name),
    at the radii R (arcsec, from its centre on: of a disk, on the disk;
    of a cone, from its apex, on the mid-surface of its walls; of a
    spheroid, from its axis, at its midplane):

    - rotation_{component}(R): its rotation (km/s); of a disk, as its
      gravity moves it: the azimuthal mean of its tangential velocity
      traits (with the circular velocity of the mass, and its pressure
      support, that its gravity gives them; see rotation)
    - speed_{component}(R, direction): its speed along a direction
      (km/s): the azimuthal mean of its velocity traits along it ('rad',
      'ver', 'away', 'out' or 'los', see traits); along 'tan', its
      rotation (see speed)
    - dispersion_{component}(R): its velocity dispersion (km/s): the
      azimuthal mean of its dispersion traits (of a disk, with the
      dispersion of its vertical equilibrium in quadrature;
      see dispersion); dispersion_{component}(R, direction), along a
      direction, 'rad', 'tan' or 'ver' (see traits), as one whose
      dispersion is not isotropic needs
    - density_{component}(R): its density, in the unit of its density
      (e.g. its light): of a disk, its surface density seen face-on (the
      azimuthal mean of its density traits where its selection traits
      keep it; see surface_density); of a cone, the same per unit area
      of the mid-surface of its walls; of a spheroid, its surface
      density seen face-on
    - orientation_{component}(R, which): its position angle or its
      inclination (which: 'posa' or 'incl'; degrees): of a disk that
      tilts, as it is evaluated (see NodalDisk.geometry_at); else its
      one value; of a galaxy that is seen from another side (see
      Galaxy.turned), as they are from there

    A disk or a cone has its density and its orientation, and those of
    its motion if it has velocity or dispersion traits (of them). A
    spheroid has its density, its orientation unless it is a sphere
    without kinematics, and those of its motion if its kinematics are of
    traits (of them) or of the Jeans equations (of its tables: it
    rotates, and has no other speed; see JeansSpheroid); its orbits
    give its views, not its profiles.

    Of its light, without arguments (e.g. the bulge-to-total ratio
    'flux_bulge() / flux()'):

    - flux_{component}(): the flux of its component of the name: its
      light over the whole sky, the same from any side, before any
      opacity dims it (see Component.flux). It is that of its first line
      or band, as the galaxy emits it, in the unit of its light times
      arcsec^2, as the flux of a point. Of a light without a unit, that
      is the unit of the data times arcsec^2: of data per pixel, the sum
      of the pixels is the flux over the area of a pixel (arcsec^2)
    - flux(): the flux of all its components that emit, if their fluxes
      add up: all of the same line or band, in the same unit
    - abmag_{component}() and abmag(): the AB magnitude of the same
      light as an observer sees it, dimmed by the redshift of the
      galaxy, if it is a continuum of a unit (in a band, if the unit is
      per wavelength)

    Cones, whose walls cut each other, and disks with selection traits,
    which cut them, do not give their flux. The flux of a point without
    a name is its parameter flux.

    The functions of radii take numbers or arrays, and return arrays of
    their shape. They are of the mass of the galaxy and of what it gives
    its components (see GalaxyState): of a state that they are given, or
    of their own stage of the galaxy (see bind). They have their own
    stage and plans of the components, on the given driver and in
    float64, apart from those of the evaluations of the galaxy (which
    may run at the same time, e.g. in workers of threads;
    see WorkersThreads).

    Parameters
    ----------
    galaxy : Galaxy
        The galaxy.
    driver : Driver
        The driver where the components sample their profiles.
    sky_origin : tuple of float, optional
        The RA and Dec (degrees) of the origin of the frame of the
        parameters of the galaxy, which its image traits need
        (see GalaxyStage).
    cosmology : Cosmology, optional
        The cosmology of the galaxy (see GalaxyStage).
    """

    def __init__(
            self,
            galaxy: Galaxy,
            driver: Driver,
            sky_origin: tuple[float, float] | None = None,
            cosmology: Cosmology | None = None
    ):
        components = galaxy.components()
        self._galaxy = galaxy
        self._redshift = galaxy.redshift()
        self._stage = GalaxyStage(galaxy, driver, sky_origin, cosmology)
        self._suffixes = _profile_suffixes(galaxy)
        self._families = {
            i: tuple(components[i].profile_families())
            for i in self._suffixes}
        # The components of the suffixes have profiles
        self._profiles = {
            i: typing.cast(ComponentProfiles, components[i].profiles(driver))
            for i in self._suffixes}
        self._lights = _lights(galaxy)
        self._jansky = _jansky_factors(galaxy)
        self._names = function_names(galaxy)

    @staticmethod
    def family(name: str) -> str | None:
        """
        Return the family of the function of radii of a name (see the
        class): the name without the name of its mass component or disk
        (e.g. 'vcirc' of 'vcirc_halo'), or None if no function of radii
        has the name (e.g. 'kpc_per_arcsec').
        """
        family, _, own = name.partition('_')
        if family in _RADIAL_FAMILIES \
                and (not own or _RADIAL_FAMILIES[family][2]):
            return family
        return None

    @staticmethod
    def second_argument(name: str) -> str | None:
        """
        Return the name of the second argument of the function of radii
        of a name (e.g. 'direction' of speed_disk(R, direction)), or
        None if it takes the radii only.
        """
        return _SECOND_ARGUMENTS.get(GalaxyFunctions.family(name))

    @staticmethod
    def directions(name: str) -> tuple[str, ...] | None:
        """
        Return the directions that the function of radii of a name
        takes (e.g. 'rad' of speed_disk(R, direction)): of a speed,
        those of the velocity traits (see traits); of a dispersion,
        those of one that is not isotropic; None if it takes none.
        """
        return _DIRECTIONS.get(GalaxyFunctions.family(name))

    @staticmethod
    def of_mass(name: str) -> bool:
        """
        Check whether the function of radii of a name is of the mass of
        the galaxy (its circular velocity, enclosed mass or density
        slope, not the rotation or the dispersion of a disk).
        """
        return GalaxyFunctions.family(name) in _MASS_FAMILIES

    @staticmethod
    def radial_units(
            name: str
    ) -> tuple[u.UnitBase | None, u.UnitBase] | None:
        """
        Return the units of the values and of the radii of the function
        of radii of a name (see family; e.g. km/s and kpc of vcirc), or
        None if no function of radii has the name. The unit of the
        values of the density of a component is None: that of its
        density (e.g. of its light), which the name does not tell.
        """
        family = GalaxyFunctions.family(name)
        return None if family is None else _RADIAL_FAMILIES[family][:2]

    def halo_scales(self) -> dict[str, dict[str, u.UnitBase]]:
        """
        Return the names of the scales of its halos (see the class), of
        each halo by its name, with their units.
        """
        mass_model = self._galaxy.mass_model()
        return {} if mass_model is None else {
            halo.name(): {
                name: unit for name, (_, unit) in _scale_names(halo).items()}
            for halo in mass_model.scaled_halos()}

    def names(self) -> tuple[str, ...]:
        """Return the names of its functions (see the class)."""
        return self._names

    def bind(
            self,
            params: ParamValues,
            state: GalaxyState | None = None
    ) -> dict[str, Any]:
        """
        Return its functions (see the class) at the values of the
        parameters of the galaxy (see Galaxy.pdescs), by name.

        Parameters
        ----------
        params : ParamValues
            The values of the parameters of the galaxy.
        state : GalaxyState, optional
            The galaxy at the values, if evaluated (e.g. by its
            observation group): the functions take its mass and what it
            gives the components. By default, its own stage evaluates
            the mass here, and what the galaxy gives a disk once, when a
            function of the disk first needs it (see GalaxyStage.state).

        Returns
        -------
        dict
            The functions, by name.
        """
        if state is None:
            mass = self._stage.mass(params)
            state_of = functools.cache(functools.partial(
                self._stage.state, params=params, mass=mass))
        else:
            mass = state.mass

            def state_of(index: int) -> ComponentState | None:
                return state.states.get(index)
        functions: dict[str, Any] = {}
        if mass is not None:
            functions['vcirc'] = functools.partial(
                _vcirc, 'vcirc', mass.field.vcirc2)
            functions['vnewton'] = functools.partial(
                _vcirc, 'vnewton', functools.partial(
                    mass.model.vcirc2, params=mass.params,
                    context=mass.context))
            for cmp in mass.model.components():
                functions[f'vcirc_{cmp.name()}'] = functools.partial(
                    _vcirc, f'vcirc_{cmp.name()}', functools.partial(
                        _component_vcirc2, mass, cmp.name()))
            masses = {}
            if mass.model.gives_enclosed_mass():
                masses[''] = functools.partial(
                    mass.model.enclosed_mass, params=mass.params,
                    context=mass.context)
            for cmp in mass.model.components():
                if cmp.gives_enclosed_mass():
                    masses[f'_{cmp.name()}'] = functools.partial(
                        _component_enclosed_mass, mass, cmp.name())
            for suffix, enclosed in masses.items():
                functions[f'mass{suffix}'] = functools.partial(
                    _enclosed_mass, f'mass{suffix}', enclosed)
            for suffix, enclosed in masses.items():
                functions[f'slope{suffix}'] = functools.partial(
                    _density_slope, f'slope{suffix}', enclosed)
            scales = mass.model.halo_scales(mass.params, mass.context)
            for halo in mass.model.scaled_halos():
                functions |= {
                    name: getattr(scales[halo.name()], scale)
                    for name, (scale, _) in _scale_names(halo).items()}
        if (kpc_per_arcsec := self._stage.kpc_per_arcsec(params)) is not None:
            functions['kpc_per_arcsec'] = kpc_per_arcsec
        functions['redshift_at'] = functools.partial(
            _redshift_at, self._redshift)
        methods = dict(
            rotation=self._rotation, speed=self._speed,
            dispersion=self._dispersion, density=self._density,
            orientation=self._orientation)
        for i, suffix in self._suffixes.items():
            for family in self._families[i]:
                functions[f'{family}{suffix}'] = functools.partial(
                    methods[family], i, params, state_of)
        for suffix, indices in self._lights.items():
            functions[f'flux{suffix}'] = functools.partial(
                self._flux, indices, params, state_of)
            if (abmag := f'abmag{suffix}') in self._names:
                functions[abmag] = functools.partial(
                    self._abmag, indices, params, state_of)
        return functions

    def _flux(
            self,
            indices: tuple[int, ...],
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None]
    ) -> float:
        """
        Return the flux of the components of the given indices together,
        at the values of the parameters of the galaxy and with what it
        gives them (see _rotation).
        """
        return sum(
            self._component_flux(i, params, state_of) for i in indices)

    def _abmag(
            self,
            indices: tuple[int, ...],
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None]
    ) -> float:
        """
        Return the AB magnitude of the components of the given indices
        together, as _flux; NaN of a flux below 0.
        """
        flux_density = sum(
            self._component_flux(i, params, state_of)
            * self._jansky[i](systemic_velocity(
                self._galaxy.component_values(i, params)))[0]
            for i in indices)
        with np.errstate(divide='ignore', invalid='ignore'):
            return float(-2.5 * np.log10(flux_density / _AB_ZERO))

    def _component_flux(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None]
    ) -> float:
        """Return the flux of one component, as _flux."""
        component = self._galaxy.components()[index]
        return component.flux(
            self._galaxy.component_values(index, params),
            state_of(index) if component.light_takes_state() else None)

    def _rotation(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None],
            R: npt.ArrayLike
    ) -> np.ndarray:
        """
        Return the rotation (km/s) of the component of the given index
        at the radii R (arcsec), at the values of the parameters of the
        galaxy and with what its galaxy gives it (its state, by the
        index of its component; see ComponentProfiles).
        """
        radii = self._radii(index, R, 'rotation')
        return self._profiles[index].rotation(
            self._galaxy.component_values(index, params), state_of(index), radii.ravel()
        ).reshape(radii.shape)

    def _speed(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None],
            R: npt.ArrayLike,
            direction: str
    ) -> np.ndarray:
        """
        Return the speed (km/s) along a direction of the component of
        the given index at the radii R (arcsec), as _rotation.
        """
        radii = self._radii(index, R, 'speed')
        return self._profiles[index].speed(
            self._galaxy.component_values(index, params), state_of(index), radii.ravel(),
            direction).reshape(radii.shape)

    def _dispersion(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None],
            R: npt.ArrayLike,
            direction: str | None = None
    ) -> np.ndarray:
        """
        Return the dispersion (km/s) of the component of the given index
        at the radii R (arcsec), along the direction if given, as
        _rotation.
        """
        radii = self._radii(index, R, 'dispersion')
        return self._profiles[index].dispersion(
            self._galaxy.component_values(index, params), state_of(index), radii.ravel(),
            direction).reshape(radii.shape)

    def _density(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None],
            R: npt.ArrayLike
    ) -> np.ndarray:
        """
        Return the density of the component of the given index seen
        face-on at the radii R (arcsec), at the values of the parameters
        of the galaxy (it takes nothing from its galaxy).
        """
        radii = self._radii(index, R, 'density')
        return self._profiles[index].density(
            self._galaxy.component_values(index, params), radii.ravel()
        ).reshape(radii.shape)

    def _orientation(
            self,
            index: int,
            params: ParamValues,
            state_of: Callable[[int], ComponentState | None],
            R: npt.ArrayLike,
            which: str
    ) -> np.ndarray:
        """
        Return the position angle or the inclination (which: 'posa' or
        'incl'; degrees) of the component of the given index at the
        radii R (arcsec), at the values of the parameters of the galaxy,
        as it is seen (see Galaxy.turned).
        """
        radii = self._radii(index, R, 'orientation')
        values = self._galaxy.component_values(index, params)

        def angle(name: str) -> np.ndarray:
            return self._profiles[index].orientation(
                values, radii.ravel(), name)
        turn = self._galaxy.turn()
        angles = angle(which) if turn is None else getattr(
            turn.rings(angle('posa'), angle('incl')), which)
        return angles.reshape(radii.shape)

    def _radii(self, index: int, R: npt.ArrayLike, what: str) -> np.ndarray:
        """
        Return the radii R (arcsec) of a function of a profile of the
        component of the given index, as an array of floats
        (see _checked_radii).
        """
        return _checked_radii(f'{what}{self._suffixes[index]}', R)


def function_names(galaxy: Galaxy) -> tuple[str, ...]:
    """
    Return the names of the functions of a galaxy (see GalaxyFunctions),
    without planning them.
    """
    mass_model = galaxy.mass_model()
    names = []
    if mass_model is not None:
        names += ['vcirc', 'vnewton'] + [
            f'vcirc_{cmp.name()}' for cmp in mass_model.components()]
        if mass_model.gives_enclosed_mass():
            names += ['mass']
        names += [
            f'mass_{cmp.name()}' for cmp in mass_model.components()
            if cmp.gives_enclosed_mass()]
        if mass_model.gives_enclosed_mass():
            names += ['slope']
        names += [
            f'slope_{cmp.name()}' for cmp in mass_model.components()
            if cmp.gives_enclosed_mass()]
        for halo in mass_model.scaled_halos():
            names += _scale_names(halo)
    if galaxy.distance() is not None:
        names += ['kpc_per_arcsec']
    names += ['redshift_at']
    for index, suffix in _profile_suffixes(galaxy).items():
        names += [
            f'{family}{suffix}'
            for family in galaxy.components()[index].profile_families()]
    lights, jansky = _lights(galaxy), _jansky_factors(galaxy)
    names += [f'flux{suffix}' for suffix in lights]
    names += [
        f'abmag{suffix}' for suffix, indices in lights.items()
        if jansky.keys() >= set(indices)]
    return tuple(names)


def _scale_names(halo: Halo) -> dict[str, tuple[str, u.UnitBase]]:
    """
    Return the names of the scales of a halo (see GalaxyFunctions), each
    with its name in HaloScales and its unit.
    """
    overdensity = {
        f'{letter}{halo.overdensity()}': scale
        for letter, scale in _OVERDENSITY_SCALES.items()}
    return {
        f'{name}_{halo.name()}': scale
        for name, scale in (overdensity | _PROFILE_SCALES).items()}


def component_function(
        galaxy: Galaxy, index: int, family: str
) -> str | None:
    """
    Return the name of the function of a family of profiles
    (e.g. 'rotation') of the component of the given index of a galaxy
    (see GalaxyFunctions: e.g. 'rotation_gas'), or None if it has none.
    """
    suffix = _profile_suffixes(galaxy).get(index)
    if suffix is None \
            or family not in galaxy.components()[index].profile_families():
        return None
    return f'{family}{suffix}'


def function_radius_range(
        galaxy: Galaxy, name: str
) -> tuple[float, float] | None:
    """
    Return the range of the radii (arcsec) of the function of a profile
    of a component of the name (e.g. rotation_gas) of a galaxy, without
    planning it (see Component.profile_families); None for its other
    functions, of any radius.
    """
    for index, suffix in _profile_suffixes(galaxy).items():
        families = galaxy.components()[index].profile_families()
        for family, radii in families.items():
            if name == f'{family}{suffix}':
                return radii
    return None


def _redshift_at(redshift: float, v: npt.ArrayLike) -> np.ndarray:
    """
    Return the redshift of a galaxy of the given redshift at the
    systemic velocities v (km/s; see GalaxyFunctions).
    """
    return (1 + redshift) * doppler(np.asarray(v, dtype=float)) - 1


def _vcirc(
        function: str,
        vcirc2: Callable[[np.ndarray], np.ndarray],
        R: npt.ArrayLike
) -> np.ndarray:
    """
    Return a circular velocity (km/s, signed) of the function of the
    given name, from its square (vcirc2, of radii in kpc), at the radii
    R (kpc).

    Raises
    ------
    ValueError
        If a radius is negative or not finite.
    """
    radii = _checked_radii(function, R)
    v2 = vcirc2(radii.ravel())
    return (np.sign(v2) * np.sqrt(np.abs(v2))).reshape(radii.shape)


def _component_vcirc2(
        mass: GalaxyMass, name: str, R: np.ndarray
) -> np.ndarray:
    """
    Return the Newtonian square of the circular velocity ((km/s)^2) of
    the mass component of the given name of the mass of a galaxy, at the
    radii R (kpc).
    """
    return mass.model.vcirc2_components(R, mass.params, mass.context)[name]


def _enclosed_mass(
        function: str,
        masses: Callable[[np.ndarray], np.ndarray],
        r: npt.ArrayLike
) -> np.ndarray:
    """
    Return an enclosed mass (Msun) of the function of the given name (of
    radii in kpc) at the radii r (kpc).

    Raises
    ------
    ValueError
        If a radius is negative or not finite.
    """
    radii = _checked_radii(function, r)
    return np.reshape(masses(radii.ravel()), radii.shape)


def _component_enclosed_mass(
        mass: GalaxyMass, name: str, r: np.ndarray
) -> np.ndarray:
    """
    Return the mass (Msun) of the mass component of the given name of
    the mass of a galaxy within the spheres of the radii r (kpc), in its
    context (e.g. a contracted halo, with the baryons it responds to).
    """
    return mass.model.enclosed_mass_components(
        r, mass.params, mass.context)[name]


def _density_slope(
        function: str,
        masses: Callable[[np.ndarray], np.ndarray],
        r: npt.ArrayLike
) -> np.ndarray:
    """
    Return the logarithmic slope of a spherically averaged density
    (see GalaxyFunctions), of the enclosed masses of the function of the
    given name (of radii in kpc), at the radii r (kpc). With

        L(s) = ln M(e^s),  rho = M L' / (4 pi r^3)

    the slope is

        d ln rho / d ln r = L' + L'' / L' - 3

    by central differences of the step _SLOPE_STEP in s; NaN where L' is
    not positive (no density).

    Raises
    ------
    ValueError
        If a radius is not positive or not finite.
    """
    radii = _checked_radii(function, r, positive=True)
    s, h = np.log(radii.ravel()), _SLOPE_STEP
    with np.errstate(divide='ignore', invalid='ignore'):
        lo, mid, hi = (np.log(masses(np.exp(s + d))) for d in (-h, 0, h))
        first = (hi - lo) / (2 * h)
        second = (hi - 2 * mid + lo) / h ** 2
        slope = np.where(first > 0, first + second / first - 3, np.nan)
    return slope.reshape(radii.shape)


def _profile_suffixes(galaxy: Galaxy) -> dict[int, str]:
    """
    Return the components of a galaxy with profiles
    (see Component.profile_families), by their index: the suffixes of
    their functions (see GalaxyFunctions).
    """
    return {
        i: '' if cmp.name() is None else f'_{cmp.name()}'
        for i, cmp in enumerate(galaxy.components())
        if cmp.profile_families()}


def _lights(galaxy: Galaxy) -> dict[str, tuple[int, ...]]:
    """
    Return the lights of a galaxy with a flux (see GalaxyFunctions), by
    the suffix of their functions: that of all its components that emit,
    if it has one, without a suffix, and that of each component; the
    indices of the components of each.
    """
    components = galaxy.components()
    emitting = [
        i for i, cmp in enumerate(components) if cmp.light() is not None]
    lights = {
        '' if cmp.name() is None else f'_{cmp.name()}': (i,)
        for i, cmp in enumerate(components) if cmp.gives_flux()}
    if emitting and all(
            components[i].gives_flux()
            and components[i].light().adds_to(components[emitting[0]].light())
            for i in emitting):
        lights = {'': tuple(emitting)} | lights
    # The parameter flux of a point without a name is its flux
    return {
        suffix: indices for suffix, indices in lights.items()
        if f'flux{suffix}' not in galaxy.pdescs()}


def _jansky_factors(galaxy: Galaxy) -> dict[int, Callable[[float], np.ndarray]]:
    """
    Return the factors of the fluxes of the components of a galaxy to
    the flux densities that an observer sees (see Light.jansky_factors),
    by the index of the component, of those that have one.
    """
    return {
        i: factors for i, cmp in enumerate(galaxy.components())
        if (light := cmp.light()) is not None
        and (factors := light.jansky_factors(galaxy.redshift())) is not None}


def _checked_radii(
        function: str, R: npt.ArrayLike, positive: bool = False
) -> np.ndarray:
    """
    Return the radii R of the function of the given name, as an array of
    floats.

    Raises
    ------
    ValueError
        If a radius is not finite, or is negative (or 0, if they must be
        positive).
    """
    radii = np.asarray(R, dtype=float)
    above = radii > 0 if positive else radii >= 0
    if not np.all(np.isfinite(radii) & above):
        raise ValueError(
            f"{function}: the radii must be finite and "
            f"{'positive' if positive else 'at least 0'}; they are {radii}")
    return radii
