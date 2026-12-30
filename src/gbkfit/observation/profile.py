"""
The observation of profiles of a galaxy: the values of functions of the
galaxy at radii (e.g. its rotation curve).
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, TypeAlias

import astropy.units as u
import numpy as np
from annotated_types import Gt, Le
from astropy.table import Table

import gbkfit.units
from gbkfit.config import InputError, Unit, check_options
from gbkfit.cosmology import DistanceMpc
from gbkfit.dataset import Data, Dataset, DatasetProfile, check_profile_radii
from gbkfit.driver import Driver
from gbkfit.grid import make_grid
from gbkfit.io import Beam
from gbkfit.model import (
    DataUnit, Extras, GalaxyFunctions, Reference, SceneState)
from gbkfit.params import ParamDesc, ParamScalarDesc, ParamValues
from .noise import Noise, noise_parser
from .plan import HostModelData, ModelData, ModelItem, ObservationPlan
from .observation import (
    DataProperties, Observation, SeenGalaxies, needed_without_data)


__all__ = [
    'ObservationProfile'
]


# The families of the functions of rotation velocities
# (see GalaxyFunctions.family), which an inclination scales
_ROTATIONS = ('vcirc', 'vnewton', 'rotation')

# The inclination of a deprojected rotation curve (see inclination)
_Inclination: TypeAlias = Annotated[float, Gt(0), Le(90), Unit('deg')]


class ObservationProfile(Observation):
    """
    An observation of profiles of a galaxy (e.g. its rotation curve):
    the values of functions of the galaxy at radii, compared with a
    table of them. The functions are those of GalaxyFunctions
    (e.g. vcirc, the circular velocity of its mass), and the table is a
    DatasetProfile (see Observation).

    Its data items are named after the functions they measure, in their
    units: of its mass, vcirc, vnewton and vcirc_{component} (km/s),
    mass and mass_{component} (Msun), slope and slope_{component} (no
    unit); of its disks, rotation_{component} and
    dispersion_{component} (km/s; rotation and dispersion for a disk
    without a name).

    Its radii are angles or lengths (see DatasetProfile). In the galaxy,
    angles are lengths at its distance, and so are lengths measured at a
    distance (their angles are the lengths over it): e.g. the radii of a
    table in kpc, at the distance it was made at, follow a fitted
    distance. Lengths without a distance are physical radii
    (e.g. galactocentric, in the Milky Way). The functions of the mass
    take the radii in kpc, by the distance of the galaxy where they are
    angles; those of the disks in arcsec, which radii of physical
    lengths are not.

    A rotation curve deprojected at an inclination i0 (e.g. of a fit of
    tilted rings) can take the inclination of the galaxy as a parameter
    (see inclination): the rotation velocities of its model (vcirc,
    vnewton, vcirc_*, rotation_*) are then times sin(incl) / sin(i0),
    compared with the data and their errors as they are, as the
    chi-square of the data and their errors deprojected at incl
    (e.g. the fits of SPARC of Li et al. 2018).

    It sees one galaxy, whole (of several, the one that its group
    chooses for it; see ObservationGroup: seen). Its model is evaluated
    in float64, from the state of the galaxy that is evaluated once for
    all the observations of the galaxy (see GalaxyState), with the
    profiles of the disks sampled on its driver, and copied to its
    driver.

    Data it is made for (a DatasetProfile, see Observation.from_data)
    give its functions, radii and assumed distance (given too, they
    serve only without data, and are left out with a line in the log);
    without data, its functions and radii are required. Its model is
    compared with them in the units of its functions
    (see compared_data).

    Parameters
    ----------
    functions : Sequence of str, optional
        The functions it measures (its data items); with data, those of
        the data.
    radii : Quantity, optional
        The radii; with data, those of the data.
    assumed_distance : Quantity, optional
        The distance of radii in lengths that were measured at one; with
        data, that of the data.
    inclination : float, optional
        The inclination (degrees) at which its rotation velocities were
        deprojected: its parameter '{name}_incl' is then the inclination
        of the galaxy (degrees), and its name is required.
    noise, name
        See Observation.

    Raises
    ------
    ValueError
        If its functions or its radii are not given, an item is not a
        function of radii, the radii or the distance are invalid
        (see check_profile_radii), a slope has a radius of 0, the
        inclination is not above 0 and at most 90, or it has no name or
        no rotation velocities, or see Observation.

    References
    ----------
    Li, P., Lelli, F., McGaugh, S., & Schombert, J. 2018, A&A, 615, A3
    """

    dataset_class = DatasetProfile

    # What a new profile starts with (see start_config): the circular
    # velocity at 10 radii, a kpc apart
    config_start = dict(
        functions=['vcirc'],
        radii=dict(value=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], unit='kpc'))

    config_titles = dict(
        functions='Functions',
        radii='Radii',
        assumed_distance='Assumed distance',
        inclination='Deprojection inclination')

    @staticmethod
    def type() -> str:
        return 'profile'

    @staticmethod
    def type_title() -> str:
        return 'Radial profiles'

    def dump(
            self, prefix: str = '', dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        """
        Dump the observation to its configuration.

        Its options that its data give, if it is made for data, are left
        out (see options_from_data); it has no data (a setup makes it
        for its dataset).

        Parameters
        ----------
        prefix : str, optional
            The start of the names of the files of its options
            (see Noise.dump).
        dump_path : bool, optional
            Whether the configuration has the paths of the files, or
            only their names.
        overwrite : bool, optional
            Whether to overwrite existing files.

        Returns
        -------
        dict
            The options.
        """
        info = {} if self._name is None else dict(name=self._name)
        if self._inclination is not None:
            info['inclination'] = self._inclination
        if self._noise is not None:
            info['noise'] = noise_parser.dump(
                self._noise, prefix=prefix, dump_path=dump_path,
                overwrite=overwrite)
        if self._data_properties is not None:
            return info
        return info | _profile_options(
            self.keys(), self._radii, self._assumed_distance)

    @classmethod
    def options_from_data(cls, dataset: Dataset) -> tuple[str, ...]:
        return 'functions', 'radii', 'assumed_distance'

    @classmethod
    def _options_from_data(
            cls, dataset: DatasetProfile, options: dict[str, Any]
    ) -> dict[str, Any]:
        distance = dataset.assumed_distance()
        return dict(
            functions=tuple(dataset.keys()), radii=dataset.radii(),
            assumed_distance=None if distance is None
            else float(distance.to_value(u.Mpc)))

    @classmethod
    def data_options(
            cls,
            dataset: Dataset,
            prefix: str | None = None,
            dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        cls.check_dataset_class(dataset)
        return _profile_options(
            tuple(dataset.keys()), dataset.radii(),
            dataset.assumed_distance())

    def __init__(
            self,
            functions: Sequence[str] | None = None,
            radii: u.Quantity | None = None,
            assumed_distance: DistanceMpc | None = None,
            inclination: _Inclination | None = None,
            noise: Noise | None = None,
            name: str | None = None
    ):
        check_options(ObservationProfile.__init__, locals())
        if assumed_distance is not None:
            assumed_distance = assumed_distance * u.Mpc
        needed_without_data([
            name for name, value in
            (('functions', functions), ('radii', radii)) if value is None])
        keys = tuple(functions)
        for key in keys:
            if GalaxyFunctions.family(key) is None:
                raise InputError(
                    f"{key!r} is not a function of radii of galaxies (e.g. "
                    f"vcirc, vcirc_halo, mass, slope, rotation_gas, "
                    f"dispersion_gas; see GalaxyFunctions)", ['functions'])
            if (second := GalaxyFunctions.second_argument(key)) is not None:
                raise InputError(
                    f"{key!r} takes its {second} besides the radii: a "
                    f"profile is of functions of the radii only (e.g. "
                    f"rotation, dispersion)", ['functions'])
        radii, assumed_distance = check_profile_radii(
            radii, assumed_distance)
        if any(radii == 0) and any(
                GalaxyFunctions.family(key) == 'slope' for key in keys):
            raise InputError("slopes need radii above 0", ['radii'])
        if inclination is not None:
            if name is None:
                raise InputError(
                    "a profile with an inclination needs a name, which "
                    "names its parameter ('{name}_incl')", ['name'])
            if not any(
                    GalaxyFunctions.family(key) in _ROTATIONS
                    for key in keys):
                raise InputError(
                    "an inclination scales rotation velocities (e.g. vcirc, "
                    "rotation_gas); the profile has none", ['inclination'])
        self._radii = radii
        self._assumed_distance = assumed_distance
        self._inclination = (
            None if inclination is None else float(inclination))
        # Slopes have no values where the galaxy has no density
        super().__init__(
            keys, noise, name,
            model_can_have_missing_values=any(
                GalaxyFunctions.family(key) == 'slope' for key in keys))

    def radii(self) -> u.Quantity:
        """Return the radii."""
        return self._radii

    def assumed_distance(self) -> u.Quantity | None:
        """
        Return the distance of radii in lengths that were measured at
        one, if given.
        """
        return self._assumed_distance

    def inclination(self) -> float | None:
        """
        Return the inclination at which its rotation velocities were
        deprojected (degrees), if given.
        """
        return self._inclination

    def takes_mass(self) -> bool:
        return any(GalaxyFunctions.of_mass(name) for name in self.keys())

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return its parameters: the inclination of the galaxy,
        '{name}_incl', if it has an inclination (see the class).
        """
        param = self._inclination_param()
        inclination = {} if param is None else {param: ParamScalarDesc(
            title='Inclination',
            desc=f"the inclination of the galaxy, of observation "
                 f"{self._name}, whose rotation velocities were deprojected "
                 f"at {self._inclination:g} degrees", unit='deg',
            default=self._inclination)}
        return inclination

    def _inclination_param(self) -> str | None:
        """
        Return the name of the parameter of the inclination, if any.
        """
        return None if self._inclination is None else f'{self._name}_incl'

    def make_dataset(self, items: Mapping[str, Data]) -> Dataset:
        """
        Make the table of data items of its functions (e.g. mock data)
        at its radii (see DatasetProfile).
        """
        return DatasetProfile(
            items, self._radii,
            None if self._assumed_distance is None
            else self._assumed_distance.to_value(u.Mpc))

    def data_unit(self) -> DataUnit | None:
        """Return None: its data are not of light."""
        return None

    def dtype(self) -> np.dtype:
        """Return the floating type of its model: float64."""
        return np.dtype(np.float64)

    def check_dataset(self, dataset: Dataset) -> None:
        # Also a table of its functions at its radii and distance, in
        # units of the kinds of theirs, see _checked_data
        super().check_dataset(dataset)
        self._in_units_of_functions(dataset)

    def _data_properties_of(self, dataset: Dataset) -> DataProperties:
        # Of the data in the units of its functions, which its model
        # takes, see compared_data
        return super()._data_properties_of(
            self._in_units_of_functions(dataset))

    def compared_data(self, dataset: Dataset) -> Dataset:
        """
        Return a dataset as its model is compared with it
        (see Observation.compared_data): in the units of its functions,
        converted from other units of their kinds (e.g. m/s).
        """
        return self._in_units_of_functions(super().compared_data(dataset))

    def _in_units_of_functions(self, dataset: Dataset) -> DatasetProfile:
        """
        Return a dataset of it in the units of its functions
        (see _checked_data).
        """
        return _checked_data(
            dataset, self.keys(), self._radii, self._assumed_distance)

    def _constructor_options(self) -> dict[str, Any]:
        distance = self._assumed_distance
        return dict(
            functions=self.keys(), radii=self._radii,
            assumed_distance=None if distance is None
            else float(distance.to_value(u.Mpc)),
            inclination=self._inclination, noise=self._noise,
            name=self._name)

    def same_plan(self, other: Observation, seen: SeenGalaxies) -> bool:
        """
        Check whether its plan is also that of another observation
        (see Observation.same_plan): its plan takes the functions, the
        radii and their assumed distance of its data, and the
        inclination.
        """
        if (not isinstance(other, ObservationProfile)
                or not super().same_plan(other, seen)):
            return False
        # The radii as the plan takes them: in arcsec, or in kpc
        return (
            self.keys() == other.keys()
            and all(_same_radii(a, b) for a, b in zip(
                self._radii_of(), other._radii_of()))
            and self._inclination == other._inclination)

    def output(
            self,
            data: np.ndarray,
            unit: u.UnitBase | None = None,
            beam: Beam | None = None
    ) -> Table:
        """
        Return an array of the form of its data as an output: a table of
        its radii ('radius') and the values ('value', in the unit, if
        given); they have no beam.
        """
        values = np.asarray(data)
        return Table(dict(
            radius=self._radii,
            value=values if unit is None else values * unit))

    def check(self, seen: SeenGalaxies) -> None:
        """
        Check that it sees one galaxy, whole, which has its functions,
        those of a component at radii in angles, in their range
        (see Galaxy.function_radius_range and Observation.check), and a
        distance for those of radii in kpc at radii in angles (or
        lengths measured at a distance).

        Raises
        ------
        ValueError
            If it sees several galaxies, or some components of one, the
            galaxy does not have a function, a function of a component
            is at radii of physical lengths or out of its range, or one
            of radii in kpc is at radii in angles and the galaxy has no
            distance.
        """
        if len(seen.galaxies) > 1:
            raise ValueError(
                f"a profile is of one galaxy; it sees {list(seen.labels)}: "
                f"choose one (the option seen of its group)")
        if seen.components[0] is not None:
            raise ValueError(
                "a profile is of a whole galaxy: choose the galaxy, not its "
                "components (the option seen of its group)")
        galaxy, label = seen.galaxies[0], seen.labels[0]
        names = galaxy.function_names()
        if missing := [k for k in self.keys() if k not in names]:
            raise ValueError(
                f"galaxy {label} has no functions {missing}; its functions "
                f"are {list(names)}")
        arcsec, _ = self._radii_of()
        if arcsec is not None and galaxy.distance() is None and (kpc := [
                key for key in self.keys()
                if GalaxyFunctions.radial_units(key)[1] != u.arcsec]):
            raise ValueError(
                f"the functions {kpc} are of radii in kpc, and the radii of "
                f"the profile are angles (or lengths measured at a "
                f"distance): galaxy {label} needs a distance (e.g. "
                f"distance: {{type: parameter}})")
        for key in self.keys():
            bounds = galaxy.function_radius_range(key)
            if bounds is None:
                continue
            if arcsec is None:
                raise ValueError(
                    f"{key} is a function of a component, of radii in angles; "
                    f"the radii are physical lengths (they have no distance)")
            if not np.all((bounds[0] <= arcsec) & (arcsec <= bounds[1])):
                raise ValueError(
                    f"the radii of {key} must be from {bounds[0]:g} to "
                    f"{bounds[1]:g} arcsec; they are {arcsec} arcsec")

    def _radii_of(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """
        Return its radii as angles (arcsec) if they are, or have a
        distance, or else as physical lengths (kpc).
        """
        if self._radii.unit.is_equivalent(u.arcsec):
            return self._radii.to_value(u.arcsec), None
        if self._assumed_distance is not None:
            return (self._radii / self._assumed_distance).to_value(
                u.arcsec, u.dimensionless_angles()), None
        return None, self._radii.to_value(u.kpc)

    def plan(
            self,
            driver: Driver,
            seen: SeenGalaxies,
            reference: Reference | None
    ) -> ObservationPlan:
        """
        Plan the evaluation of its model (see ObservationGroup.plan):
        the functions of the galaxy it sees at its radii
        (see GalaxyFunctions), which are intrinsic to it: no lens bends
        them.

        Parameters
        ----------
        driver : Driver
            The driver it is evaluated on.
        seen : SeenGalaxies
            The galaxy it sees.
        reference : Reference, optional
            The reference values of the parameters, which it does not
            take.

        Returns
        -------
        ObservationPlan
            The plan.
        """
        galaxy, mapping = seen.galaxies[0], seen.mappings[0]
        functions = galaxy.plan_functions(
            seen.sky_origin, driver, seen.cosmology)
        arcsec, kpc = self._radii_of()
        inclination = None
        if self._inclination is not None:
            inclination = (
                self._inclination_param(),
                np.sin(np.radians(self._inclination)),
                tuple(k for k in self.keys()
                      if GalaxyFunctions.family(k) in _ROTATIONS))
        return _ProfilePlan(
            functions, mapping, self.keys(), arcsec, kpc, inclination, driver)


def _same_radii(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    """Return whether two arrays of radii, or None, are the same."""
    if a is None or b is None:
        return a is b
    return np.array_equal(a, b)


def _profile_options(
        functions: Sequence[str],
        radii: u.Quantity,
        distance: u.Quantity | None
) -> dict[str, Any]:
    """
    Return the configuration of the functions, the radii and the assumed
    distance of a profile (see ObservationProfile).
    """
    info = dict(
        functions=list(functions),
        radii=dict(
            value=radii.value.tolist(),
            unit=gbkfit.units.format_unit(radii.unit)))
    if distance is not None:
        info['assumed_distance'] = float(distance.to_value(u.Mpc))
    return info


def _checked_data(
        dataset: Dataset,
        keys: Sequence[str],
        radii: u.Quantity,
        distance: u.Quantity | None
) -> DatasetProfile:
    """
    Return a dataset of the data of a profile of the given functions,
    radii and distance (a table of it, see DatasetProfile, of those
    functions, at those radii and distance), each in the unit of its
    function: converted from another unit of its kind (e.g. m/s), or
    taken to be in it without a unit. The density of a component has the
    unit of its light, which a name does not tell: its data are taken
    as they are.

    Raises
    ------
    ValueError
        If it is not, or the unit of a data item is not of the kind of
        that of its function.
    """
    if not isinstance(dataset, DatasetProfile):
        raise ValueError(
            f"the data of a profile are a table of it (DatasetProfile); "
            f"they are {type(dataset).__name__}")
    if set(dataset.keys()) != set(keys):
        raise ValueError(
            f"the profile has the functions {sorted(keys)}, but the data "
            f"have {sorted(dataset.keys())}")
    given = dataset.assumed_distance()
    same_distance = (
        given is None if distance is None
        else given is not None and u.isclose(given, distance))
    if (dataset.radii().unit != radii.unit
            or not np.array_equal(dataset.radii(), radii)
            or not same_distance):
        raise ValueError(
            "the data are not at the radii of the profile, or of their "
            "distance")
    items = {}
    for key in keys:
        item = dataset[key]
        unit = item.unit()
        expected = GalaxyFunctions.radial_units(key)[0]
        if expected is None or unit is None or unit == expected:
            items[key] = item
            continue
        if not unit.is_equivalent(expected):
            raise ValueError(
                f"the data of {key} are in {unit}; give them in a unit of "
                f"{expected}, the unit of the function")
        items[key] = item.to_unit(expected)
    if all(items[key] is dataset[key] for key in keys):
        return dataset
    return DatasetProfile(
        items, dataset.radii(),
        None if distance is None else distance.to_value(u.Mpc))


class _ProfilePlan(ObservationPlan):
    """
    The evaluation of a profile (see ObservationProfile): the functions
    of its galaxy, the mapping of the parameters of the galaxy to those
    of the observation group, the names of the functions, the radii as
    angles (arcsec) or as physical lengths (kpc), the inclination, if
    any (the name of its parameter, the sine of the inclination of the
    data and the functions it scales), and the driver of the model data.
    """

    def __init__(
            self,
            functions: GalaxyFunctions,
            mapping: dict[str, str],
            keys: tuple[str, ...],
            arcsec: np.ndarray | None,
            kpc: np.ndarray | None,
            inclination: tuple[str, float, tuple[str, ...]] | None,
            driver: Driver
    ):
        self._functions = functions
        self._mapping = mapping
        self._keys = keys
        self._arcsec = arcsec
        self._kpc = kpc
        self._inclination = inclination
        self._driver = driver
        size = (arcsec if kpc is None else kpc).size
        self._model = {
            key: driver.mem_alloc_d(size, np.float64) for key in keys}
        # The grid of the noise of mock data
        self._noise_grid = make_grid((size,), (1,), (0,), (0,))

    def evaluate(
            self,
            params: ParamValues,
            state: SceneState,
            out_extra: Extras | None
    ) -> ModelData:
        values = self._values(params, state)
        for key, value in values.items():
            self._driver.mem_copy_h2d(value, self._model[key])
        return {key: ModelItem(self._model[key]) for key in self._keys}

    def mock(
            self,
            params: ParamValues,
            state: SceneState,
            noise: Noise,
            rng: np.random.Generator,
            ndraws: int
    ) -> tuple[list[HostModelData], dict[str, np.ndarray]]:
        values = self._values(params, state)
        grid = self._noise_grid
        draws = [
            {key: ModelItem(value + noise.draw(rng, grid, None, value))
             for key, value in values.items()}
            for _ in range(ndraws)]
        errors = {
            key: noise.sigma(grid, value) for key, value in values.items()}
        return draws, errors

    def has_exact_errors(self) -> bool:
        return True

    def _values(
            self,
            params: ParamValues,
            state: SceneState
    ) -> dict[str, np.ndarray]:
        """
        Return the values of the functions at the radii, on the host, at
        the parameters of the observation group, of the state of the
        galaxy, scaled by the inclination, if any.
        """
        own = {name: params[full] for name, full in self._mapping.items()}
        bound = self._functions.bind(own, state.galaxies[0])
        values = {}
        for key in self._keys:
            if GalaxyFunctions.radial_units(key)[1] == u.arcsec:
                radii = self._arcsec
            elif self._kpc is not None:
                radii = self._kpc
            else:
                radii = self._arcsec * bound['kpc_per_arcsec']
            values[key] = np.asarray(bound[key](radii), dtype=np.float64)
        if self._inclination is not None:
            param, sin_data, scaled = self._inclination
            factor = np.sin(np.radians(params[param])) / sin_data
            for key in scaled:
                values[key] = values[key] * factor
        return values
