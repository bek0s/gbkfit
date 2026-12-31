"""
The base of the observations: how the model of galaxies gives data of
one kind, alone or made for a dataset (see Observation), what an
observation made for data keeps of them (see DataProperties), the
galaxies an observation sees (see SeenGalaxies), and the frame of an
observation on the sky (see SkyFrame).
"""

import abc
import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self

import astropy.units
import numpy as np
from astropy.table import Table

from gbkfit.config import (
    InputError, TypedParser, TypedSerializable, check_name, constructor_of,
    describe_typed_class, parse_options_for_callable, raise_all)
from gbkfit.cosmology import Cosmology
from gbkfit.dataset import Data, Dataset, Deferred
from gbkfit.driver import Driver
from gbkfit.grid import GridData, SkyProjection, SpectraData
from gbkfit.io import Beam
from gbkfit.lensing import MultiPlane
from gbkfit.model import (
    DataUnit, DepthUnit, ExtentCut, Galaxy, Reference)
from gbkfit.params import ParamDesc, ParamValues
from .noise import Noise
from .plan import FluxScale, Linearity, ObservationPlan

if TYPE_CHECKING:
    from ._frames import FrameShift


__all__ = [
    'DataProperties',
    'Observation',
    'SeenGalaxies',
    'SeenPlane',
    'SkyFrame',
    'needed_without_data',
    'observation_parser'
]


_log = logging.getLogger(__name__)


class DataProperties(NamedTuple):
    """
    What data say about how they were measured, which an observation
    made for them keeps (see Observation.from_data): never their values,
    which stay in the data.

    Attributes
    ----------
    options : tuple of str
        The names of the options of the observation that the data gave
        (see Observation.options_from_data).
    units : dict
        The unit and the beam of each data item, by name (None for those
        it lacks).
    correlated_noise : bool
        Whether the noise of a data item is correlated (see Data).
    measured : Deferred, optional
        The pixels where the data have a value that counts
        (see DatasetGrid.counted_pixels), read when first used; None for
        data not on pixels (e.g. regions, or visibilities).
    footprint : Deferred, optional
        Where the instrument looked
        (see DatasetGrid.deferred_footprint), read when first used; None
        for data without one.
    projection : SkyProjection, optional
        How the sky is projected on the pixels of the data (see Coords);
        None for data without pixels on the sky, or that do not say.
    """
    options: tuple[str, ...]
    units: dict[str, tuple[astropy.units.UnitBase | None, Beam | None]]
    correlated_noise: bool
    measured: Deferred | None
    footprint: Deferred | None
    projection: SkyProjection | None = None

    def same(self, other: DataProperties) -> bool:
        """
        Check whether other data say the same of how they were measured
        (arrays, e.g. the beams of each channel, compared by value;
        those read when first used are read only if they are not the
        same, of the same data, see _same_values).
        """
        return (
            self.options == other.options
            and self.units.keys() == other.units.keys()
            and all(_same_values(self.units[key], other.units[key])
                    for key in self.units)
            and self.correlated_noise == other.correlated_noise
            and _same_values(self.measured, other.measured)
            and _same_values(self.footprint, other.footprint)
            and self.projection == other.projection)


class SeenPlane(NamedTuple):
    """
    A plane of the galaxies an observation sees (see SeenGalaxies),
    drawn as one scene (see Scene): its galaxies, by their positions
    among those the observation sees, their order along the line of
    sight, front to back (in units of their positions among those of the
    plane, see DepthUnit; None if not given), and the plane of the
    multi-plane of the group whose rays draw them (see MultiPlane), or
    None for the image plane.

    Without lenses, an observation sees one plane, of all the galaxies
    it sees, in the depth order of the group. With lenses, the planes of
    the multi-plane up to the first with lenses are one, the image
    plane, whose light no lens bends: their galaxies by redshift, those
    of each in the depth order. Each plane of the multi-plane behind it
    is a plane of its own, whose light the lenses in front bend
    (see MultiPlane.lensed). The planes without galaxies seen are left
    out.
    """
    galaxies: tuple[int, ...]
    order: tuple[DepthUnit, ...] | None
    traced: int | None


class SeenGalaxies(NamedTuple):
    """
    The galaxies an observation sees (see ObservationGroup and its
    option seen): the galaxies, the components of each that it sees, by
    their indices (None for all whose light it sees), the mapping of the
    parameters of each to those of the observation group, their labels
    (the id 'galaxy' of their extra outputs), their planes, near to far
    (see SeenPlane), the RA and Dec (degrees) of the origin of the frame
    of their parameters (that of the first observation on the sky; None
    without one), their cosmology (see ObservationGroup), the paths of
    the light of the planes of the group through its lenses, if it has
    any (see MultiPlane), the mapping of the parameters of each lens of
    the multi-plane to those of the group, and how the observation moves
    what it sees into its frame (see FrameShift): the rays of its pixels
    meet the lenses moved as the galaxies.
    """
    galaxies: tuple[Galaxy, ...]
    components: tuple[tuple[int, ...] | None, ...]
    mappings: tuple[dict[str, str], ...]
    labels: tuple[str, ...]
    planes: tuple[SeenPlane, ...]
    sky_origin: tuple[float, float] | None
    cosmology: Cosmology
    multiplane: MultiPlane | None
    lens_mappings: tuple[dict[str, str], ...]
    shift: FrameShift

    def lensed(self) -> bool:
        """
        Check whether the light of a plane it sees is bent by a lens.
        """
        return any(plane.traced is not None for plane in self.planes)


class SkyFrame(NamedTuple):
    """
    The frame of the model of an observation on the sky
    (see Observation.sky_frame), in which it sees the galaxies
    (see ObservationGroup).

    Attributes
    ----------
    origin : tuple of float
        The RA and Dec (degrees) of its origin, from which the centres
        of what the observation sees are measured (e.g. the reference
        pixel of the grid of its data, see ObservationSky.sky_rval).
    offsets : tuple of (str or None)
        The names of the parameters of the offsets of the frame, of x, y
        and the velocity (see ObservationSky): None for those it does
        not fit.
    velocity_frame : str or None
        The rest frame of its velocities (see RestFrame), if known.
    """
    origin: tuple[float, float]
    offsets: tuple[str | None, str | None, str | None]
    velocity_frame: str | None


class Observation(TypedSerializable, abc.ABC):
    """
    How the model of galaxies gives data of one kind (the data model):
    what the plan of an observation group evaluates
    (see ObservationGroup.plan). Its kind says where the data are
    measured and how the model gives them (e.g. on the sky, through an
    instrument; see ObservationSky). Its configuration has no data: an
    observation alone renders its model (e.g. to draw mock data of it,
    see draw_mocks).

    Made for a dataset of its kind (see from_data, for_data and load),
    it is measured as those data were, and never holds them: the
    likelihoods of its group hold the data of each observation (in
    configurations, the section 'datasets' of a setup, one dataset for
    each observation, in their order), and an objective compares its
    model with them (see Likelihoods and Objective). The data win: the
    options that they give (see options_from_data; e.g. the grid of the
    model) are theirs, and those given are used only without data (they
    are left out, with a line in the log); it keeps what else they say
    of how they were measured (see DataProperties; e.g. the unit of each
    item, and the pixels with data), and the data are checked against
    its other options (e.g. the data items, and the correlation of their
    noise).

    Its data are named items of one shape (see keys). Its kind can have
    parameters of its own, named after it (see pdescs), e.g. a flux
    scale of its model (see flux_scale).

    Parameters
    ----------
    keys : Sequence of str
        The names of its data items (e.g. 'spectra').
    noise : Noise, optional
        The noise of its mock data (see draw_mocks), added to what its
        instrument records (e.g. a cube, of which moments are measured).
        Without it, mock data need a noise from elsewhere (e.g. that of
        the errors of the data of a setup, see Setup.mock).
    name : str, optional
        Its name, which is the id of its extra outputs instead of its
        position (see ObservationGroup.observation_label), starts the
        names of its parameters, and keys the options of setups given by
        observation (e.g. its dataset and its likelihood,
        see Likelihoods).
    model_can_have_missing_values : bool, optional
        Whether its model can have missing values (NaN) where the data
        have some (e.g. the velocity of a spectrum below its
        flux_floor): its likelihood then needs a residual for them
        (see LikelihoodGauss). False by default.

    Raises
    ------
    ValueError
        If the name is invalid.
    """

    # The class of the datasets of its kind, which it is made for
    dataset_class: ClassVar[type[Dataset]]

    config_titles = dict(noise='Noise', name='Name')

    @classmethod
    def load(
            cls, info: dict[str, Any], dataset: Dataset | None = None
    ) -> Self:
        """
        Load an observation from its configuration, made for a dataset
        if given (see the class and from_data): the options that the
        data give are then theirs, and those its configuration needs
        without data (e.g. the grid of its model) can be left out.

        Parameters
        ----------
        info : dict
            The configuration.
        dataset : Dataset, optional
            The data it is made for (in configurations, those of the
            section 'datasets' of its setup).

        Returns
        -------
        Observation
            The observation.

        Raises
        ------
        ConfigError
            If the configuration has an error.
        ValueError, TypeError
            If an object it makes refuses its options, or the data are
            not of it (see from_data).
        """
        if dataset is None:
            return super().load(info)
        func, _ = constructor_of(cls, info)
        return cls.from_data(
            dataset, **parse_options_for_callable(info, func))

    def __init__(
            self,
            keys: Sequence[str],
            noise: Noise | None = None,
            name: str | None = None,
            model_can_have_missing_values: bool = False
    ):
        keys = tuple(keys)
        check_name(name)
        self._keys = keys
        # What the data it is made for say of how they were measured,
        # if any: see from_data
        self._data_properties: DataProperties | None = None
        self._noise = noise
        self._name = name
        self._model_can_have_missing_values = model_can_have_missing_values

    @classmethod
    @abc.abstractmethod
    def options_from_data(cls, dataset: Dataset) -> tuple[str, ...]:
        """
        Return the options of an observation of its kind that a dataset
        gives (e.g. the grid of its model): those of the data, when it
        is made for them (see the class).

        Parameters
        ----------
        dataset : Dataset
            The data.

        Returns
        -------
        tuple of str
            The names of the options.
        """

    def blurring_parts(self) -> tuple[str, ...]:
        """
        Return the names of the parts of its instrument that blur its
        model, of which a fit without them has a perfect instrument
        (e.g. 'psf'; see Instrument); none by default.
        """
        return ()

    @classmethod
    @abc.abstractmethod
    def _options_from_data(
            cls, dataset: Dataset, options: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Return the values of the options of an observation of its kind
        that a dataset gives (see options_from_data), and of those of
        its options that the data complete (e.g. the spectral axis of
        moment maps, which covers the velocities of the data), as
        arguments of its constructor.

        Parameters
        ----------
        dataset : Dataset
            The data, of the dataset class of its kind.
        options : dict
            Its other options, as given (those of its constructor).

        Returns
        -------
        dict
            The options.
        """

    @classmethod
    @abc.abstractmethod
    def data_options(
            cls,
            dataset: Dataset,
            prefix: str | None = None,
            dump_path: bool = True,
            overwrite: bool = False
    ) -> dict[str, Any]:
        """
        Return the options of an observation of its kind that a dataset
        gives (see options_from_data) as a configuration, as far as the
        data alone give them (not those they complete): e.g. to copy the
        sampling of data into an observation that renders without them,
        as those data were measured.

        Parameters
        ----------
        dataset : Dataset
            The data.
        prefix : str, optional
            The start of the names of the files of the options that are
            in files (e.g. regions in bins; see dump), which are
            written; by default, those options are left out (nothing is
            written).
        dump_path : bool, optional
            Whether the configuration has the paths of the files, or
            only their names.
        overwrite : bool, optional
            Whether to overwrite existing files.

        Returns
        -------
        dict
            The options.

        Raises
        ------
        InputError
            If the data are not of the dataset class of its kind.
        """

    @classmethod
    def check_dataset_class(cls, dataset: Dataset) -> None:
        """
        Check that a dataset is of the dataset class of its kind
        (see dataset_class), which an observation of its kind can be
        made for (see from_data).

        Parameters
        ----------
        dataset : Dataset
            The data.

        Raises
        ------
        InputError
            If it is not.
        """
        if not isinstance(dataset, cls.dataset_class):
            raise InputError(
                f"data of {dataset.type_title().lower()} · needs "
                f"{cls.dataset_class.type_title().lower()}")

    @classmethod
    def from_data(cls, dataset: Dataset, /, **options: Any) -> Self:
        """
        Make an observation of its kind of the given options for a
        dataset (see the class; in configurations, see load): the
        options that the data give are theirs, and those given are left
        out, with a line in the log; those needed without data (e.g. the
        grid of its model) can be left out. It keeps what the data say
        of how they were measured (see DataProperties), not the data.
        For example, one observation fitted to the data of many
        galaxies, each with its own grid, is made of its options for
        each dataset.

        Parameters
        ----------
        dataset : Dataset
            The data, of the dataset class of its kind.
        **options
            The options of its constructor.

        Returns
        -------
        Observation
            The observation.

        Raises
        ------
        InputError
            If the data are not of the dataset class of its kind.
        ValueError, TypeError
            If the observation refuses its options, or the data are not
            of it (see check_dataset).

        Examples
        --------
        >>> observation = ObservationPixelSpectra.from_data(
        ...     DatasetPixelSpectra.from_files('cube.fits'),
        ...     instrument=Instrument(psf=PSFGauss(1.5)))
        """
        cls.check_dataset_class(dataset)
        from_data = cls.options_from_data(dataset)
        given = [key for key in from_data if options.get(key) is not None]
        if given:
            _log.info(
                "%s: its data give the options %s; those given are used "
                "only without data", describe_typed_class(cls, 'observation'),
                given)
        own = {
            key: value for key, value in options.items()
            if key not in from_data}
        observation = cls(**own | cls._options_from_data(dataset, own))
        observation.check_dataset(dataset)
        observation._take_data_properties(
            observation._data_properties_of(dataset))
        observation._warn_other_data({key: options[key] for key in given})
        return observation

    def _warn_other_data(self, given: Mapping[str, Any]) -> None:
        """
        Warn of the options given that the data give too, if they are of
        other data (e.g. of another galaxy); nothing here.
        """

    def for_data(self, dataset: Dataset) -> Self:
        """
        Return it made for other data (see from_data): the options that
        the data give are theirs (e.g. the grid of its model), and the
        others are those it has. Of those, the ones that took values
        from the data it was made for (e.g. the channels of the cube of
        moment maps, which cover the velocities of the data) keep them:
        made for data of its own options (e.g. mock data drawn on its
        grid, see draw_mocks, or those of a bootstrap), it is the same
        observation.

        Parameters
        ----------
        dataset : Dataset
            The data, of the dataset class of its kind.

        Returns
        -------
        Observation
            The observation made for them.

        Raises
        ------
        InputError
            If the data are not of the dataset class of its kind.
        ValueError
            If the data are not of it (see check_dataset).
        """
        from_data = self.options_from_data(dataset)
        return self.from_data(dataset, **{
            key: value for key, value in self._constructor_options().items()
            if key not in from_data})

    def check_dataset(self, dataset: Dataset) -> None:
        """
        Check that a dataset holds data of this observation: here, of
        the dataset class of its kind, whose noise of each data item is
        correlated as its kind of data can have it
        (see Dataset.noise_correlation); kinds check more
        (e.g. ObservationSky: its data items, where they were measured,
        and their beams against its PSF).

        Parameters
        ----------
        dataset : Dataset
            The data.

        Raises
        ------
        InputError
            If they are not of the dataset class of its kind.
        ValueError
            If they are not data of it.
        """
        self.check_dataset_class(dataset)
        for key in self._keys:
            dataset.noise_correlation(key)

    def _data_properties_of(self, dataset: Dataset) -> DataProperties:
        """
        Return what a dataset of it says of how it was measured
        (see DataProperties): here, the options of it that the data
        give, and the unit and the beam of each item; kinds of data on
        the sky add the rest (see ObservationSky).
        """
        return DataProperties(
            options=self.options_from_data(dataset),
            units={key: (dataset[key].unit(), dataset[key].beam())
                   for key in self._keys},
            correlated_noise=False, measured=None, footprint=None)

    def _take_data_properties(self, properties: DataProperties) -> None:
        """
        Keep what the data it is made for say of how they were measured
        (see from_data); kinds whose options the data choose (e.g. the
        floating type of ObservationSky) take them too.
        """
        self._data_properties = properties

    def compared_data(self, dataset: Dataset) -> Dataset:
        """
        Return a dataset as its model is compared with it
        (see Likelihoods): the data of this observation, measured as
        those it was made for (see from_data); here, as they are, and
        kinds that compare data in other units convert them
        (e.g. ObservationProfile).

        Parameters
        ----------
        dataset : Dataset
            The data.

        Returns
        -------
        Dataset
            The data to compare its model with.

        Raises
        ------
        InputError
            If they are not of the dataset class of its kind.
        ValueError
            If they are not data of it (see check_dataset), it was not
            made for data, or made for data measured otherwise
            (see for_data).
        """
        self.check_dataset(dataset)
        desc = describe_typed_class(self.__class__, 'observation')
        if self._data_properties is None:
            raise ValueError(
                f"{desc} was made without data: make it for the data it is "
                f"compared with (see from_data)")
        if not self._data_properties.same(self._data_properties_of(dataset)):
            raise ValueError(
                f"{desc} was made for data measured otherwise (their "
                f"options, the units of their items, or the pixels they "
                f"measure): make it for these data (see for_data)")
        return dataset

    @abc.abstractmethod
    def _constructor_options(self) -> dict[str, Any]:
        """
        Return the options of its constructor that make it again, as it
        has them (with those its data gave, if any; see for_data).
        """

    def name(self) -> str | None:
        """Return its name, if any."""
        return self._name

    def data_properties(self) -> DataProperties | None:
        """
        Return what the data it is made for say of how they were
        measured, if it is made for data (see from_data).
        """
        return self._data_properties

    def noise(self) -> Noise | None:
        """
        Return the noise of its mock data, if given (see draw_mocks).
        """
        return self._noise

    def pdescs(self) -> dict[str, ParamDesc]:
        """
        Return its parameters, named after it: none here; kinds add
        their own (e.g. its flux scale, see ObservationSky).
        """
        return {}

    def sky_frame(self) -> SkyFrame | None:
        """
        Return the frame of its model on the sky, in which it sees the
        galaxies (see SkyFrame and ObservationGroup); here, None: its
        data are not on the sky.
        """
        return None

    def takes_mass(self) -> bool:
        """
        Check whether its model takes the mass of the galaxies it sees
        beyond what their components take of it (e.g. profiles of their
        circular velocity, see ObservationProfile); here, it does not.
        """
        return False

    def keys(self) -> tuple[str, ...]:
        """Return the names of its data items (e.g. 'spectra')."""
        return self._keys

    def model_can_have_missing_values(self) -> bool:
        """
        Check whether its model can have missing values (NaN) where the
        data have some: the likelihood then needs a residual for them
        (see LikelihoodGauss).
        """
        return self._model_can_have_missing_values

    def resolution(self) -> tuple[float, ...] | None:
        """
        Return the width at half maximum of the resolution of its data
        along each axis of their grid, in its cells (e.g. of the PSF in
        pixels along x and y, and of the LSF in channels): the values
        within it are not independent (e.g. see BootstrapBlocks). Here,
        None: its data are not on a grid.
        """
        return None

    def light_seen(
            self, seen: SeenGalaxies
    ) -> dict[tuple[int, int], tuple[str | None, ...]]:
        """
        Return the names of the lines or the bands that it sees of each
        component of the galaxies it sees, by the indices of the galaxy
        among them and of the component (None for light without a name);
        none here: it is not of the light on the sky.
        """
        return {}

    def extent_cuts(
            self, seen: SeenGalaxies, params: ParamValues
    ) -> dict[tuple[int, int], ExtentCut]:
        """
        Return what the largest radii of the components of the galaxies
        it sees cut of their light in its model, at the values of the
        parameters of the group (see Scene.extent_cuts), by the indices
        of the galaxy among them and of the component; none here: it is
        not of the light on the sky.
        """
        return {}

    def flux_scale(self) -> tuple[str, FluxScale] | None:
        """
        Return the parameter of the flux scale of its model and how it
        scales the model (see ObservationSky), if it has one; none here.
        """
        return None

    def background_params(self) -> tuple[str, ...]:
        """
        Return the parameters of the light of its model that is of no
        galaxy (e.g. the sky background of an image), which has none at
        their value 0; none here.
        """
        return ()

    @abc.abstractmethod
    def make_dataset(self, items: Mapping[str, Data]) -> Dataset:
        """
        Make the dataset of data items measured as this observation
        (e.g. mock data), where its model is.

        Parameters
        ----------
        items : Mapping
            The data items, by name (see keys).

        Returns
        -------
        Dataset
            The dataset.
        """

    @abc.abstractmethod
    def data_unit(self) -> DataUnit | None:
        """
        Return the unit of the light of its data, which its model takes;
        None without data, or without data of light.
        """

    def model_unit(
            self, key: str
    ) -> tuple[astropy.units.UnitBase | None, Beam | None]:
        """
        Return the unit of the values of a data item of its model, and
        their beam, of a unit per beam: those that data of the model
        have (e.g. mock data; see draw_mocks).

        Here, those of the data it is made for, if any (None for those
        they lack; see DataProperties), and none without data; kinds
        whose model has a unit without data add it (see ObservationSky).

        Parameters
        ----------
        key : str
            The name of the data item (see keys).

        Returns
        -------
        tuple
            The unit, or None, and the beam, or None.
        """
        if self._data_properties is None:
            return None, None
        return self._data_properties.units[key]

    @abc.abstractmethod
    def dtype(self) -> np.dtype:
        """Return the floating type of its model."""

    def same_plan(self, other: Observation, seen: SeenGalaxies) -> bool:
        """
        Check whether its plan is also that of another observation, the
        same one made for other data (see for_data), which can then
        share it (see GroupPlan.for_datasets): whether all that its plan
        of the galaxies it sees takes from its data is the same in the
        other.

        Here, the unit of their light (see data_unit) and the floating
        type of their models, which the data can choose (see dtype);
        kinds whose plans take more from their data compare that too
        (see ObservationProfile, and ObservationSky).

        Parameters
        ----------
        other : Observation
            The other observation.
        seen : SeenGalaxies
            The galaxies they see.

        Returns
        -------
        bool
            True if the plan is also that of the other.
        """
        return (
            _same_unit(self.data_unit(), other.data_unit())
            and self.dtype() == other.dtype())

    def linear_params(self, seen: SeenGalaxies) -> dict[str, Linearity]:
        """
        Return the parameters that its model can be linear in, by their
        names in its observation group, each with how, or why not
        (see Linearity): those of the galaxies it sees
        (see Galaxy.linear_params) that its model takes, also why not
        when it is not linear in the light
        (see ObservationSky.linear_in_light), and its flux scale, if
        any; none here, where it sees no light.
        """
        return {}

    @abc.abstractmethod
    def check(self, seen: SeenGalaxies) -> None:
        """
        Check that it can see the galaxies it sees, without a driver
        (see ObservationGroup, which calls this for each observation):
        every rule of its configuration about what it sees is raised
        here, before any plan, which then fails only for resources.

        Parameters
        ----------
        seen : SeenGalaxies
            The galaxies it sees.

        Raises
        ------
        ValueError
            If it cannot see them.
        """

    @abc.abstractmethod
    def plan(
            self,
            driver: Driver,
            seen: SeenGalaxies,
            reference: Reference | None
    ) -> ObservationPlan:
        """
        Plan the evaluation of its model (see ObservationGroup.plan).

        Parameters
        ----------
        driver : Driver
            The driver it is evaluated on.
        seen : SeenGalaxies
            The galaxies it sees.
        reference : Reference, optional
            The values of the parameters of the group at which what is
            laid out once for all evaluations is laid out
            (see ParamSpace.reference; e.g. the grids of the planes
            whose light a lens bends), with the masses on the sky there
            of the galaxies whose masses lenses are; required when it
            sees such planes.

        Returns
        -------
        ObservationPlan
            The plan.

        Raises
        ------
        ValueError
            If it needs the reference values and has none.
        """

    @abc.abstractmethod
    def output(
            self,
            data: np.ndarray,
            unit: astropy.units.UnitBase | None = None,
            beam: Beam | None = None
    ) -> GridData | SpectraData | Table | np.ndarray:
        """
        Return an array of the form of its data as an output (e.g. on
        the grid of its data, with their world coordinates).

        Parameters
        ----------
        data : np.ndarray
            The array: the model, its mask or weights, or a residual.
        unit : astropy.units.UnitBase, optional
            The unit of its values, if known (e.g. that of the data, and
            of the model, which is in it), which the output takes.
        beam : Beam, optional
            The beam of its values, if known (see model_unit), which an
            output on the sky takes.

        Returns
        -------
        GridData or SpectraData or Table or np.ndarray
            The output.
        """

    def images(
            self,
            driver: Driver,
            values: Mapping[str, np.ndarray],
            weights: Mapping[str, np.ndarray] | None,
            units: Mapping[str, astropy.units.UnitBase | None] | None
    ) -> dict[str, GridData]:
        """
        Return images of values of its data items, as outputs (e.g. the
        dirty images of visibilities;
        see ObservationVisibilities.images), made on a driver; here,
        none.

        Parameters
        ----------
        driver : Driver
            The driver they are made on.
        values : Mapping
            The values of each data item (e.g. those of the data, of the
            model, or of the data minus the model), NaN where they have
            none.
        weights : Mapping, optional
            The weights of the values of each data item (e.g. 1 /
            error^2); all 1 if None.
        units : Mapping, optional
            The unit of the values of each data item, if known.

        Returns
        -------
        dict
            The images, by name.
        """
        return {}

    def psf_images(
            self,
            driver: Driver,
            weights: Mapping[str, np.ndarray] | None
    ) -> dict[str, GridData]:
        """
        Return images of the PSF of its data (e.g. the dirty beam of
        visibilities; see ObservationVisibilities.psf_images), which its
        images are seen through, made on a driver; here, none.

        Parameters
        ----------
        driver : Driver
            The driver they are made on.
        weights : Mapping, optional
            The weights of the values of each data item (see images).

        Returns
        -------
        dict
            The images, by name.
        """
        return {}


observation_parser = TypedParser(Observation, family='observation',
    family_title='Observation')


def needed_without_data(names: Sequence[str | Sequence[str]]) -> None:
    """
    Raise the errors of the options that an observation needs without
    data and is not given, if any: each at its option (see raise_all).
    Made for data (see Observation.from_data), the data give them.

    Parameters
    ----------
    names : Sequence of str or of Sequence of str
        The names of the options not given, or their paths
        (e.g. ('spectral', 'size')).

    Raises
    ------
    InputError
        Of the one option, or of several together (InputErrors).
    """
    raise_all(
        [InputError(
            "needed without data; give it, or pair the observation with "
            "data", [name] if isinstance(name, str) else list(name))
         for name in names],
        "options needed without data")


def _same_values(a: Any, b: Any) -> bool:
    """
    Check whether two values are the same: arrays by value, those read
    when first used (see Deferred) too unless they are one (e.g. of the
    same data: none is read then), and tuples (e.g. a unit and a beam,
    whose fields can be arrays) item by item.
    """
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(map(_same_values, a, b))
    if isinstance(a, Deferred) or isinstance(b, Deferred):
        return a is b or (
            isinstance(a, Deferred) and isinstance(b, Deferred)
            and a.shape == b.shape and np.array_equal(a.values(), b.values()))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return a == b


def _same_unit(a: DataUnit | None, b: DataUnit | None) -> bool:
    """
    Return whether two units of the light of data are the same for a
    plan (see DataUnit, whose beams can be arrays, one for each spectral
    point). Data without a unit of their light are as no data: the light
    of the components is taken as it is (and their components have no
    unit, which the check of an observation makes sure of;
    see check_data_unit), e.g. mock data of an observation without data.
    """
    a, b = (None if x is None or x.unit is None else x for x in (a, b))
    return _same_values(a, b)
