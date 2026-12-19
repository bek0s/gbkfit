"""
Mock data of a group of observations (see draw_mocks).
"""

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from gbkfit.config import config_path
from gbkfit.dataset import Data, Dataset
from gbkfit.model import GalaxyState
from gbkfit.params import ParamValues
from .noise import INSTRUMENT, Noise, NoiseGauss
from .plan import HostModelData, ObservationPlan
from .observation import Observation
from .sky import ObservationSky

if TYPE_CHECKING:
    from .group_plan import GroupPlan


__all__ = [
    'draw_mocks',
    'noise_of'
]


def noise_of(
        observation: Observation, dataset: Dataset | None, exact: bool
) -> Noise:
    """
    Return the noise of the mock data of an observation
    (see draw_mocks): its own (its option noise); without one, Gaussian
    noise of the errors of its data (dataset, if any), with their
    correlations, if its data are what its instrument records plus the
    noise (exact errors, see ObservationPlan.has_exact_errors; e.g.
    spectra, an image), in one item, with errors.

    Parameters
    ----------
    observation : Observation
        The observation.
    dataset : Dataset or None
        Its data, if any.
    exact : bool
        Whether the errors of its data are exact.

    Returns
    -------
    Noise
        The noise.

    Raises
    ------
    ValueError
        If it has no noise, and its data cannot give one.
    """
    if (noise := observation.noise()) is not None:
        return noise
    why = None
    if dataset is None:
        why = "it has no data, whose errors would be its noise"
    elif not exact:
        why = (
            "its data are measured from what its instrument records (e.g. "
            "moments of a cube), to which the noise is added, so their "
            "errors are not its noise")
    elif len(observation.keys()) > 1:
        why = (
            f"its data are of several items ({list(observation.keys())}), "
            f"each of its own errors, but it has one noise")
    elif (item := dataset[observation.keys()[0]]).error() is None:
        why = "its data have no errors, which would be its noise"
    if why is not None:
        raise ValueError(
            f"the observation has no noise for its mock data (its option "
            f"noise): {why}")
    return NoiseGauss(
        error=item.error(), spatial_correlation=item.spatial_correlation(),
        spectral_correlation=item.spectral_correlation())


def draw_mocks(
        plan: GroupPlan,
        params: ParamValues,
        datasets: Sequence[Dataset | None] | None = None,
        *,
        nmocks: int = 1,
        nsamples: int = 100,
        seed: int | None = None
) -> list[list[Dataset]]:
    """
    Draw mock data of the observations of a group plan:
    their model data measured from what their instruments record of the
    model plus noise (see ObservationPlan.mock), with their errors.

    The data that are what the instrument records plus the noise
    (e.g. spectra) have its dispersion as their errors, and declare its
    correlation; those measured from them (e.g. moments) the scatter of
    their values over nsamples other draws (the standard deviation, of
    the values that are finite in at least two draws; the others are
    missing). The mock data have the unit and the beam of the model of
    their observation (see Observation.model_unit): those of the data it
    is made for, if any, or else those its options give it (e.g. the
    unit of ObservationSky). Those of observations of stars on orbits
    are the moments of the spectra of the orbits (see OrbitMomentsPlan),
    what their instruments record, not the model an objective compares
    with their data (the orbits in the series of the data,
    see objective.OrbitBlock).

    The noise of each observation is its own, or of the errors of its
    data, if given (see noise_of). The draws write over the models of
    the plan, which evaluates them again after
    (see GroupPlan.borrow_plans).

    Parameters
    ----------
    plan : GroupPlan
        The plan of the group of the observations.
    params : dict
        The parameters of the group (see ObservationGroup.pdescs).
    datasets : Sequence, optional
        The data of each observation, in their order, None for one
        without (see Likelihoods.datasets), whose errors are the noise
        of the observations without their own (see noise_of); none by
        default.
    nmocks : int, optional
        The number of mock datasets of each observation.
    nsamples : int, optional
        The number of draws of the errors of measured data
        (e.g. moments).
    seed : int, optional
        The seed of the random numbers; the same seed gives the same
        mock data. By default, the mock data differ from run to run.

    Returns
    -------
    list of list of Dataset
        The mock data, in the units of the models: those of each mock, a
        dataset for each observation in their order (e.g. for
        GroupPlan.for_datasets, by index).

    Raises
    ------
    ValueError
        If nmocks is below 1, nsamples below 2, datasets has not one
        item for each observation, an
        observation has no noise and its data cannot give one
        (see noise_of), or a noise does not suit the data of its
        observation (see Noise.draw) or is correlated on the sky by a
        PSF that varies along the spectral axis, which the errors of
        data cannot take (see Data).
    """
    if nmocks < 1 or nsamples < 2:
        raise ValueError(
            f"mock data need nmocks of at least 1 and nsamples of at least "
            f"2; they are {nmocks} and {nsamples}")
    observations = plan.group().observations()
    if datasets is None:
        datasets = [None] * len(observations)
    elif len(datasets) != len(observations):
        raise ValueError(
            f"datasets has {len(datasets)} items for {len(observations)} "
            f"observations: give one for each, in their order (None for "
            f"one without data)")
    streams = np.random.SeedSequence(seed).spawn(len(observations))
    with plan.borrow_plans() as plans:
        states = plan.galaxy_states(params)
        mocks = [
            _draw(plan, plans[i], i, datasets[i], params, states, stream,
                  nmocks, nsamples)
            for i, stream in enumerate(streams)]
    return [list(mock) for mock in zip(*mocks)]


def _draw(
        plan: GroupPlan,
        observation_plan: ObservationPlan,
        index: int,
        dataset: Dataset | None,
        params: ParamValues,
        states: Sequence[GalaxyState],
        stream: np.random.SeedSequence,
        nmocks: int,
        nsamples: int
) -> list[Dataset]:
    """
    Draw the mock datasets of the observation of the given index of a
    group plan (see draw_mocks), by its plan, in the states of the
    galaxies, with the random numbers of the stream; of the noise of its
    data, if given and it has no noise of its own.
    """
    group = plan.group()
    observation = group.observations()[index]
    with config_path('observations', index):
        exact = observation_plan.has_exact_errors()
        noise = noise_of(observation, dataset, exact)
        items = _data_options(observation, noise, exact)
        draws, errors = observation_plan.mock(
            group.moved(index, params), plan.scene_state(index, states),
            noise, np.random.default_rng(stream),
            nmocks + (0 if exact else nsamples))
    if errors is None:
        errors = _scatter(draws[nmocks:])
    return [
        observation.make_dataset({
            key: Data(item.data, error=errors[key], **items[key])
            for key, item in draw.items()})
        for draw in draws[:nmocks]]


def _data_options(
        observation: Observation, noise: Noise, exact: bool
) -> dict[str, dict[str, Any]]:
    """
    Return the options of the mock data of each data item of an
    observation (see draw_mocks): the unit and the beam of its model
    (see Observation.model_unit), and the correlation of the noise of
    those that are what the instrument records plus the noise (exact
    errors). Where the instrument looked is that of the data of the
    observation, which its datasets keep (see make_dataset).

    Raises
    ------
    ValueError
        If their noise is correlated by the instrument of an observation
        that has none (whose data are not on the sky, e.g. a profile),
        or the spatial correlation of their noise varies along the
        spectral axis (e.g. the PSF of the instrument), which their
        errors cannot take (see Data).
    """
    spatial, spectral = noise.correlations() if exact else (None, None)
    if spatial == INSTRUMENT:
        # Only observations on the sky have an instrument, and draw
        # noise correlated by it; see Noise.draw
        if not isinstance(observation, ObservationSky):
            raise ValueError(
                f"the spatial correlation of the noise is '{INSTRUMENT}', "
                f"but {observation.type()} observations have no "
                f"instrument: their data are not on the sky")
        spatial = observation.instrument().psf()
    if spatial is not None and spatial.varies():
        raise ValueError(
            "the noise of the mock data is correlated on the sky by a PSF "
            "that varies along the spectral axis (e.g. that of the "
            "instrument), but the errors of data take one correlation for "
            "all the channels: give the noise a correlation that does not "
            "vary")
    options = {}
    for key in observation.keys():
        unit, beam = observation.model_unit(key)
        options[key] = dict(
            unit=unit, beam=beam, spatial_correlation=spatial,
            spectral_correlation=spectral)
    return options


def _scatter(draws: Sequence[HostModelData]) -> dict[str, np.ndarray]:
    """
    Return the scatter of the values of each data item over draws of
    them: the standard deviation of the values that are finite in at
    least two draws (NaN for the others).
    """
    scatter = {}
    for key in draws[0]:
        values = np.stack([draw[key].data for draw in draws])
        values = np.where(np.isfinite(values), values, np.nan)
        # NaN, without a warning, of fewer than two finite values
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            scatter[key] = np.nanstd(values, axis=0, ddof=1)
    return scatter
