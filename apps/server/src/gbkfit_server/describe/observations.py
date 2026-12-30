"""
The descriptions of observations alone, without data: their problems,
their sampling and their instrument. Problems between an observation and
its data are in the description of the setup that has both.
"""

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

import gbkfit.project
import gbkfit.setup
from gbkfit.config import ConfigProblem, collect_problems, start_config
from gbkfit.observation import Observation, ObservationSky, observation_parser
from gbkfit_server.arrays import Arrays
from gbkfit_server.errors import MISTAKES, Invalid
from gbkfit_server.model import Options, Problems
from gbkfit_server.scene.responses import LSFChannels
from gbkfit_server.scene.sampling import (
    NO_SAMPLING,
    Sampling,
    nregions_of,
    region_map,
    sampling_of,
)
from gbkfit_server.workspace.drafts import ObservationDraft, PieceOrOptions
from gbkfit_server.workspace.named_pieces import draft_options
from gbkfit_server.workspace.setup_lines import setup_lines
from gbkfit_server.workspace.workspace import Workspace

from .dataset_sampling import dataset_sampling
from .instruments import (
    LSFDescription,
    PSFDescription,
    lsf_description,
    psf_description,
)
from .problems import problem_of


__all__ = [
    'ObservationDescription',
    'Regions',
    'describe_observation',
    'draw_regions'
]


class ObservationDescription(Problems):
    """
    What an observation alone samples, its PSF, its LSF and its
    problems.
    """
    from_data: tuple[str, ...]
    """
    The options that the observation takes from the data of a fit. The
    list is empty if the observation gives some of its sampling itself,
    e.g. its pixels. It is no problem that the options in the list are
    missing.
    """
    can_miss_values: bool | None
    """
    Whether the model can lack a value where the data have one, e.g. the
    velocity of a spectrum with too little flux; null if the observation
    cannot be made.
    """
    sampling: Sampling
    """
    The sampling of the observation, or of the dataset that the request
    gives.
    """
    psf: PSFDescription | None
    """null if the observation has no PSF, or its PSF cannot be read."""
    lsf: LSFDescription | None
    """
    The LSF at the rest and on the channels of the observation; null if
    the observation has no LSF, or its LSF cannot be read.
    """


class Regions(Arrays):
    """
    The regions of an observation whose data are in regions. The array
    `regions` has the shape (ny, nx) of the field. Each pixel has the
    index of its region, from 0, or NaN if it is in no region.
    """
    nregions: int


class _Made(NamedTuple):
    """
    An observation that the library made alone, without data.

    Attributes
    ----------
    problems : list of ConfigProblem
        The problems of the observation, each with the path of its
        option.
    from_data : tuple of str
        The options that the observation takes from data (see
        ObservationDescription).
    can_miss_values : bool or None
        See ObservationDescription.
    observation : Observation or None
        The observation, with its own sampling or with the sampling of
        the given dataset; None if it cannot be made, or has no
        sampling.
    """
    problems: list[ConfigProblem]
    from_data: tuple[str, ...]
    can_miss_values: bool | None
    observation: Observation | None


def describe_observation(
        workspace: Workspace, draft: ObservationDraft
) -> ObservationDescription:
    """
    Describe an observation alone.

    Raises
    ------
    Invalid
        If the dataset that gives the sampling cannot be read.
    """
    project, options = draft_options(workspace, draft, 'observations')
    made = _made(project, options, draft.dataset)
    sampling = NO_SAMPLING if made.observation is None \
        else sampling_of(made.observation)
    psf = _part(project, options, 'psf', 'psfs')
    lsf = _part(project, options, 'lsf', 'lsfs')
    spectral = options.get('spectral')
    rest = spectral.get('rest') if isinstance(spectral, Mapping) else None
    channels = LSFChannels(
        rest=rest if isinstance(rest, str) else None,
        data_width=None if sampling.channels is None
        else abs(sampling.channels.width))
    return ObservationDescription(
        problems=tuple(
            problem_of(problem, ('observations', 0))
            for problem in made.problems),
        from_data=made.from_data, can_miss_values=made.can_miss_values,
        sampling=sampling,
        psf=None if psf is None else psf_description(psf, project.path),
        lsf=None if lsf is None
        else lsf_description(lsf, project.path, channels))


def draw_regions(
        workspace: Workspace, draft: ObservationDraft
) -> tuple[Regions, dict[str, np.ndarray]]:
    """
    Draw the regions of an observation alone.

    Raises
    ------
    Invalid
        If the observation cannot be made or has no regions, or if the
        dataset that gives the sampling cannot be read.
    """
    made = _made(
        *draft_options(workspace, draft, 'observations'), draft.dataset)
    if (nregions := nregions_of(made.observation)) is None:
        problems = tuple(
            problem_of(problem, ('observations', 0))
            for problem in made.problems if problem.severity == 'error')
        raise Invalid(
            '; '.join(problem.message for problem in problems)
            or "the observation has no regions", problems)
    regions = region_map(made.observation)
    return Regions(nregions=nregions), dict(
        regions=np.where(regions < 0, np.nan, regions))


def _made(
        project: gbkfit.project.Project, options: Options,
        dataset: PieceOrOptions | None
) -> _Made:
    """
    Make an observation alone.

    Parameters
    ----------
    project : Project
        The project of the observation.
    options : dict
        The options of the observation.
    dataset : str or dict, optional
        The dataset that gives the sampling, if the observation takes
        its sampling from data.
    """
    lines = setup_lines(project)
    given = None if dataset is None \
        else dataset_sampling(project, dataset).sampling
    problems, whole = _resolved(project, options)
    if whole is None:
        return _Made(problems, (), None, None)

    def make(sampling: Mapping[str, Any]) -> tuple[list[ConfigProblem], Any]:
        # A sampling has null for an option that only the data of a fit
        # can give. The option is left out.
        description = gbkfit.setup.describe_observation({
            key: value for key, value in (whole | dict(sampling)).items()
            if key not in sampling or value is not None
        }, project.path, lines)
        return list(description.problems), description.observation

    problems, made = make({})
    needed, from_data = _taken_from_data(whole)
    typical = made
    if from_data:
        problems = [
            problem for problem in problems
            if tuple(problem.path) not in needed]
        # Whether the model can lack values does not depend on the
        # sampling. So the observation is made with the sampling that a
        # new one starts with.
        _, typical = make(_start_of(whole['type'], from_data))
        if given is not None:
            _, made = make(given)
    return _Made(
        problems, tuple(from_data),
        typical.model_can_have_missing_values()
        if isinstance(typical, ObservationSky) else None, made)


def _part(
        project: gbkfit.project.Project, options: Options, key: str,
        folder: str
) -> Options | None:
    """
    Return the options of the PSF or the LSF of an observation; None if
    it has none, or if the piece cannot be read.

    Parameters
    ----------
    project : Project
        The project of the observation.
    options : dict
        The options of the observation.
    key : str
        The option of the instrument, 'psf' or 'lsf'.
    folder : str
        The folder of the pieces that the option can name.
    """
    instrument = options.get('instrument')
    part = instrument.get(key) if isinstance(instrument, Mapping) else None
    if not isinstance(part, (str, dict)):
        return None
    try:
        return project.piece(folder, part) if isinstance(part, str) else part
    except MISTAKES:
        return None


def _resolved(
        project: gbkfit.project.Project, options: Options
) -> tuple[list[ConfigProblem], dict[str, Any] | None]:
    """
    Return the problems of the options of an observation, and the
    options with the pieces that they name filled in. The options are
    None if a piece cannot be read.
    """
    resolved = None
    # The library resolves whole setups, so the observation is put in
    # one
    with collect_problems() as problems:
        resolved = gbkfit.project.resolve(
            dict(observations=[dict(options)]),
            os.path.join(project.path, 'observe.yaml'), project)
    return list(problems), \
        None if resolved is None else resolved.config['observations'][0]


def _taken_from_data(
        options: Mapping[str, Any]
) -> tuple[list[tuple[str]], list[str]]:
    """
    Return the options that an observation takes from the data of a fit.

    Both results are empty if the observation gives one of the needed
    options itself, or if its type takes nothing from data (see
    ObservationSky.required_without_data).

    Returns
    -------
    list of tuple
        The paths of the options that the observation needs if there are
        no data.
    list of str
        The names of all options that the data give.
    """
    kind = observation_parser.registered_classes().get(
        str(options.get('type')))
    if kind is None or not issubclass(kind, ObservationSky):
        return [], []
    needed = kind.required_without_data
    if not needed or any(options.get(key) is not None for key in needed):
        return [], []
    names = [*needed, *kind.defaults_without_data]
    if 'size' in needed:
        # The reference pixel is the centre of the grid if it is not
        # given. So it is not among the defaults.
        names.append('rpix')
    return [(key,) for key in needed], names


def _start_of(type_: str, names: list[str]) -> dict[str, Any]:
    """
    Return some options of a new observation of a type, by their names
    (see start_config).
    """
    start = start_config(observation_parser.registered_class(type_))
    return {key: start[key] for key in names if key in start}
