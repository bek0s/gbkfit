"""
What the library says of an observation alone, without data: its
problems (those of the data it is paired with are of the setups that
pair them), what it samples, and its instrument.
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
    """What the library says of an observation alone, without data."""
    from_data: tuple[str, ...]
    """
    The options that it takes from the data of a fit, of one that gives
    none of those it needs without them (e.g. neither pixels nor
    channels), which is then no problem.
    """
    can_miss_values: bool | None
    """
    Whether its model can have no value where the data have none; null:
    it cannot be made.
    """
    sampling: Sampling
    """Its own, or of the dataset given."""
    psf: PSFDescription | None
    """null: it has none that can be read."""
    lsf: LSFDescription | None
    """
    At the rest and on the channels of the observation; null: it has
    none that can be read.
    """


class Regions(Arrays):
    """
    The regions of an observation of data in regions: the array
    'regions', the one of each pixel of its field (ny, nx; from 0; NaN:
    of none).
    """
    nregions: int


class _Made(NamedTuple):
    """
    An observation as the library makes it alone.

    Attributes
    ----------
    problems : list of ConfigProblem
        Its problems, each at the path of its option.
    from_data : tuple of str
        The options that it takes from data (see
        ObservationDescription).
    can_miss_values : bool or None
        See ObservationDescription.
    observation : Observation or None
        The observation, on its own sampling or on that given; None if
        it cannot be made, or is given none.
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
        If the dataset that is to sample it cannot be read.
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
        If it cannot be made or is not of data in regions, or the
        dataset that is to sample it cannot be read.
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
    Make an observation of a project alone, by its options; one that
    takes its sampling from data, on that of a dataset, if any is given.
    """
    lines = setup_lines(project)
    given = None if dataset is None \
        else dataset_sampling(project, dataset).sampling
    problems, whole = _resolved(project, options)
    if whole is None:
        return _Made(problems, (), None, None)

    def make(sampling: Mapping[str, Any]) -> tuple[list[ConfigProblem], Any]:
        # An option given as null is only taken from the data of a fit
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
        # Its model, of the sampling that its kind starts with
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
    Return the options of a part of the instrument of an observation, a
    piece of a folder or in place; None without one that can be read.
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
    Return the options of an observation of a project with the pieces it
    names in place, None if they cannot be read, and their problems.
    """
    resolved = None
    # As the observation of a setup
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
    Return the paths of the options that an observation needs without
    data, and the names of all those that data give it, if it gives none
    of those it needs: it takes its sampling from the data of a fit.
    None of either, if it gives one, or is of a kind (or of no known
    kind) that declares none (see ObservationSky.required_without_data).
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
        # The centre of the grid without data, which has no default
        names.append('rpix')
    return [(key,) for key in needed], names


def _start_of(type_: str, names: list[str]) -> dict[str, Any]:
    """
    Return the options of some names that a new observation of a type
    starts with (see start_config).
    """
    start = start_config(observation_parser.registered_class(type_))
    return {key: start[key] for key in names if key in start}
