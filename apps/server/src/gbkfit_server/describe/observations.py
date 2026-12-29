"""
The observations of the projects, as their screens show them: the
problems of an observation of the options of a piece alone, without
data, as the library finds them (see gbkfit.setup.describe_observation;
those of the data it is paired with are of the setups that pair them)
and what it takes from those data (see ObservationDescription); its
sampling (see Sampling); and what a dataset gives an observation of a
kind (its sampling and its beam, see DatasetGives), to copy it.
"""

import dataclasses
import os
from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel

import gbkfit.project
from gbkfit.config import ConfigProblem, collect_problems, start_config
from gbkfit.dataset import Dataset
from gbkfit.model import LineCatalogue
from gbkfit.observation import Observation, ObservationSky, observation_parser
from gbkfit.setup import describe_observation
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Problem
from gbkfit_server.scene.sampling import (
    Sampling,
    channels_of,
    field_of,
    nregions_of,
    regions_of,
    slit_of,
)
from gbkfit_server.workspace.reader import load_dataset
from gbkfit_server.workspace.setup_lines import SetupLines
from gbkfit_server.workspace.workspace import Workspace

from .problems import problem_of


__all__ = [
    'DatasetGives',
    'DatasetGivesInfo',
    'ObservationDescription',
    'ObservationInfo',
    'Observations'
]


class ObservationInfo(BaseModel):
    """
    An observation alone, without data: its problems, the options that
    it takes from the data of a fit ([] of one that gives its own
    sampling), and whether its model can have missing values where the
    data have some (null if it cannot be made).
    """
    problems: list[Problem]
    from_data: list[str]
    missing_values: bool | None


class DatasetGivesInfo(BaseModel):
    """
    What a dataset gives an observation of a kind, to copy into it: the
    type of that kind, the options of its sampling (null for one that is
    only taken from the data, e.g. their regions), and its PSF (the
    Gaussian of the beam of the data; null if they have none, or one for
    each channel, with why in psf_note).
    """
    type: str
    sampling: dict[str, Any]
    psf: dict[str, Any] | None
    psf_note: str | None


@dataclasses.dataclass
class ObservationDescription:
    """
    An observation as the library describes it alone, without data: its
    problems, each at the path of its option; the options that it takes
    from the data of a fit, of one that gives none of those of its kind
    that are needed without data (e.g. neither pixels nor channels:
    that they are not given is then no problem); and whether its model
    can have missing values where the data have some (None if it cannot
    be made; see ObservationSky.model_can_have_missing_values).
    """
    problems: list[Problem]
    from_data: list[str]
    missing_values: bool | None


@dataclasses.dataclass
class DatasetGives:
    """
    What a dataset gives an observation of a kind, to copy into it: the
    type of that kind; the options of its sampling (see
    Observation.data_options; None for one that cannot be copied, only
    taken from the data, e.g. their regions); and its PSF, the Gaussian
    of the beam of the data, if they have one beam (None, with why in
    psf_note, if not).
    """
    type: str
    sampling: dict[str, Any]
    psf: dict[str, Any] | None
    psf_note: str | None


class Observations:
    """
    The observations of the projects of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    lines : SetupLines
        The lines that an observation may name.
    """

    def __init__(self, workspace: Workspace, lines: SetupLines):
        self._workspace = workspace
        self._lines = lines

    def describe(
            self, project: str, observation: str | Mapping[str, Any]
    ) -> ObservationDescription:
        """
        Describe an observation of a project alone, without data: a
        piece of it by name, or the options of one (with the pieces it
        names, of the project), as the library does (see
        describe_observation and ObservationDescription).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        problems, options = _resolved(opened, observation)
        made = None
        from_data = []
        if options is not None:
            lines = self._lines.of(opened)
            problems, made = _made(opened, options, lines)
            needed, from_data = _taken_from_data(options)
            if from_data:
                problems = [
                    problem for problem in problems
                    if tuple(problem.path) not in needed]
                # Its model, of the sampling that its kind starts with
                _, made = _made(opened, options | _start_of(
                    options['type'], from_data), lines)
        return ObservationDescription(
            [problem_of(problem, ('observations', 0)) for problem in problems],
            from_data,
            made.model_can_have_missing_values()
            if isinstance(made, ObservationSky) else None)

    def sampling(
            self, project: str, observation: str | Mapping[str, Any]
    ) -> Sampling:
        """
        Return the sampling of an observation of the options of a piece
        of a project alone (with the pieces it names, of the project):
        its field, slit or regions on the sky and its channels, as far
        as the library can make it (none of them, for an observation it
        cannot make).

        Raises
        ------
        NotFound
            If the project does not exist.
        """
        opened = self._workspace.open_project(project)
        _, options = _resolved(opened, observation)
        made = None if options is None \
            else _made(opened, options, self._lines.of(opened))[1]
        if made is None:
            return Sampling()
        return Sampling(
            field_of(made), channels_of(made), slit_of(made),
            regions_of(made), nregions_of(made))

    def of_dataset(
            self,
            project: str,
            dataset: str | Mapping[str, Any],
            type_: str | None = None
    ) -> DatasetGives:
        """
        Return what a dataset (a piece of a project by name, or its
        options) gives an observation of a type, by default that of
        such data: the options of its sampling and its beam
        (see DatasetGives).

        Raises
        ------
        NotFound
            If the project does not exist.
        Invalid
            If the type is not one of an observation, or the dataset
            cannot be read, or is of another kind of data.
        """
        data = load_dataset(self._workspace.open_project(project), dataset)
        with input_errors():
            kind = _kind_of(data) if type_ is None else cast(
                type[Observation], observation_parser.registered_class(type_))
            sampling = dict.fromkeys(
                key for key in kind.options_from_data(data) if key != 'unit'
            ) | kind.data_options(data)
        type_ = kind.type()
        beams = [item.beam() for item in data.values()]
        beams = [beam for beam in beams if beam is not None]
        if not beams:
            return DatasetGives(
                type_, sampling, None, "the data have no beam")
        beam = beams[0]
        if beam.spectral is not None:
            return DatasetGives(
                type_, sampling, None,
                "the data have a beam for each channel, which a table of "
                "the PSF gives (prep psf_casa_beams)")
        psf = dict(
            type='gauss', bmaj=float(beam.bmaj), bmin=float(beam.bmin),
            bpa=float(beam.bpa))
        return DatasetGives(type_, sampling, psf, None)


def _resolved(
        project: gbkfit.project.Project, observation: str | Mapping[str, Any]
) -> tuple[list[ConfigProblem], dict[str, Any] | None]:
    """
    Return the options of an observation of a project (a piece by name,
    or the options of one) with the pieces it names in place, None if
    they cannot be read, and their problems.
    """
    resolved = None
    # As the observation of a setup
    with collect_problems() as problems:
        resolved = gbkfit.project.resolve(
            dict(observations=[
                observation if isinstance(observation, str)
                else dict(observation)]),
            os.path.join(project.path, 'observe.yaml'), project)
    return list(problems), \
        None if resolved is None else resolved.config['observations'][0]


def _made(
        project: gbkfit.project.Project, options: Mapping[str, Any],
        lines: LineCatalogue
) -> tuple[list[ConfigProblem], Any]:
    """
    Return the problems of an observation of options (see _resolved)
    alone, without data, and the observation, if the library could make
    it, with the lines that it may name (see describe_observation).
    """
    description = describe_observation(options, project.path, lines)
    return list(description.problems), description.observation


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


def _kind_of(data: Dataset) -> type[Observation]:
    """Return the class of the observations of the kind of a dataset."""
    return next(
        kind for kind in observation_parser.registered_classes().values()
        if issubclass(kind, Observation)
        and isinstance(data, kind.dataset_class))
