"""
A setup loaded without its parameters (see LoadedSetup), which is then
evaluated with any: what is free, its limits, its ties and its priors
change nothing of what was loaded. A worker keeps it for the next
renders of the setup, or of the run (see load_setup and load_run).
"""

import contextlib
import dataclasses
import os
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

import gbkfit.project
import gbkfit.setup
from gbkfit.config import paths_relative_to, plain_values
from gbkfit.driver import Driver
from gbkfit.objective import Objective, check_solves
from gbkfit.observation import GroupPlan
from gbkfit.outputs import Output
from gbkfit.params import (
    ParamSpace,
    ParamValues,
    Solve,
    param_space_parser,
)
from gbkfit.setup import SetupEvaluation
from gbkfit_server.errors import MISTAKES, input_errors
from gbkfit_server.files.states import FileStates
from gbkfit_server.model import Options
from gbkfit_server.rendering.context import RenderContext
from gbkfit_server.rendering.task import key_of
from gbkfit_server.workspace.named_files import named_files

from .evaluated import EvaluatedModel, Items, items_of
from .library_warnings import Made, NotedWarnings
from .setup_source import OF_THE_FIT, SetupSource


__all__ = [
    'LoadedSetup',
    'SetupParams',
    'load_run',
    'load_setup',
    'run_key',
    'setup_key'
]


@dataclasses.dataclass(frozen=True)
class SetupParams:
    """
    The parameters of a setup.

    Attributes
    ----------
    space : ParamSpace
        The parameters.
    files : FileStates
        The files of the setup with them.
    """
    space: ParamSpace
    files: FileStates


class LoadedSetup(EvaluatedModel):
    """
    A setup loaded without its parameters.

    Parameters
    ----------
    source : SetupSource
        What it is read from.

    Attributes
    ----------
    group : ObservationGroup
        Its galaxies and their observations.

    Raises
    ------
    Invalid
        If it has an error, the first of which it is.
    """

    def __init__(self, source: SetupSource):
        since = time.time_ns()
        description = source.describe()
        assert description.config is not None
        assert description.sources is not None
        assert description.group is not None
        assert description.likelihoods is not None
        assert description.params is not None
        self.group = description.group
        self._likelihoods = description.likelihoods
        self._folder = source.folder
        self._root = description.root or source.folder
        # What its parameters are of, whose names they have, and those
        # read last, with their section
        self._named = {
            section: description.config[section]
            for section in ('galaxies', 'lenses', 'observations')
            if section in description.config}
        self._space = description.config['params'], description.params
        rest, own = self._files_of(description.config, description.sources)
        if source.content is not None:
            rest.discard(source.filename)
        self._rest = source.files + FileStates.of(rest, since)
        super().__init__(
            self._rest if source.content is not None
            else self._rest + FileStates.of(own, since))
        # Made as they are first needed: the plan at the values of the
        # parameters that its lenses need, and the objective for those
        # that it solves
        self._plan: Made[GroupPlan] | None = None
        self._reference: ParamValues | None = None
        self._objective: Made[Objective] | None = None
        self._solves: Mapping[str, Solve] | None = None
        # Whether the last evaluation warned of something
        self._has_warned = False
        # The data of each observation
        self._data: dict[int, Made[Items]] = {}

    def params(self, source: SetupSource) -> SetupParams:
        """
        Return its parameters: those of a source that is the same but
        for them.

        Raises
        ------
        ConfigError
            If a piece cannot be put in place.
        Invalid
            If they have an error.
        """
        if source.content is None:
            return SetupParams(self._space[1], self.files)
        since = time.time_ns()
        # Of the pieces, those of the parameters alone are read again
        config, sources = gbkfit.project.resolve(
            self._named | dict(params=source.content.get('params')),
            source.filename, source.project)
        section = plain_values(config['params'])
        if section != self._space[0]:
            self._space = section, self._read(section, source)
        _, own = self._files_of(dict(params=section), sources)
        return SetupParams(self._space[1], self._rest + FileStates.of(
            own - {source.filename}, since))

    def evaluate(
            self, space: ParamSpace, driver: Driver, notes: list[str]
    ) -> SetupEvaluation:
        """
        Evaluate it at the starts of its parameters, its solved values
        solved there.

        Parameters
        ----------
        space : ParamSpace
            Its parameters (see params).
        driver : Driver
            What it is evaluated on, the same each time.
        notes : list of str
            Where the warnings of the library go.
        """
        _, objective = self._set_up(space, driver, notes)

        def evaluated() -> SetupEvaluation:
            free = space.free_reference()
            values = space.evaluate(free)
            if objective is None:
                return SetupEvaluation(values, None)
            evaluation = objective.evaluate(values)
            return SetupEvaluation(
                space.evaluate(free, evaluation.solved), evaluation)
        made = Made.by(evaluated)
        self._has_warned = bool(made.notes)
        notes += made.notes
        return made.value

    @property
    def plan(self) -> GroupPlan:
        """The plan of its group, once it is evaluated."""
        assert self._plan is not None
        return self._plan.value

    @property
    def objective(self) -> Objective | None:
        """Its objective, once it is evaluated; None without data."""
        return None if self._objective is None else self._objective.value

    def model(
            self, observation_index: int, evaluation: SetupEvaluation,
            notes: list[str]
    ) -> Items:
        """
        Return the arrays of an observation: its model, and its data
        with their errors and the residuals, if it has any.

        Parameters
        ----------
        observation_index : int
            Its index.
        evaluation : SetupEvaluation
            The last evaluation.
        notes : list of str
            Where the warnings of the library go.
        """
        with NotedWarnings(notes):
            items = self._items(
                observation_index, gbkfit.setup.evaluation_outputs(
                self.plan, self._likelihoods.datasets(), self.objective,
                evaluation.values, model=True,
                residuals=evaluation.objective is not None))
        if observation_index not in self._data:
            self._data[observation_index] = Made.by(lambda: self._items(
                observation_index, gbkfit.setup.data_outputs(
                    self.plan, self._likelihoods.datasets())))
        data = self._data[observation_index]
        notes += data.notes
        return {name: kinds | data.value.get(name, {})
                for name, kinds in items.items()}

    def _items(
            self, observation_index: int, outputs: Mapping[str, Output]
    ) -> Items:
        """Return the arrays of an observation among some outputs."""
        return items_of(
            self.group.observations()[observation_index], outputs,
            self.group.observation_label(observation_index))

    def _set_up(
            self, space: ParamSpace, driver: Driver, notes: list[str]
    ) -> tuple[GroupPlan, Objective | None]:
        """
        Return its plan and its objective for some parameters, made
        again if they change it; adding their warnings to the notes.
        """
        group, likelihoods = self.group, self._likelihoods
        # The planes behind lenses are laid out at the starts
        reference = space.reference() if group.lenses() else None
        # A plan says some warnings once (e.g. that the channels cut a
        # line): made again, it says those that still hold
        if self._plan is None or self._has_warned \
                or not _are_same(reference, self._reference):
            # Without the old one: there may be no room for both
            self._plan = self._objective = None
            with paths_relative_to(self._root):
                self._plan = Made.by(
                    lambda: group.plan(driver, None, reference))
            self._reference = reference
        plan = self._plan.value
        notes += self._plan.notes
        if not likelihoods.observations():
            return plan, None
        solves = space.solves()
        if self._objective is None or solves != self._solves:
            def prepared() -> Objective:
                objective = Objective(plan, likelihoods, solves)
                objective.prepare()
                return objective
            self._objective = None
            self._objective = Made.by(prepared)
            self._solves = solves
        notes += self._objective.notes
        return plan, self._objective.value

    def _read(self, section: Any, source: SetupSource) -> ParamSpace:
        """
        Return the parameters of a section 'params', with its pieces in
        place.

        Raises
        ------
        Invalid
            If they have an error.
        """
        group, likelihoods = self.group, self._likelihoods
        space = None
        if isinstance(section, dict):
            with contextlib.suppress(*MISTAKES), paths_relative_to(self._root):
                space = param_space_parser.load(
                    section, pdescs=self._space[1].pdescs(),
                    constants=group.constants(),
                    function_names=group.function_names())
        if space is not None and (not likelihoods.compared() or not
                                  check_solves(
                                      group, likelihoods, space.solves())):
            return space
        # All of it is described, for the words of the first error
        described = source.describe().params
        assert described is not None
        return described

    def _files_of(
            self, config: Mapping[str, Any], sources: gbkfit.project.Sources
    ) -> tuple[set[str], set[str]]:
        """
        Return the files of a configuration, those of its pieces and
        those that it names: first without its parameters, and then
        those of these alone.
        """
        def absolute(files: list[str]) -> set[str]:
            return {os.path.join(self._folder, file) for file in files}

        def named(part: Mapping[str, Any]) -> set[str]:
            return {file.path for file in named_files(part, self._root)}
        rest = sources._replace(params=None, parameters=None).files()
        own = set(sources.files()) - set(rest)
        params = dict(params=config['params'])
        others = {
            section: value for section, value in config.items()
            if section != 'params'}
        return absolute(rest) | named(others), \
            absolute(list(own)) | named(params)


def setup_key(project: str, name: str, content: Options | None) -> str:
    """
    Return the key of a setup (see RenderTask): of one that is
    edited, whatever its parameters are, and what is of its fit alone.
    """
    return key_of(
        'setup', project=project, name=name,
        content=None if content is None else {
            section: value for section, value in content.items()
            if section not in ('params', *OF_THE_FIT)})


def run_key(run_id: str) -> str:
    """Return the key of a run (see RenderTask)."""
    return key_of('run', run_id=run_id)


def load_setup(
        context: RenderContext, project: str, name: str,
        content: Options | None
) -> tuple[LoadedSetup, SetupParams]:
    """
    Return a setup of a project, as it is saved, or as it is edited if
    its content is given, loaded unless the worker keeps it; and its
    parameters.

    Raises
    ------
    NotFound
        If there is no such project, or no such setup saved.
    Invalid
        If it has an error, the first of which it is.
    """
    return _loaded(
        context, setup_key(project, name, content),
        SetupSource.of_setup(context.workspace, project, name, content))


def load_run(
        context: RenderContext, run_id: str
) -> tuple[LoadedSetup, SetupParams]:
    """
    Return the setup of a run at its best fit, loaded unless the worker
    keeps it; and its parameters.

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If it has no best fit yet, or an error.
    """
    return _loaded(
        context, run_key(run_id),
        SetupSource.of_run(context.workspace, run_id))


def _loaded(
        context: RenderContext, key: str, source: SetupSource
) -> tuple[LoadedSetup, SetupParams]:
    """Return a setup of a source, and its parameters."""
    with input_errors():
        loaded = context.loaded(key, lambda: LoadedSetup(source))
        return loaded, loaded.params(source)


def _are_same(one: ParamValues | None, other: ParamValues | None) -> bool:
    """Check whether two sets of values of parameters are the same."""
    if one is None or other is None:
        return one is other
    return one.keys() == other.keys() and all(
        np.array_equal(value, other[name]) for name, value in one.items())
