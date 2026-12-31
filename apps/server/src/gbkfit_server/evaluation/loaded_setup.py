"""
A setup that is loaded without its parameters (see LoadedSetup). It can
be evaluated with any parameters, because the free parameters, limits,
ties and priors do not change what was loaded. A worker keeps the loaded
setup for the next renders of the setup or of the run (see load_setup
and load_run).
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
        The files that the setup was read from, including the files of
        the parameters.
    """
    space: ParamSpace
    files: FileStates


class LoadedSetup(EvaluatedModel):
    """
    A setup loaded without its parameters.

    Parameters
    ----------
    source : SetupSource
        The source that the setup is read from.

    Attributes
    ----------
    group : ObservationGroup
        The galaxies and the observations of the setup.

    Raises
    ------
    Invalid
        If the setup has an error. Only the first one is given.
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
        # The sections with the names that the parameters can refer to,
        # and the parameters that were read last, with their section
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
        # The plan and the objective are made when they are first
        # needed. The plan depends on the start values if there are
        # lenses. The objective depends on the solved parameters.
        self._plan: Made[GroupPlan] | None = None
        self._reference: ParamValues | None = None
        self._objective: Made[Objective] | None = None
        self._solves: Mapping[str, Solve] | None = None
        # Whether the library gave a warning at the last evaluation
        self._has_warned = False
        # The data of each observation
        self._data: dict[int, Made[Items]] = {}

    def params(self, source: SetupSource) -> SetupParams:
        """
        Return the parameters of a source. Apart from its parameters,
        the source must be the same as the one that was loaded.

        Raises
        ------
        ConfigError
            If a name of a piece cannot be replaced by its options.
        Invalid
            If the parameters have an error.
        """
        if source.content is None:
            return SetupParams(self._space[1], self.files)
        since = time.time_ns()
        # Only the pieces of the parameters are read again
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
        Evaluate the setup at the starts of its parameters. The solved
        parameters are solved at these values.

        Parameters
        ----------
        space : ParamSpace
            The parameters (see params).
        driver : Driver
            The driver, which must be the same at each call.
        notes : list of str
            The list that the warnings of the library are added to.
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
        """The plan of the group. The setup must be evaluated before."""
        assert self._plan is not None
        return self._plan.value

    @property
    def objective(self) -> Objective | None:
        """The objective, after an evaluation; None without data."""
        return None if self._objective is None else self._objective.value

    def model(
            self, observation_index: int, evaluation: SetupEvaluation,
            notes: list[str]
    ) -> Items:
        """
        Return the arrays of an observation: the model and, if the
        observation has data, the data, their errors and the residuals.

        Parameters
        ----------
        observation_index : int
            The index of the observation.
        evaluation : SetupEvaluation
            The last evaluation of the setup.
        notes : list of str
            The list that the warnings of the library are added to.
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
        """Return the arrays of an observation, from the outputs."""
        return items_of(
            self.group.observations()[observation_index], outputs,
            self.group.observation_label(observation_index),
            self._likelihoods.datasets()[observation_index])

    def _set_up(
            self, space: ParamSpace, driver: Driver, notes: list[str]
    ) -> tuple[GroupPlan, Objective | None]:
        """
        Return the plan and the objective for the parameters. Each is
        made again only if the parameters change it. The warnings of the
        library are added to the notes.
        """
        group, likelihoods = self.group, self._likelihoods
        # The plan places the planes behind lenses at the starts of the
        # parameters
        reference = space.reference() if group.lenses() else None
        # A plan gives some warnings only once, e.g. that the channels
        # cut a line. It is made again after a warning, so that the next
        # evaluation gives the warnings that still hold.
        if self._plan is None or self._has_warned \
                or not _are_same(reference, self._reference):
            # The old plan is freed first, because there may be no
            # memory for both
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
        Return the parameters of a section `params`, which has the
        options of the pieces in place of their names.

        Raises
        ------
        Invalid
            If the parameters have an error.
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
        # Something is wrong. The whole setup is described in this case,
        # so that the first error has its usual message.
        described = source.describe().params
        assert described is not None
        return described

    def _files_of(
            self, config: Mapping[str, Any], sources: gbkfit.project.Sources
    ) -> tuple[set[str], set[str]]:
        """
        Return the files of a configuration: the files of its pieces and
        the files that it names. The first set has the files of all
        sections except the parameters, and the second set has the files
        that only the parameters need.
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
    Return the key of a setup (see RenderTask). The key of a setup in an
    editor does not depend on the parameters, nor on the sections
    OF_THE_FIT.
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
    Return a setup of a project and its parameters. The setup is loaded
    if the worker does not keep it.

    Parameters
    ----------
    context : RenderContext
        The context of the render.
    project : str
        The path of the project in the workspace.
    name : str
        The name of the setup.
    content : Options or None
        The options of the setup in an editor. None if the setup is read
        as it is saved.

    Raises
    ------
    NotFound
        If there is no such project, or no such saved setup.
    Invalid
        If the setup has an error. Only the first one is given.
    """
    return _loaded(
        context, setup_key(project, name, content),
        SetupSource.of_setup(context.workspace, project, name, content))


def load_run(
        context: RenderContext, run_id: str
) -> tuple[LoadedSetup, SetupParams]:
    """
    Return the setup of a run and its parameters at the best fit. The
    setup is loaded if the worker does not keep it.

    Raises
    ------
    NotFound
        If there is no such run.
    Invalid
        If the run has no best fit, or if its setup has an error.
    """
    return _loaded(
        context, run_key(run_id),
        SetupSource.of_run(context.workspace, run_id))


def _loaded(
        context: RenderContext, key: str, source: SetupSource
) -> tuple[LoadedSetup, SetupParams]:
    """Return the setup of a source, and its parameters."""
    with input_errors():
        loaded = context.loaded(key, lambda: LoadedSetup(source))
        return loaded, loaded.params(source)


def _are_same(one: ParamValues | None, other: ParamValues | None) -> bool:
    """Return whether two sets of values of parameters are equal."""
    if one is None or other is None:
        return one is other
    return one.keys() == other.keys() and all(
        np.array_equal(value, other[name]) for name, value in one.items())
