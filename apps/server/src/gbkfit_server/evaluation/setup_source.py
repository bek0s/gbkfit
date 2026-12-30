"""
The source that a setup is read from (see SetupSource): the file of the
setup, the options in an editor, or the best fit of a run.
"""

import dataclasses
import os
import time
from collections.abc import Mapping
from pathlib import Path

import ruamel.yaml

import gbkfit.migration
import gbkfit.outputs
import gbkfit.project
import gbkfit.setup
from gbkfit.config import FORMAT_VERSION, config_text
from gbkfit_server.describe.problems import problem_of
from gbkfit_server.errors import (
    InUse,
    Invalid,
    WrongState,
    input_errors,
    plain_message,
)
from gbkfit_server.files.states import NO_FILES, FileStates
from gbkfit_server.model import Options
from gbkfit_server.workspace.names import run_name_of
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.run_folders import best_fit_kind
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'OF_THE_FIT',
    'SetupSource'
]


# The sections that a model does not need. They are left out, because an
# error in them (e.g. a missing limit) should not hide the model.
OF_THE_FIT = ('fitter', 'workers', 'bootstrap')


@dataclasses.dataclass(frozen=True)
class SetupSource:
    """
    The source that a setup is read from.

    Attributes
    ----------
    filename : str
        The path of the file.
    project : Project or None
        The project of the setup. None if the file is in no project.
    content : Options or None
        The options that are used in place of the file, without the
        sections OF_THE_FIT. None if the file is used.
    files : FileStates
        The files that the choice of the file depends on, e.g. the
        manifest of a run.
    """
    filename: str
    project: gbkfit.project.Project | None
    content: Options | None = None
    files: FileStates = NO_FILES

    @classmethod
    def of_setup(
            cls, workspace: Workspace, project: str, name: str,
            content: Options | None
    ) -> SetupSource:
        """
        Return the source of a setup of a project.

        Parameters
        ----------
        workspace : Workspace
            The workspace of the project.
        project : str
            The path of the project in the workspace.
        name : str
            The name of the setup.
        content : Options or None
            The options of the setup in an editor. None if the setup is
            read as it is saved.

        Raises
        ------
        NotFound
            If there is no such project, or no such saved setup.
        OtherFormat
            If the project is of an older version of the format.
        """
        opened = workspace.open_current_project(project)
        if content is None:
            return cls(setup_file(opened, name), opened)
        with input_errors():
            filename = str(piece_file(opened, 'setups', name))
        return cls(filename, opened, {
            section: value for section, value in content.items()
            if section not in OF_THE_FIT})

    @classmethod
    def of_run(cls, workspace: Workspace, run_id: str) -> SetupSource:
        """
        Return the source of a run at its best fit. This is the solution
        of its result. Before there is a result, it is the best point
        that the fitter has tried.

        Raises
        ------
        NotFound
            If there is no such run.
        InUse
            If the run waits or runs, and has no best fit yet.
        WrongState
            If the run ended without a best fit.
        OtherFormat
            If the project is of an older version of the format.
        """
        since = time.time_ns()
        record = workspace.open_run(run_id)
        workspace.check_current(run_id)
        if (kind := best_fit_kind(record)) is None:
            if record.state == 'running':
                raise InUse(f"{run_name_of(run_id)} has no best fit yet")
            raise WrongState(f"{run_name_of(run_id)} has no best fit")
        filename = record.filename(record.product(kind))
        # The manifest changes when the run gets a solution
        manifest = os.path.join(
            workspace.path(run_id), gbkfit.outputs.MANIFEST)
        return cls(
            filename, gbkfit.project.find(filename),
            files=FileStates.of([manifest], since))

    @property
    def folder(self) -> str:
        """The folder of the project, or of the file without one."""
        return os.path.dirname(self.filename) if self.project is None \
            else self.project.path

    def describe(self) -> gbkfit.setup.Description:
        """
        Return the description of the setup (see gbkfit.setup.describe).

        Raises
        ------
        Invalid
            If the setup has an error. Only the first one is given.
        """
        description = gbkfit.setup.describe(self.filename, self._texts())
        for problem in description.problems:
            if problem.severity == 'error':
                raise Invalid(
                    plain_message(str(problem)), (problem_of(problem),))
        return description

    def _texts(self) -> Mapping[str, str] | None:
        """
        Return the text to read in place of the file, by the path of the
        file. Return None if the file itself is read.

        The text is the content, if it is given. Otherwise it is the
        file brought to the current version of the format, if the file
        is older. The best fit of an old run can be older than its
        project, because runs are not changed when a project is
        migrated.
        """
        if self.content is not None:
            return {self.filename: config_text(self.content)}
        try:
            text = Path(self.filename).read_text(encoding='utf-8')
            config = ruamel.yaml.YAML(typ='safe').load(text)
        except (OSError, ruamel.yaml.YAMLError):
            # The error is then found when the file is described
            return None
        if not isinstance(config, dict) \
                or config.get('version') in (None, FORMAT_VERSION):
            return None
        gbkfit.migration.migrate(config)
        # The migration can give sequences that are not lists.
        # config_text writes them as lists.
        return {self.filename: config_text(config)}
