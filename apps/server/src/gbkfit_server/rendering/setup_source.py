"""
What a setup to evaluate is read from (see SetupSource): its file, the
options of an editor in its place, or the best fit of a run.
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
from gbkfit_server.model import Options
from gbkfit_server.workspace.file_states import NO_FILES, FileStates
from gbkfit_server.workspace.names import run_name_of
from gbkfit_server.workspace.piece_files import piece_file, setup_file
from gbkfit_server.workspace.run_folders import best_fit_kind
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'OF_THE_FIT',
    'SetupSource'
]


# The sections that a model does not need: one that is wrong (e.g. a
# fitter without the limits it needs) hides nothing
OF_THE_FIT = ('fitter', 'workers', 'bootstrap')


@dataclasses.dataclass(frozen=True)
class SetupSource:
    """
    What a setup is read from.

    Attributes
    ----------
    filename : str
        Its file.
    project : Project or None
        The project that it is in.
    content : Options or None
        Its options in place of those of the file, without those of the
        fit alone.
    files : FileStates
        The files that say which one its file is.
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
        Return that of a setup of a project, as it is saved, or as it is
        edited if its content is given.

        Raises
        ------
        NotFound
            If there is no such project, or no such setup saved.
        OtherFormat
            If the project is of an older version.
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
        Return that of a run at the solution of its result, or, before
        it has one, at the best point that its fitter tried.

        Raises
        ------
        NotFound
            If there is no such run.
        InUse
            If it waits or runs, and has no best fit yet.
        WrongState
            If it ended without one.
        OtherFormat
            If its project is of an older version.
        """
        since = time.time_ns()
        record = workspace.open_run(run_id)
        workspace.check_current(run_id)
        if (kind := best_fit_kind(record)) is None:
            if record.state == 'running':
                raise InUse(f"{run_name_of(run_id)} has no best fit yet")
            raise WrongState(f"{run_name_of(run_id)} has no best fit")
        filename = record.filename(record.product(kind))
        # Its manifest says when it has a solution
        manifest = os.path.join(
            workspace.path(run_id), gbkfit.outputs.MANIFEST)
        return cls(
            filename, gbkfit.project.find(filename),
            files=FileStates.of([manifest], since))

    @property
    def folder(self) -> str:
        """That of its project, or else of its file."""
        return os.path.dirname(self.filename) if self.project is None \
            else self.project.path

    def describe(self) -> gbkfit.setup.Description:
        """
        Return its description (see gbkfit.setup.describe).

        Raises
        ------
        Invalid
            If it has an error, the first of which it is.
        """
        description = gbkfit.setup.describe(self.filename, self._texts())
        for problem in description.problems:
            if problem.severity == 'error':
                raise Invalid(
                    plain_message(str(problem)), (problem_of(problem),))
        return description

    def _texts(self) -> Mapping[str, str] | None:
        """
        Return the text to read in place of its file, if any: that of
        its content, or that of a file of an older version of the format
        (e.g. the best fit of an older run: a whole configuration, which
        its project is migrated without) in the current one.
        """
        if self.content is not None:
            return {self.filename: config_text(self.content)}
        try:
            text = Path(self.filename).read_text(encoding='utf-8')
            config = ruamel.yaml.YAML(typ='safe').load(text)
        except (OSError, ruamel.yaml.YAMLError):
            # Its description says why
            return None
        if not isinstance(config, dict) \
                or config.get('version') in (None, FORMAT_VERSION):
            return None
        gbkfit.migration.migrate(config)
        # As plain values: the rules may give sequences of their own
        return {self.filename: config_text(config)}
