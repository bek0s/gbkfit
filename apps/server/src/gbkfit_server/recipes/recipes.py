"""
The recipes of the fits of a workspace: of a setup as it is saved, and
of a run as it ran, or is to run.
"""

from collections.abc import Mapping
from typing import Any

import gbkfit.setup
from gbkfit_server.errors import input_errors
from gbkfit_server.runs.files import recipe_of
from gbkfit_server.runs.known import KnownRuns
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.workspace import Workspace

from .changes import (
    Recipe,
    RecipeChanges,
    RecipeChangesRequest,
    SetupRecipe,
    recipe_changes,
)


__all__ = [
    'Recipes'
]


class Recipes:
    """
    The recipes of the fits of a workspace.

    Parameters
    ----------
    workspace : Workspace
        The workspace.
    runs : KnownRuns
        What is known of the runs, also of those that wait.
    """

    def __init__(self, workspace: Workspace, runs: KnownRuns):
        self._workspace = workspace
        self._runs = runs

    def changes(self, request: RecipeChangesRequest) -> RecipeChanges:
        """
        Return what changed from a recipe to another.

        Raises
        ------
        NotFound
            If there is no such project, setup or run.
        Invalid
            If one cannot be read (e.g. the setup has an error, or the
            run kept no configuration).
        """
        return RecipeChanges(changes=recipe_changes(
            self._configuration(request.since),
            self._configuration(request.of)))

    def _configuration(self, recipe: Recipe) -> dict[str, Any]:
        """Return the configuration of a recipe (see changes)."""
        if isinstance(recipe, SetupRecipe):
            project = self._workspace.open_current_project(recipe.project)
            return _read(setup_file(project, recipe.setup))
        if (launch := self._runs.launch_of(recipe.run_id)) is not None:
            return _read(launch.setup_file, launch.texts)
        return recipe_of(self._workspace.open_run(recipe.run_id))


def _read(
        filename: str, texts: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """
    Read a setup with the pieces that it names in place, of texts in
    place of the files, if given.
    """
    with input_errors():
        return gbkfit.setup.read_config(filename, texts=texts).config
