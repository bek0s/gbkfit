"""
The changes between two recipes of a fit, for people to read: e.g. what
changed in a run since the run before it. A recipe is a configuration
with the options of the pieces in place of their names.
"""

import json
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal, TypeGuard

from pydantic import Field

import gbkfit.setup
from gbkfit_server.errors import input_errors
from gbkfit_server.model import Model, OptionPath
from gbkfit_server.runs.details import asked_recipe
from gbkfit_server.runs.files import recipe_of
from gbkfit_server.runs.known import KnownRuns
from gbkfit_server.workspace.piece_files import setup_file
from gbkfit_server.workspace.workspace import Workspace


__all__ = [
    'OptionValue',
    'Recipe',
    'RecipeChange',
    'RecipeChanges',
    'RecipeChangesRequest',
    'RunRecipe',
    'SetupRecipe',
    'compare_recipes',
    'recipe_changes'
]


# The sections that do not change what is fitted. They are about the
# file itself, or about where the models are evaluated.
_NOT_THE_RECIPE = ('version', 'root', 'driver', 'drivers', 'workers')


class SetupRecipe(Model):
    """The recipe of a setup, as it is saved with its pieces."""
    kind: Literal['setup'] = 'setup'
    project: str
    setup: str


class RunRecipe(Model):
    """
    The recipe that a run fitted or, if the run waits, is to fit.
    """
    kind: Literal['run'] = 'run'
    run_id: str


type Recipe = Annotated[
    SetupRecipe | RunRecipe, Field(discriminator='kind')]


class RecipeChangesRequest(Model):
    """Two recipes to compare."""
    of: Recipe
    """The later recipe."""
    since: Recipe
    """The earlier recipe."""


class OptionValue(Model):
    """
    The value of an option. The value can be null, which is different
    from an option that is absent.
    """
    value: Any


class RecipeChange(Model):
    """
    An option that differs between two recipes. A part whose type
    changed is one change, of its option `type`. A part that was added
    or removed is one change, with all the options of the part as the
    value.
    """
    path: OptionPath
    """
    The path of the option in the recipe. An item of a list is given by
    its name, or by its index if it has no name.
    """
    owners: tuple[str | None, ...]
    """
    For each key of the path, the type of the part that has the key as
    an option, in the later recipe. null if the key is an item of a
    list, or if the part has no type.
    """
    before: OptionValue | None
    """The value in the earlier recipe; null if the option is absent."""
    after: OptionValue | None
    """The value in the later recipe; null if the option is absent."""


class RecipeChanges(Model):
    """The changes between two recipes, in the order of the sections."""
    changes: tuple[RecipeChange, ...]


def compare_recipes(
        workspace: Workspace, runs: KnownRuns, request: RecipeChangesRequest
) -> RecipeChanges:
    """
    Return the changes between two recipes (see recipe_changes).

    Raises
    ------
    NotFound
        If there is no such project, setup or run.
    Invalid
        If a recipe cannot be read, e.g. because the setup has an error,
        or because the run wrote no configuration.
    """
    return RecipeChanges(changes=recipe_changes(
        _configuration(workspace, runs, request.since),
        _configuration(workspace, runs, request.of)))


def _configuration(
        workspace: Workspace, runs: KnownRuns, recipe: Recipe
) -> Mapping[str, Any]:
    """
    Return the configuration of a recipe, with the options of the pieces
    in place of their names.
    """
    if isinstance(recipe, SetupRecipe):
        project = workspace.open_current_project(recipe.project)
        with input_errors():
            return gbkfit.setup.read_config(
                setup_file(project, recipe.setup)).config
    if (launch := runs.launch_of(recipe.run_id)) is not None:
        return asked_recipe(launch).options
    return recipe_of(workspace.open_run(recipe.run_id))


def recipe_changes(
        before: Mapping[str, Any], after: Mapping[str, Any]
) -> tuple[RecipeChange, ...]:
    """
    Return the changes from one configuration to another, in the order
    of the sections. The sections that do not change what is fitted are
    left out (see _NOT_THE_RECIPE).
    """
    return tuple(_changes((), (), *(
        OptionValue(value={
            k: v for k, v in _plain(config).items()
            if k not in _NOT_THE_RECIPE})
        for config in (before, after))))


def _changes(
        path: OptionPath, owners: tuple[str | None, ...],
        before: OptionValue | None, after: OptionValue | None
) -> Iterator[RecipeChange]:
    """
    Yield the changes of the option at a path. The value before or after
    is None if the option is absent.
    """
    was, now = (
        None if option is None else option.value
        for option in (before, after))
    if was == now:
        return
    if isinstance(was, dict) and isinstance(now, dict):
        type_ = now.get('type')
        inner = (*owners, type_)
        if was.get('type') != type_:
            yield RecipeChange(
                path=(*path, 'type'), owners=inner,
                before=_option(was, 'type'), after=_option(now, 'type'))
            return
    elif _are_pieces(was) and _are_pieces(now):
        was, now = _by_name(was), _by_name(now)
        inner = (*owners, None)
    else:
        yield RecipeChange(
            path=path, owners=owners, before=before, after=after)
        return
    for key in [*was, *(k for k in now if k not in was)]:
        yield from _changes(
            (*path, key), inner, _option(was, key), _option(now, key))


def _option(
        options: Mapping[Any, Any], key: str | int) -> OptionValue | None:
    """Return the option of a key; None if the option is absent."""
    return OptionValue(value=options[key]) if key in options else None


def _are_pieces(
        value: Any
) -> TypeGuard[dict[str, Any] | list[dict[str, Any] | None]]:
    """
    Return whether a value is a part (a dict), or a list of parts, some
    of which can be null.
    """
    return isinstance(value, dict) or isinstance(value, list) and all(
        item is None or isinstance(item, dict) for item in value)


def _by_name(
        pieces: dict[str, Any] | list[dict[str, Any] | None]
) -> dict[str | int, Any]:
    """
    Return the parts of a list by their names, or by their indices if
    they have no name. One part alone counts as a list with one part.
    """
    if isinstance(pieces, dict):
        pieces = [pieces]
    return {
        i if piece is None else piece.get('name') or i: piece
        for i, piece in enumerate(pieces)}


def _plain(config: Any) -> Any:
    """
    Return a configuration as plain values of JSON, so that two
    configurations compare equal whether they were read from YAML or
    from JSON.
    """
    return json.loads(json.dumps(config, default=str))
