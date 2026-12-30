"""
What changed between two recipes of a fit (configurations of setups, the
pieces they name in place): the options that differ, each with the piece
that has it, for people to read (e.g. of a run, since the one before).
"""

import json
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal, TypeGuard

from pydantic import Field

from gbkfit_server.model import Model, OptionPath


__all__ = [
    'OptionValue',
    'Recipe',
    'RecipeChange',
    'RecipeChanges',
    'RecipeChangesRequest',
    'RunRecipe',
    'SetupRecipe',
    'recipe_changes'
]


# The sections of a configuration that do not say what is fitted, but
# its file, or where its models are evaluated
_NOT_THE_RECIPE = ('version', 'root', 'driver', 'drivers', 'workers')


class SetupRecipe(Model):
    """The recipe of a setup, as it and its pieces are saved."""
    kind: Literal['setup'] = 'setup'
    project: str
    setup: str


class RunRecipe(Model):
    """The recipe of a run, as it ran or, if it waits, is to run."""
    kind: Literal['run'] = 'run'
    run_id: str


type Recipe = Annotated[
    SetupRecipe | RunRecipe, Field(discriminator='kind')]


class RecipeChangesRequest(Model):
    """A recipe, and the one before it that it is compared with."""
    of: Recipe
    since: Recipe


class OptionValue(Model):
    """The value of an option that is there, which can be null."""
    value: Any


class RecipeChange(Model):
    """
    An option that differs between two recipes. A piece of another type
    is one change, that of its type; one added or taken out is one too,
    with its options as its value.
    """
    path: OptionPath
    """The pieces of a list are by their names, if they have them."""
    owners: tuple[str | None, ...]
    """
    The type of the piece that each key of the path is an option of, in
    the later recipe; null: a place in a list, or a piece of no type.
    """
    before: OptionValue | None
    """null: absent."""
    after: OptionValue | None
    """null: absent."""


class RecipeChanges(Model):
    """What changed from a recipe to another, by its sections."""
    changes: tuple[RecipeChange, ...]


def recipe_changes(
        before: Mapping[str, Any], after: Mapping[str, Any]
) -> tuple[RecipeChange, ...]:
    """
    Return what changed from one configuration to another, in the order
    of their sections, whatever does not change what is fitted left out
    (its version, its root, its drivers and its workers). An option that
    is null is as one that is absent.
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
    """Yield what changed of an option at a path (None: absent)."""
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
    """Return an option of a piece; None if it is absent."""
    return OptionValue(value=options[key]) if key in options else None


def _are_pieces(
        value: Any
) -> TypeGuard[dict[str, Any] | list[dict[str, Any] | None]]:
    """
    Return whether a value is a piece or a list of them (or of none,
    null).
    """
    return isinstance(value, dict) or isinstance(value, list) and all(
        item is None or isinstance(item, dict) for item in value)


def _by_name(
        pieces: dict[str, Any] | list[dict[str, Any] | None]
) -> dict[str | int, Any]:
    """
    Return the pieces of a list (or one alone, as a list of one) by
    their names; those without one, by their places.
    """
    if isinstance(pieces, dict):
        pieces = [pieces]
    return {
        i if piece is None else piece.get('name') or i: piece
        for i, piece in enumerate(pieces)}


def _plain(config: Any) -> Any:
    """
    Return a configuration as plain JSON values (e.g. the numbers of
    YAML and of JSON alike), for comparing two.
    """
    return json.loads(json.dumps(config, default=str))
