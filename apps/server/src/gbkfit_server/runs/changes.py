"""
What changed between two recipes of a fit (configurations of setups, the
pieces they name in place): the options that differ, each with the piece
that has it, for people to read (e.g. of a run, since the one before).
"""

import dataclasses
import json
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel


__all__ = [
    'Change',
    'ChangeInfo',
    'recipe_changes'
]


# The sections of a configuration that do not say what is fitted, but
# its file, or where its models are evaluated
_NOT_THE_RECIPE = ('version', 'root', 'driver', 'drivers', 'workers')


class ChangeInfo(BaseModel):
    """
    An option that differs between two recipes (see Change): its path in
    them, the type of the piece that each key of it is an option of, and
    its values before and after (null: absent).
    """
    path: list[str | int]
    owners: list[str | None]
    before: Any
    after: Any


@dataclasses.dataclass
class Change:
    """
    An option that differs between two recipes: its path in them (the
    pieces of a list by their names, if they have them; e.g.
    ['galaxies', 0, 'mass', 'halo', 'type']); of each key of the path,
    the type of the piece it is an option of, in the later recipe (None
    of one without a type, and of a place in a list); and its values in
    the earlier one and in the later one (None: absent, or null). A
    piece of another type is one change, that of its type; one added or
    taken out is one too, with its options as its value.
    """
    path: list[str | int]
    owners: list[str | None]
    before: Any
    after: Any


def recipe_changes(
        before: Mapping[str, Any], after: Mapping[str, Any]
) -> list[Change]:
    """
    Return what changed from one configuration to another, in the order
    of their sections, whatever does not change what is fitted left out
    (its version, its root, its drivers and its workers).
    """
    return list(_changes([], [], *(
        {k: v for k, v in _plain(config).items() if k not in _NOT_THE_RECIPE}
        for config in (before, after))))


def _changes(
        path: list[str | int], owners: list[str | None], before: Any,
        after: Any
) -> Iterator[Change]:
    """Yield what changed of an option at a path."""
    if before == after:
        return
    if isinstance(before, dict) and isinstance(after, dict):
        type_ = after.get('type')
        if before.get('type') != type_:
            yield Change(
                [*path, 'type'], [*owners, type_], before.get('type'), type_)
            return
        for key in [*before, *(k for k in after if k not in before)]:
            yield from _changes(
                [*path, key], [*owners, type_], before.get(key),
                after.get(key))
    elif _are_pieces(before) and _are_pieces(after):
        pieces, later = _by_name(before), _by_name(after)
        for key in [*pieces, *(k for k in later if k not in pieces)]:
            yield from _changes(
                [*path, key], [*owners, None], pieces.get(key),
                later.get(key))
    else:
        yield Change(path, owners, before, after)


def _are_pieces(value: Any) -> bool:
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
