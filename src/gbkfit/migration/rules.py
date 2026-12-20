"""
The parts of the rules of migrations (see Rule): their base, the changes
they make, and the helpers they share to rewrite configurations in
place, with the comments and the styles of YAML.
"""

import abc
import dataclasses
import re
from collections.abc import (
    Callable, Iterator, Mapping, MutableMapping, Sequence)
from typing import Any, NamedTuple

from ruamel.yaml.comments import CommentedMap, CommentedSeq


__all__ = [
    'EXPRESSIONS',
    'Change',
    'DataOptions',
    'PiecesView',
    'Rule',
    'ViewedPiece',
    'components',
    'flow',
    'insert_after',
    'insert_first',
    'items',
    'like',
    'rename',
    'renamed_params',
    'replace_key',
    'replaced'
]


# The options of params sections that hold names of parameters (others
# hold e.g. file names)
EXPRESSIONS = ('properties', 'derived', 'priors')


class Change(NamedTuple):
    """
    A change of a configuration by a migration: its path in the
    configuration (option names and list indices), and what changed, or
    what to change by hand where the migration cannot.
    """
    path: list[str | int]
    message: str


@dataclasses.dataclass(frozen=True)
class DataOptions:
    """
    The work that a rule leaves to the end of the migration of a project
    (see PiecesView.deferred): give an observation piece the options
    that its data give it, once the pieces are of the current version,
    read by the current code (see migrate_project). A rule never reads
    data or loads pieces itself: the code of today reads only the
    format of today.

    Attributes
    ----------
    observation : str
        The name of the observation piece.
    dataset : str or Mapping
        Its dataset: the name of a dataset piece, or one in place, of
        the format of version.
    version : int
        The version of the format of a dataset in place (that of the
        rule), which the rules after it rewrite.
    """
    observation: str
    dataset: str | Mapping[str, Any]
    version: int


class PiecesView(dict):
    """
    The pieces of a project, together, as rules rewrite them
    (see migrate_project): a configuration whose sections are lists of
    the pieces (of some sections, followed by copies of the items in
    place in its setups, whose changes are not kept). Not one setup: a
    rule that makes a choice for a whole setup (e.g. its cosmology, from
    those of its galaxies) leaves it to the setups, which it sees with
    their galaxies. A rule that needs the data of the pieces leaves the
    work to the end, in deferred (see DataOptions).

    Parameters
    ----------
    *args, **sections
        The sections, as those of a dict.
    names : Mapping of str to Sequence of str, optional
        The names of the pieces of each section, in the order of the
        section (the items after them are copies of items of setups).
    """

    def __init__(
            self,
            *args: Any,
            names: Mapping[str, Sequence[str]] | None = None,
            **sections: Any
    ):
        super().__init__(*args, **sections)
        self.names = {
            section: list(found) for section, found in (names or {}).items()}
        self.deferred: list[DataOptions] = []

    def piece(self, section: str, name: str) -> Any:
        """
        Return the piece of a section by its name, as the rules rewrote
        it so far; None if the section has no piece of the name.
        """
        found = self.names.get(section, [])
        return self[section][found.index(name)] if name in found else None


class ViewedPiece(dict):
    """
    A copy of a piece that a setup names, as rules see it in the setup
    (see migrate_project): as it was, for what the setup takes of it
    (e.g. the parameters of a galaxy, or the likelihood of an
    observation). What rules change in it is not kept: the piece is
    rewritten with the other pieces, once for all the setups.

    Parameters
    ----------
    piece : str
        The name of the piece.
    content : Mapping
        The piece.
    """

    def __init__(self, piece: str, content: Mapping[str, Any]):
        super().__init__(content)
        self.piece = piece


class Rule(abc.ABC):
    """
    A change of the format of configurations: of those of the version
    before its own (see version) to its own.
    """

    @staticmethod
    @abc.abstractmethod
    def version() -> int:
        """Return the version of the format that it rewrites to."""

    @abc.abstractmethod
    def rewrite(self, config: MutableMapping[str, Any]) -> list[Change]:
        """
        Rewrite the old forms of a configuration in the new form, in
        place.

        Parameters
        ----------
        config : MutableMapping
            The configuration. It can have only some of its sections
            (e.g. a piece of a project), and their items can be names of
            pieces, which are left as they are. A section can be a list
            of dictionaries (e.g. the pieces of a project).

        Returns
        -------
        list of Change
            The changes.
        """


def items(
        config: Mapping[str, Any], section: str
) -> Iterator[tuple[list[str | int], MutableMapping[str, Any]]]:
    """
    Yield the dictionaries of a section of a configuration with their
    paths: the section itself, if a dictionary, or each of its items
    that is one (not the names of pieces).

    Parameters
    ----------
    config : Mapping
        The configuration.
    section : str
        The name of the section.

    Yields
    ------
    (list, MutableMapping)
        The path of each dictionary, and the dictionary.
    """
    value = config.get(section)
    if isinstance(value, MutableMapping):
        yield [section], value
    elif isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, MutableMapping):
                yield [section, i], item


def components(
        galaxy: Mapping[str, Any]
) -> Iterator[tuple[list[str | int], MutableMapping[str, Any]]]:
    """
    Yield the components of a galaxy that are dictionaries, with their
    paths in it.

    Parameters
    ----------
    galaxy : Mapping
        The configuration of the galaxy.

    Yields
    ------
    (list, MutableMapping)
        The path of each component, and the component.
    """
    components = galaxy.get('components')
    if isinstance(components, MutableMapping):
        yield ['components'], components
    elif isinstance(components, list):
        for i, component in enumerate(components):
            if isinstance(component, MutableMapping):
                yield ['components', i], component


def rename(mapping: MutableMapping[str, Any], old: str, new: str) -> None:
    """
    Rename a key of a dictionary in place, at its position (with its
    comments, of YAML).

    Parameters
    ----------
    mapping : MutableMapping
        The dictionary.
    old, new : str
        The key, and its new name.
    """
    position = list(mapping).index(old)
    value = mapping.pop(old)
    if isinstance(mapping, CommentedMap):
        mapping.insert(position, new, value)
        if old in mapping.ca.items:
            mapping.ca.items[new] = mapping.ca.items.pop(old)
    else:
        pairs = list(mapping.items())
        pairs.insert(position, (new, value))
        mapping.clear()
        mapping.update(pairs)


def insert_after(
        mapping: MutableMapping[str, Any], after: str, key: str, value: Any
) -> None:
    """
    Set a key of a dictionary in place, after the key after (or last if
    it has none), unless it has the key already.
    """
    if key in mapping:
        return
    keys = list(mapping)
    position = keys.index(after) + 1 if after in keys else len(keys)
    if isinstance(mapping, CommentedMap):
        mapping.insert(position, key, value)
        return
    pairs = list(mapping.items())
    pairs.insert(position, (key, value))
    mapping.clear()
    mapping.update(pairs)


def replace_key(
        mapping: MutableMapping[str, Any],
        key: str,
        pairs: Mapping[str, Any],
        comments: Mapping[str, Any] | None = None
) -> None:
    """
    Replace a key of a dictionary in place by the given pairs, at its
    position. Of YAML, the comment of the key goes to the first pair,
    and the pairs take their comments in comments (the dictionary they
    come from), if given.

    Parameters
    ----------
    mapping : MutableMapping
        The dictionary.
    key : str
        The key.
    pairs : Mapping
        The pairs that replace it, in their order.
    comments : Mapping, optional
        The dictionary whose comments of the pairs they take.
    """
    position = list(mapping).index(key)
    mapping.pop(key)
    if not isinstance(mapping, CommentedMap):
        entries = list(mapping.items())
        entries[position:position] = list(pairs.items())
        mapping.clear()
        mapping.update(entries)
        return
    comment = mapping.ca.items.pop(key, None)
    for offset, (name, value) in enumerate(pairs.items()):
        mapping.insert(position + offset, name, value)
    if comment is not None and pairs:
        mapping.ca.items[next(iter(pairs))] = comment
    if isinstance(comments, CommentedMap):
        for name in pairs:
            if name in comments.ca.items:
                mapping.ca.items[name] = comments.ca.items[name]


def insert_first(
        mapping: MutableMapping[str, Any], key: str, value: Any
) -> None:
    """
    Set a key of a dictionary in place, as its first one.

    Parameters
    ----------
    mapping : MutableMapping
        The dictionary.
    key : str
        The key.
    value : Any
        Its value.
    """
    mapping.pop(key, None)
    if isinstance(mapping, CommentedMap):
        mapping.insert(0, key, value)
    else:
        pairs = list(mapping.items())
        mapping.clear()
        mapping.update([(key, value)] + pairs)


def like[T](sequence: list[Any], items: list[T]) -> list[T]:
    """
    Return items as a list of the style of a sequence (of YAML: flow or
    block).

    Parameters
    ----------
    sequence : list
        The sequence whose style the items take.
    items : list
        The items.

    Returns
    -------
    list
        The items, in a list of that style.
    """
    if not isinstance(sequence, CommentedSeq):
        return items
    result = CommentedSeq(items)
    if sequence.fa.flow_style():
        result.fa.set_flow_style()
    return result


def flow(mapping: dict[str, Any]) -> CommentedMap:
    """
    Return a dictionary as one of the flow style of YAML.

    Parameters
    ----------
    mapping : dict
        The dictionary.

    Returns
    -------
    CommentedMap
        The dictionary, of the flow style.
    """
    result = CommentedMap(mapping)
    result.fa.set_flow_style()
    return result


def replaced[T](
        value: T,
        pattern: re.Pattern,
        new: str | Callable[[re.Match], str]
) -> tuple[T, bool]:
    """
    Return a value with the matches of a pattern replaced in its strings
    and those of its items (in place for lists and dictionaries), and
    whether any was.

    Parameters
    ----------
    value : Any
        The value.
    pattern : re.Pattern
        The pattern.
    new : str or Callable
        The replacement (see re.sub).

    Returns
    -------
    Any
        The value, replaced.
    bool
        Whether any match was replaced.
    """
    if isinstance(value, str):
        result = pattern.sub(new, value)
        return result, result != value
    found = False
    if isinstance(value, MutableMapping):
        for key in list(value):
            value[key], one = replaced(value[key], pattern, new)
            found |= one
    elif isinstance(value, list):
        for i, item in enumerate(value):
            value[i], one = replaced(item, pattern, new)
            found |= one
    return value, found


def renamed_params(
        params: MutableMapping[str, Any],
        path: list[str | int],
        renames: Mapping[str, str],
        what: str
) -> list[Change]:
    """
    Rename parameters of a params section by their names, in place, at
    once (so that renames do not chain): the keys of its properties and
    modes (e.g. a, a[1:]), and the names in its expressions; the
    function of its transforms is code, which the changes say to rename
    by hand. The changes of the expressions say whose parameters were
    renamed (what, e.g. 'halos').

    Parameters
    ----------
    params : MutableMapping
        The params section.
    path : list
        Its path in the configuration, for the changes.
    renames : Mapping of str to str
        The new name of each parameter.
    what : str
        Whose parameters they are, for the changes.

    Returns
    -------
    list of Change
        The changes.
    """
    changes = []
    for option in ('properties', 'modes'):
        mapping = params.get(option)
        if not isinstance(mapping, MutableMapping):
            continue
        for key in list(mapping):
            name = key.split('[')[0]
            if name in renames:
                new = renames[name] + key[len(name):]
                rename(mapping, key, new)
                changes.append(Change(path + [option], f"{key} -> {new}"))
    if 'transforms' in params:
        changes.append(Change(path + ['transforms'], (
            f"by hand: rename {', '.join(renames)} in the transforms "
            f"function")))
    pattern = re.compile(
        rf'(?<![\w.])({"|".join(re.escape(o) for o in renames)})(?!\w)')
    for key in [k for k in EXPRESSIONS if k in params]:
        params[key], found = replaced(
            params[key], pattern, lambda m: renames[m.group(1)])
        if found:
            changes.append(Change(path + [key], (
                f"the parameters of {what} renamed in its expressions")))
    return changes
