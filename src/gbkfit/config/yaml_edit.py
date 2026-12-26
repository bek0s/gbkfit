"""
Edits of the YAML text of configurations: of a file written by hand,
only what changes is written, and the rest stays as it is (see
updated_yaml).
"""

import dataclasses
import difflib
import json
import textwrap
from collections.abc import Iterator, Mapping
from typing import Any

import ruamel.yaml
from ruamel.yaml import events
from ruamel.yaml.comments import CommentedSeq

from .plain import plain_values
from .text import config_text, dump_styled, styled


__all__ = ['updated_yaml']


def updated_yaml(text: str, value: Mapping[str, Any]) -> str:
    """
    Return the YAML text of a configuration with its values updated:
    what changes, however deep, is written in the style of config_text,
    and the rest of the text (its comments, its layout, and the values
    that stay, as they are written) is as it was.

    New options come after the others of their section. The items of a
    list that stay keep their text wherever they move to. A value with
    an anchor that changes is written without it, and the aliases of it
    as the values they had.

    Parameters
    ----------
    text : str
        The YAML text (e.g. of a file written by hand).
    value : Mapping
        The configuration (see plain_values).

    Returns
    -------
    str
        The text: that of config_text, if the old one has no options.

    Raises
    ------
    YAMLError
        If the text is not YAML.
    """
    value = plain_values(value)
    old = _load(text)
    if isinstance(old, dict) and old:
        root = _Reader(text).root()
        updated = _Editor(text).updated(root, old, value, False)
        if updated is not None:
            updated = text[:root.start] + updated + text[root.end:]
            # Of YAML that the edits do not know (e.g. complex keys)
            if _same(_load(updated), value):
                return updated
    return config_text(value)


def _load(text: str) -> Any:
    """Return the plain values of a YAML text."""
    return ruamel.yaml.YAML(typ='safe').load(text)


@dataclasses.dataclass
class _Node:
    """
    A node of a YAML text: where it is in it, its entries, if it is a
    dictionary or a list, and its anchor, if it has one, or that of the
    node it is an alias of. A node in block style ends with the line of
    its last entry, with the comment there.
    """
    start: int
    end: int
    kind: str = 'scalar'
    flow: bool = True
    entries: list['_Entry'] = dataclasses.field(default_factory=list)
    anchor: str | None = None
    alias: str | None = None


@dataclasses.dataclass
class _Entry:
    """
    An entry of a dictionary or a list: where it starts (its key, or the
    dash of a list in block style), and its value.
    """
    start: int
    key: str | None
    value: _Node


class _Reader:
    """The nodes of a YAML text, from the events of its parser."""

    def __init__(self, text: str):
        self._text = text
        self._events: Iterator[Any] = iter(
            ruamel.yaml.YAML(typ='rt').parse(text))

    def root(self) -> _Node:
        """Return the node of its document."""
        # After the starts of the stream and of the document
        _, _, event = (next(self._events) for _ in range(3))
        return self._node(event)

    def _node(self, event: Any) -> _Node:
        """Return the node that an event starts."""
        start = event.start_mark.index
        if isinstance(event, events.AliasEvent):
            return _Node(start, event.end_mark.index, alias=event.anchor)
        if isinstance(event, events.ScalarEvent):
            # That of a block scalar ends where the next node starts
            end = event.end_mark.index
            end = start + len(self._text[start:end].rstrip())
            return _Node(start, end, anchor=event.anchor)
        mapping = isinstance(event, events.MappingStartEvent)
        node = _Node(
            start, start, 'mapping' if mapping else 'list',
            bool(event.flow_style), anchor=event.anchor)
        last = events.MappingEndEvent if mapping else events.SequenceEndEvent
        while not isinstance(event := next(self._events), last):
            key = None
            if mapping:
                key, at = event.value, event.start_mark.index
                event = next(self._events)
            value = self._node(event)
            if not mapping:
                at = value.start if node.flow \
                    else self._text.rindex('-', 0, value.start)
            node.entries.append(_Entry(at, key, value))
        if node.flow:
            node.end = event.end_mark.index
        else:
            node.end = _end_of_line(self._text, node.entries[-1].value.end)
        return node


class _Editor:
    """The updates of the nodes of a YAML text, in their order in it."""

    def __init__(self, text: str):
        self._text = text
        # The anchors whose nodes keep their text
        self._anchors: set[str] = set()

    def updated(
            self, node: _Node, old: Any, new: Any, flow: bool
    ) -> str | None:
        """
        Return the text of a node with a new value in place of its old
        one, inside a node in flow style or not; None if the new value
        takes lines of its own, which its entry must be written anew
        for.
        """
        same = _same(old, new)
        if same and node.anchor is not None:
            self._anchors.add(node.anchor)
        merges = any(entry.key == '<<' for entry in node.entries)
        if same and (node.alias in self._anchors if node.alias is not None
                     else merges or not node.entries):
            return self._text[node.start:node.end]
        if new and node.entries and not merges \
                and isinstance(new, dict if node.kind == 'mapping' else list) \
                and (same or node.anchor is None):
            return self._joined(node, self._entries(node, old, new, flow))
        if flow or node.flow and '\n' not in _block([new]):
            return _inline(new)
        return None

    def _entries(
            self, node: _Node, old: Any, new: Any, flow: bool
    ) -> list[tuple[int | None, str]]:
        """
        Return the entries of a node with a new value: the index of each
        among its old ones (None for a new one), and its text.
        """
        flow = flow or node.flow
        if isinstance(new, dict):
            places = [(i, key) for i, key in enumerate(old) if key in new]
            places += [(None, key) for key in new if key not in old]
        else:
            places = _matches(old, new)
        entries = []
        for i, key in places:
            text = None
            if i is not None:
                entry = node.entries[i]
                text = self.updated(
                    entry.value, old[key if isinstance(new, dict) else i],
                    new[key], flow)
            if text is not None:
                lead = self._text[entry.start:entry.value.start]
                # Of a value left empty (e.g. 'sigma:')
                gap = ' ' if text and lead.endswith((':', '-')) else ''
                text = lead + gap + text
            else:
                whole = {key: new[key]} if isinstance(new, dict) \
                    else [new[key]]
                text = _inline(whole)[1:-1] if flow else textwrap.indent(
                    _block(whole), self._margin(node)).lstrip(' ')
            entries.append((i, text))
        return entries

    def _margin(self, node: _Node) -> str:
        """Return the margin of the entries of a node in block style."""
        return ' ' * (
            node.start - self._text.rfind('\n', 0, node.start) - 1)

    def _joined(
            self, node: _Node, entries: list[tuple[int | None, str]]
    ) -> str:
        """
        Return the text of a node of its new entries. In flow style,
        with what is between the old ones, if they are the same. In
        block style, each old one with the lines before it (e.g.
        comments) and the comment after it, on its line.
        """
        text, old = self._text, node.entries
        if not node.flow:
            blocks = []
            for i, new in entries:
                before, after = self._margin(node), ''
                if i is not None:
                    end = old[i].value.end
                    after = text[end:_end_of_line(text, end)]
                if i:
                    last = _end_of_line(text, old[i - 1].value.end)
                    before = text[last + 1:old[i].start]
                blocks.append(before + new + after)
            return '\n'.join(blocks).lstrip()
        if [i for i, _ in entries] != list(range(len(old))):
            return ''.join((
                text[node.start], ', '.join(new for _, new in entries),
                text[node.end - 1]))
        joined, at = '', node.start
        for entry, (_, new) in zip(old, entries):
            joined += text[at:entry.start] + new
            at = entry.value.end
        return joined + text[at:node.end]


def _matches(old: list[Any], new: list[Any]) -> list[tuple[int | None, int]]:
    """
    Return, for each item of a new list, the index of the item of the
    old one that it is, or that it changes (None for one that is new),
    and its own.
    """
    matches: list[tuple[int | None, int]] = []
    for _, i0, i1, j0, j1 in difflib.SequenceMatcher(
            None, [_key(x) for x in old], [_key(x) for x in new],
            False).get_opcodes():
        matches += [
            (i0 + k if i0 + k < i1 else None, j0 + k)
            for k in range(j1 - j0)]
    return matches


def _end_of_line(text: str, index: int) -> int:
    """Return where the line of an index of a text ends."""
    end = text.find('\n', index)
    return len(text) if end < 0 else end


def _block(value: Any) -> str:
    """Return the text of options or items, as that of config_text."""
    return dump_styled(styled(value, top=True)).rstrip('\n')


def _inline(value: Any) -> str:
    """Return the text of a value on one line, in flow style."""
    whole = isinstance(value, dict | list)
    node = styled(value) if whole else CommentedSeq([value])
    node.fa.set_flow_style()
    text = dump_styled(node).strip()
    return text if whole else text[1:-1]


def _same(one: Any, other: Any) -> bool:
    """Return whether two plain values are the same (see _key)."""
    return _key(one) == _key(other)


def _key(value: Any) -> str:
    """
    Return a text of a plain value that is that of the same values:
    numbers whatever their type (2 and 2.0), and options in any order.
    """
    def simple(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): simple(v) for key, v in item.items()}
        if isinstance(item, list):
            return [simple(v) for v in item]
        if isinstance(item, float) and item.is_integer():
            return int(item)
        return item
    return json.dumps(simple(value), sort_keys=True, default=repr)
