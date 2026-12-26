"""
The text of configurations, as GBKFIT writes them: new text in one
style (see config_text), and files rewritten in place with their
comments and layout (see config_yaml, and updated_yaml, which changes
only what differs).
"""

import io
import json
from typing import Any, Literal, TypeAlias

import ruamel.yaml
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from .plain import plain_values


__all__ = [
    'TextFormat',
    'config_text',
    'config_yaml'
]


# The formats of the text of configurations
TextFormat: TypeAlias = Literal['yaml', 'json']


class _Representer(ruamel.yaml.representer.RoundTripRepresenter):
    """
    The representer of round trips, which writes null as null, and an
    object in several places in each (with an anchor only if read with
    one).
    """

    def ignore_aliases(self, data: Any) -> bool:
        # The anchors that ruamel makes for an object in several places
        # would join them: in round trips, an edit of one would edit all
        anchor = getattr(data, 'anchor', None)
        return anchor is None or anchor.value is None


_Representer.add_representer(
    type(None),
    lambda representer, _: representer.represent_scalar(
        'tag:yaml.org,2002:null', 'null'))


def config_yaml() -> ruamel.yaml.YAML:
    """
    Return a new YAML of round trips of configurations: what it reads
    keeps its comments, quotes, layout and anchors when written back;
    null is written as null; an object in several places is written in
    each; and lines are not broken (ruamel would break a long flow
    collection off its key).

    Returns
    -------
    YAML
        The YAML.
    """
    yaml = ruamel.yaml.YAML()
    yaml.Representer = _Representer
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def config_text(value: Any, format: TextFormat = 'yaml') -> str:
    """
    Return the text of a configuration (or of any plain values; see
    plain_values): YAML in block style, with the lists and dictionaries
    of plain values below the top on one line (e.g. psf: {type: gauss,
    sigma: 1.5}), or JSON indented by two spaces.

    YAML is YAML 1.2. In JSON, NaN and infinities are written as
    Python's json writes them (NaN, Infinity), which it reads back,
    though RFC 8259 has no such values.

    Parameters
    ----------
    value : Any
        The configuration.
    format : {'yaml', 'json'}, optional
        The format of the text.

    Returns
    -------
    str
        The text.
    """
    value = plain_values(value)
    if format == 'json':
        return json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    return dump_styled(styled(value, top=True))


def dump_styled(node: Any) -> str:
    """Return the YAML text of a node of a round trip (see styled)."""
    stream = io.StringIO()
    config_yaml().dump(node, stream)
    return stream.getvalue()


def styled(value: Any, top: bool = False) -> Any:
    """
    Return plain values as the collections of round trips, in the style
    of config_text: those below the top of plain values only in flow
    style, the others in block style.
    """
    if isinstance(value, dict):
        items = list(value.values())
        node = CommentedMap((k, styled(v)) for k, v in value.items())
    elif isinstance(value, list):
        items = value
        node = CommentedSeq(styled(v) for v in value)
    else:
        return value
    if top or any(isinstance(v, (dict, list)) for v in items):
        node.fa.set_block_style()
    else:
        node.fa.set_flow_style()
    return node
