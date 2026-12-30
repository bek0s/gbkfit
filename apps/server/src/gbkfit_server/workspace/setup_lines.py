"""
The lines and bands that the setups of a project define. The pieces of
the project can use them by name.
"""

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import gbkfit.project
from gbkfit.model import LineCatalogue
from gbkfit_server.files.states import FileState, file_state
from gbkfit_server.files.text import read_yaml_quietly


__all__ = [
    'setup_lines'
]


# The number of setups that are kept in memory, enough for a project
# with a thousand fits
_SETUPS = 8192


class _Declared(NamedTuple):
    """The sections 'lines' and 'bands' of a setup."""
    lines: Mapping[str, str]
    bands: Mapping[str, str]


def setup_lines(project: gbkfit.project.Project) -> LineCatalogue:
    """
    Return the lines and bands that the pieces of a project can name:
    those of GBKFIT and those of the setups. A setup that cannot be
    read, or whose lines are not valid, adds none. If two setups define
    the same name, the first setup counts.
    """
    lines: dict[str, str] = {}
    bands: dict[str, str] = {}
    for name in reversed(project.names('setups')):
        try:
            file = Path(project.piece_file('setups', name))
        except ValueError:
            continue
        declared = _declared_in(file, file_state(file))
        lines |= declared.lines
        bands |= declared.bands
    return _catalogue(tuple(lines.items()), tuple(bands.items()))


@functools.lru_cache(16)
def _catalogue(
        lines: tuple[tuple[str, str], ...], bands: tuple[tuple[str, str], ...]
) -> LineCatalogue:
    """
    Return a catalogue with the given lines and bands. It is kept in
    memory.
    """
    return LineCatalogue(dict(lines), dict(bands))


@functools.lru_cache(_SETUPS)
def _declared_in(file: Path, _state: FileState) -> _Declared:
    """
    Return the lines and bands of a setup file. They are kept in memory
    until the state of the file changes.
    """
    options = read_yaml_quietly(file)
    if isinstance(options, dict):
        lines, bands = options.get('lines') or {}, options.get('bands') or {}
        try:
            if lines or bands:
                LineCatalogue(lines, bands)
            return _Declared(lines, bands)
        except (ValueError, TypeError, AttributeError):
            pass
    return _Declared({}, {})
