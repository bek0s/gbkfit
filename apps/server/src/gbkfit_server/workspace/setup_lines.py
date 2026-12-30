"""
The lines and bands that the setups of projects declare, which the
pieces of these may name.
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
    'SetupLines'
]


class _Declared(NamedTuple):
    """
    What a setup declares, its sections 'lines' and 'bands', and the
    state of its file as it was read.
    """
    state: FileState
    lines: Mapping[str, str]
    bands: Mapping[str, str]


class SetupLines:
    """
    The lines and bands that the setups of projects declare, each file
    read once: again only if it was written since.
    """

    def __init__(self) -> None:
        # Of each project (its folder), by the files of its setups
        self._declared: dict[str, dict[Path, _Declared]] = {}

    def of(self, project: gbkfit.project.Project) -> LineCatalogue:
        """
        Return the lines and bands that the pieces of a project may
        name: those of GBKFIT, and those of its setups. A setup that
        cannot be read, or whose lines are not valid, adds none (its own
        problems say why); a name declared twice is that of the first
        setup.
        """
        before = self._declared.get(project.path, {})
        declared = {}
        for name in project.names('setups'):
            try:
                file = Path(project.piece_file('setups', name))
            except ValueError:
                continue
            state = file_state(file)
            known = before.get(file)
            declared[file] = known if known and known.state == state \
                else _declared_in(file, state)
        self._declared[project.path] = declared
        lines: dict[str, str] = {}
        bands: dict[str, str] = {}
        for setup in reversed(declared.values()):
            lines |= setup.lines
            bands |= setup.bands
        return _catalogue(tuple(lines.items()), tuple(bands.items()))


@functools.lru_cache(16)
def _catalogue(
        lines: tuple[tuple[str, str], ...], bands: tuple[tuple[str, str], ...]
) -> LineCatalogue:
    """Return the catalogue of the lines and bands of a user, kept."""
    return LineCatalogue(dict(lines), dict(bands))


def _declared_in(file: Path, state: FileState) -> _Declared:
    """Return what the file of a setup, of a state, declares."""
    options = read_yaml_quietly(file)
    if isinstance(options, dict):
        lines, bands = options.get('lines') or {}, options.get('bands') or {}
        try:
            if lines or bands:
                LineCatalogue(lines, bands)
            return _Declared(state, lines, bands)
        except (ValueError, TypeError, AttributeError):
            pass
    return _Declared(state, {}, {})
