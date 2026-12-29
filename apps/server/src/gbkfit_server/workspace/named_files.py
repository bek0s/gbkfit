"""
The files that the options of a project name (e.g. those of its data),
wherever they are in them.
"""

import dataclasses
import os
from collections.abc import Iterator, Mapping
from typing import Any

from gbkfit.config import paths_relative_to, resolve_path
from gbkfit.setup import setup_leaves
from gbkfit_server.model import OptionPath


__all__ = [
    'NamedFile',
    'named_files',
    'named_path',
    'rename_file'
]


@dataclasses.dataclass(frozen=True)
class NamedFile:
    """
    A file, or a folder, that an option names.

    Attributes
    ----------
    option : OptionPath
        The path of the option (e.g. ('datasets', 0, 'data')).
    given : str
        As the option gives it.
    path : str
        Its path, absolute.
    """
    option: OptionPath
    given: str
    path: str


def named_files(
        config: Mapping[str, Any], root: str
) -> Iterator[NamedFile]:
    """
    Yield the files that the options of a configuration name, those of
    its sections as in a setup, with the pieces of its project in place.

    Parameters
    ----------
    config : Mapping
        The configuration.
    root : str
        The folder that its paths are relative to.
    """
    for leaf in setup_leaves(config):
        if leaf.kind == 'file':
            yield NamedFile(
                leaf.path, leaf.value, named_path(leaf.value, root))


def named_path(given: str, root: str) -> str:
    """
    Return the absolute path of a file that an option gives, relative to
    a folder.
    """
    with paths_relative_to(root):
        return os.path.abspath(resolve_path(given))


def rename_file(config: Any, file: NamedFile, name: str) -> None:
    """Give a file that a configuration names another name in it."""
    *parents, last = file.option
    for key in parents:
        config = config[key]
    config[last] = name
