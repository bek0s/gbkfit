"""
The files that the options of a project name, e.g. the data files of a
dataset.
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
    A file or a folder that an option names.

    Attributes
    ----------
    option : OptionPath
        The path of the option, e.g. ('datasets', 0, 'data').
    given : str
        The value of the option.
    path : str
        The absolute path of the file.
    """
    option: OptionPath
    given: str
    path: str


def named_files(
        config: Mapping[str, Any], root: str
) -> Iterator[NamedFile]:
    """
    Yield the files that a configuration names.

    Parameters
    ----------
    config : Mapping
        The configuration, with the sections of a setup. The options of
        the pieces must be in place of their names.
    root : str
        The folder that the paths in the configuration are relative to.
    """
    for leaf in setup_leaves(config):
        if leaf.kind == 'file':
            yield NamedFile(
                leaf.path, leaf.value, named_path(leaf.value, root))


def named_path(given: str, root: str) -> str:
    """
    Return the absolute path of a file from the value of an option,
    which can be relative to a folder.
    """
    with paths_relative_to(root):
        return os.path.abspath(resolve_path(given))


def rename_file(config: Any, file: NamedFile, name: str) -> None:
    """Change the name of a file in a configuration."""
    *parents, last = file.option
    for key in parents:
        config = config[key]
    config[last] = name
