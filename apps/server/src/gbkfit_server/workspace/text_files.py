"""
The text files that the server writes (e.g. notes and pieces): each at
once, so that readers see the old text or the whole new one; and the
options of those of YAML, to look at them.
"""

import functools
import os
import shutil
from pathlib import Path
from typing import Any

import ruamel.yaml

from gbkfit.utils.pathutils import write_atomic


__all__ = [
    'copy_text',
    'read_yaml_quietly',
    'write_text'
]


# How many texts of pieces are kept as options: the latest used
_TEXTS = 1024


def write_text(path: str | os.PathLike, text: str) -> None:
    """Write a text file, in UTF-8, and its folders."""
    def write(name: str) -> None:
        Path(name).write_text(text, encoding='utf-8')

    write_atomic(os.fspath(path), write)


def copy_text(source: str | os.PathLike, target: str | os.PathLike) -> None:
    """Copy a text file, its bytes as they are."""
    def copy(name: str) -> None:
        shutil.copyfile(source, name)

    write_atomic(os.fspath(target), copy)


def read_yaml_quietly(path: Path) -> Any:
    """
    Return the options of a file of YAML (or JSON, which YAML reads),
    to read only (see _options_of); none if it cannot be read.
    """
    try:
        return _options_of(path.read_text(encoding='utf-8'))
    except (OSError, ruamel.yaml.YAMLError):
        return None


@functools.lru_cache(_TEXTS)
def _options_of(text: str) -> Any:
    """
    Return the options of a text of YAML, kept, and so never to be
    changed: a project is read at each event of its runs, and the texts
    of its pieces take most of that time.
    """
    return ruamel.yaml.YAML(typ='safe').load(text)
