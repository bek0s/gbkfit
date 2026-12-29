"""
The text files that the server writes (e.g. notes and pieces): each at
once, so that readers see the old text or the whole new one, and several
together, all or none; and the options of those of YAML, to look at
them.
"""

import contextlib
import functools
import os
import shutil
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any

import ruamel.yaml

from gbkfit.utils.pathutils import write_atomic


__all__ = [
    'all_or_none',
    'copy_text',
    'options_of',
    'read_yaml_quietly',
    'write_text'
]


# How many texts of pieces are kept as options: the latest used, enough
# for a project of a thousand fits
_TEXTS = 8192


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


@contextlib.contextmanager
def all_or_none(files: Iterable[Path]) -> Generator[None]:
    """
    In the block, change several files (those given, which may not be
    there yet): if one fails, all are as they were.
    """
    before = {
        file: file.read_bytes() if file.is_file() else None
        for file in files}
    try:
        yield
    except BaseException:
        for file, data in before.items():
            now = file.read_bytes() if file.is_file() else None
            if data is None:
                file.unlink(missing_ok=True)
            elif data != now:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        raise


def read_yaml_quietly(path: Path) -> Any:
    """
    Return the options of a file of YAML (or JSON, which YAML reads),
    to read only (see options_of); none if it cannot be read.
    """
    try:
        return options_of(path.read_text(encoding='utf-8'))
    except (OSError, ruamel.yaml.YAMLError):
        return None


@functools.lru_cache(_TEXTS)
def options_of(text: str) -> Any:
    """
    Return the options of a text of YAML, kept, and so never to be
    changed: many pieces of a project are alike (e.g. the galaxies of a
    survey), and each text is read once.

    Raises
    ------
    YAMLError
        If it is not YAML.
    """
    return ruamel.yaml.YAML(typ='safe').load(text)
