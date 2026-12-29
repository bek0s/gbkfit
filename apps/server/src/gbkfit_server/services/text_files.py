"""
The text files that the server writes (e.g. notes and pieces): each at
once, so that readers see the old text or the whole new one.
"""

import os
import shutil
from pathlib import Path

from gbkfit.utils.pathutils import write_atomic


__all__ = [
    'copy_text',
    'write_text'
]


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
