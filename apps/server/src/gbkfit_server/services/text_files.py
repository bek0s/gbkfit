"""
The text files that the server writes (e.g. notes and pieces).
"""

import os
from pathlib import Path

from gbkfit.utils.pathutils import write_atomic


__all__ = [
    'write_text'
]


def write_text(path: str | os.PathLike, text: str) -> None:
    """
    Write a text file, in UTF-8, and its folders: atomically, so that
    readers see the old text or the whole new one.
    """
    write_atomic(
        os.fspath(path),
        lambda name: Path(name).write_text(text, encoding='utf-8'))
