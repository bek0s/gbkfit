"""Names for the copies of files, and for files being written."""

import itertools
import uuid
from collections.abc import Iterator
from pathlib import Path


__all__ = [
    'alternatives',
    'temporary_beside'
]


def alternatives(name: str) -> Iterator[str]:
    """
    Yield a name, then numbered (e.g. disk_copy, disk_copy_2, ...).
    """
    yield name
    for number in itertools.count(2):
        yield f'{name}_{number}'


def temporary_beside(path: Path) -> Path:
    """
    Return a temporary file beside a file, which is written first and
    then replaces it, so that readers see the old file or the whole new
    one.
    """
    return path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
