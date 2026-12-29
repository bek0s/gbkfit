"""
The folders of the preparations: each writes in one of its own, hidden,
in the data of its project, until its files are kept. It says which
server it is of: several can run on one folder of projects.
"""

import json
import shutil
from pathlib import Path

from gbkfit_server.processes.identity import ProcessIdentity
from gbkfit_server.workspace.text_files import write_text


__all__ = [
    'make_folder',
    'preparation_folder',
    'remove_folder',
    'remove_folders_left'
]


_PREFIX = '.prep-'

# The file of a folder that says which server it is of
_SERVER = 'server.json'


def preparation_folder(project: str, id_: str) -> Path:
    """
    Return the folder of a preparation, by its id, of a project (its
    folder; absolute).
    """
    return Path(project, 'data', _PREFIX + id_)


def make_folder(folder: Path) -> None:
    """Make the folder of a preparation of this server."""
    folder.mkdir(parents=True)
    write_text(
        folder / _SERVER, json.dumps(ProcessIdentity.own()._asdict()))


def remove_folder(folder: Path) -> None:
    """Remove the folder of a preparation, if it is there."""
    shutil.rmtree(folder, ignore_errors=True)


def remove_folders_left(project: str) -> None:
    """
    Remove the folders of a project (its folder; absolute) that servers
    have left which did not close.
    """
    for folder in Path(project, 'data').glob(f'{_PREFIX}*'):
        try:
            text = (folder / _SERVER).read_text(encoding='utf-8')
        except FileNotFoundError:
            # Just made, or of a version that did not say it
            continue
        if ProcessIdentity(**json.loads(text)).is_gone:
            remove_folder(folder)
