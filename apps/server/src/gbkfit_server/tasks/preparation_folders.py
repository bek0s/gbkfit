"""
The folders that preparations write in. Each preparation has its own
hidden folder in the folder `data` of its project, until its files are
kept. A file in it names the server that made it, because several
servers can run on the same workspace.
"""

import json
import shutil
from pathlib import Path

from gbkfit_server.files.text import write_text
from gbkfit_server.processes.identity import ProcessIdentity


__all__ = [
    'make_folder',
    'preparation_folder',
    'remove_folder',
    'remove_folders_left'
]


_PREFIX = '.prep-'

# The file that names the server of the folder
_SERVER = 'server.json'


def preparation_folder(project: str, id_: str) -> Path:
    """
    Return the folder of a preparation.

    Parameters
    ----------
    project : str
        The absolute path of the project.
    id_ : str
        The id of the preparation.
    """
    return Path(project, 'data', _PREFIX + id_)


def make_folder(folder: Path) -> None:
    """Make the folder of a preparation, as one of this server."""
    folder.mkdir(parents=True)
    write_text(
        folder / _SERVER, json.dumps(ProcessIdentity.own()._asdict()))


def remove_folder(folder: Path) -> None:
    """Remove the folder of a preparation, if it exists."""
    shutil.rmtree(folder, ignore_errors=True)


def remove_folders_left(project: str) -> None:
    """
    Remove the folders of preparations whose server has ended without
    removing them.

    Parameters
    ----------
    project : str
        The absolute path of the project.
    """
    for folder in Path(project, 'data').glob(f'{_PREFIX}*'):
        try:
            text = (folder / _SERVER).read_text(encoding='utf-8')
        except FileNotFoundError:
            # The folder was made just now, or by a version that did not
            # write the file
            continue
        if ProcessIdentity(**json.loads(text)).is_gone:
            remove_folder(folder)
