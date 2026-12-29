"""
The preferences of the user of the pages (e.g. the theme of the Studio),
in their folder of GBKFIT, the same whatever the folder served or the
port: unlike the storage of a browser, which is that of an address, and
so of a port.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from gbkfit_server.errors import Invalid
from gbkfit_server.model import Model, Options
from gbkfit_server.workspace.text_files import write_text


__all__ = [
    'Preferences',
    'PreferencesChanged',
    'PreferencesFile',
    'user_folder'
]


# The file of the preferences, in the folder of the user
_FILE = 'preferences.json'


class Preferences(Model):
    """The preferences of the user of the pages."""
    file: str
    """Where they are kept: the same for every folder served."""
    values: Options
    """By their name (e.g. 'theme')."""


class PreferencesChanged(Model):
    """The event of preferences set, by any client."""
    type: Literal['preferences'] = 'preferences'
    preferences: Preferences
    """All of them, as they are now."""


def user_folder() -> Path:
    """
    Return the folder of GBKFIT of the user: ~/.gbkfit on every system
    (as ~/.jupyter or ~/.astropy are; on Windows, in the folder of the
    user, %USERPROFILE%), or that of $GBKFIT_HOME.
    """
    return Path(os.environ.get('GBKFIT_HOME') or Path.home() / '.gbkfit')


class PreferencesFile:
    """
    The file of the preferences of the user, of JSON: it is made as the
    first is set.

    Parameters
    ----------
    folder : str or Path, optional
        The folder of the file; by default that of the user
        (see user_folder).

    """

    def __init__(self, folder: str | Path | None = None):
        self._path = Path(folder if folder is not None else user_folder()) \
            / _FILE

    def read(self) -> Preferences:
        """
        Return the preferences: none if the file is not there.

        Raises
        ------
        Invalid
            If the file is not an object of JSON (e.g. edited by hand):
            it is kept, for the user to mend or delete.
        """
        try:
            text = self._path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return self._of({})
        try:
            values = json.loads(text)
        except json.JSONDecodeError as e:
            raise Invalid(
                f"the preferences in {self._path} are not valid JSON ({e}); "
                f"mend or delete the file") from None
        if not isinstance(values, dict):
            raise Invalid(
                f"the preferences in {self._path} are not an object of JSON; "
                f"mend or delete the file")
        return self._of(values)

    def update(self, changes: Mapping[str, Any]) -> Preferences:
        """
        Set preferences (a value of None removes its name), keeping the
        others; return them all.
        """
        values = dict(self.read().values)
        for name, value in changes.items():
            if value is None:
                values.pop(name, None)
            else:
                values[name] = value
        write_text(
            self._path,
            json.dumps(values, indent=2, ensure_ascii=False) + '\n')
        return self._of(values)

    def _of(self, values: Options) -> Preferences:
        """Return the preferences of some values, in the file."""
        return Preferences(file=str(self._path), values=values)
