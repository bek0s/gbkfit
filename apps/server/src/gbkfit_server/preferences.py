"""
The preferences of the user of the pages (e.g. the theme of the Studio),
in their folder of GBKFIT, the same whatever the folder served or the
port: unlike the storage of a browser, which is that of an address, and
so of a port.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, ValidationError

from gbkfit_server.describe.devices import check_device
from gbkfit_server.errors import Invalid
from gbkfit_server.events import Publisher
from gbkfit_server.model import DeviceDriver, Model
from gbkfit_server.workspace.text_files import write_text


__all__ = [
    'PreferenceValues',
    'Preferences',
    'PreferencesChanged',
    'PreferencesFile',
    'user_folder'
]


# The file of the preferences, in the folder of the user
_FILE = 'preferences.json'


class PreferenceValues(Model):
    """
    Preferences by their names: what the server itself goes by, and any
    that its clients keep for themselves (e.g. `theme`). One that is
    null or not there is not set.
    """
    model_config = ConfigDict(
        extra='allow', json_schema_serialization_defaults_required=False)
    pictures: DeviceDriver | None = None
    """
    What renders the pictures: the `driver` of one of `/devices`; not
    set: the first graphics card, or without one the processor.
    """


class Preferences(Model):
    """The preferences of the user of the pages."""
    file: str
    """Where they are kept: the same for every folder served."""
    order: int
    """Raised as they change."""
    values: PreferenceValues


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
    events : Publisher
        Where the clients are told of those that are set.
    """

    def __init__(self, events: Publisher[PreferencesChanged]):
        self._events = events
        self._path = user_folder() / _FILE

    def read(self) -> Preferences:
        """
        Return the preferences: none if the file is not there.

        Raises
        ------
        Invalid
            If the file is not one of preferences (e.g. edited by hand):
            it is kept, for the user to mend or delete.
        """
        # Before the file is read: what is set meanwhile has a higher
        order = self._events.order
        try:
            text = self._path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return self._of(PreferenceValues(), order)
        try:
            return self._of(PreferenceValues.model_validate_json(text), order)
        except ValidationError as e:
            problems = '; '.join(
                ': '.join(map(str, (*each['loc'], each['msg'])))
                for each in e.errors())
            raise Invalid(
                f"the preferences in {self._path} are not valid "
                f"({problems}); mend or delete the file") from None

    async def update(self, changes: PreferenceValues) -> Preferences:
        """
        Set the preferences that are given (None: remove it), keeping
        the others; tell the clients, and return them all. It is called
        in the event loop.

        Raises
        ------
        Invalid
            If the device of the pictures is not one of this machine, or
            the file is not one of preferences (see read).
        """
        if changes.pictures is not None:
            await asyncio.to_thread(
                check_device, changes.pictures, ('pictures',))
        # Nothing is awaited from here on: no other change comes between
        values = self.read().values.model_dump() \
            | changes.model_dump(exclude_unset=True)
        values = {
            name: value for name, value in values.items()
            if value is not None}
        write_text(
            self._path,
            json.dumps(values, indent=2, ensure_ascii=False) + '\n')
        preferences = self._of(
            PreferenceValues(**values), self._events.count())
        self._events.publish(PreferencesChanged(preferences=preferences))
        return preferences

    def _of(self, values: PreferenceValues, order: int) -> Preferences:
        """Return the preferences of some values, in the file."""
        return Preferences(file=str(self._path), order=order, values=values)
