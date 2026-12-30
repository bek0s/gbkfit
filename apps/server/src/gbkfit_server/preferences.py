"""
The preferences of the user, e.g. the theme of the Studio. They are in
the folder of GBKFIT of the user, so that they are the same for each
folder that is served and for each port. The storage of a browser would
be different for each port.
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
from gbkfit_server.files.text import write_text
from gbkfit_server.model import DeviceDriver, Model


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
    The preferences, by name. The server uses only `pictures`. Clients
    can keep any other preferences here, e.g. `theme`. A preference that
    is null or absent is not set.
    """
    model_config = ConfigDict(
        extra='allow', json_schema_serialization_defaults_required=False)
    pictures: DeviceDriver | None = None
    """
    The device that renders the pictures, which is the `driver` of one
    of `/devices`. If it is not set, the first graphics card is used, or
    the processor if there is no graphics card.
    """


class Preferences(Model):
    """The preferences of the user."""
    file: str
    """
    The path of the file of the preferences. It is the same for each
    folder that is served.
    """
    order: int
    """A number that grows each time the preferences change."""
    values: PreferenceValues


class PreferencesChanged(Model):
    """A client changed the preferences."""
    type: Literal['preferences'] = 'preferences'
    preferences: Preferences
    """All preferences after the change."""


def user_folder() -> Path:
    """
    Return the folder of GBKFIT of the user. This is $GBKFIT_HOME if it
    is set, or else ~/.gbkfit on every system, in the same way as
    ~/.jupyter and ~/.astropy.
    """
    return Path(os.environ.get('GBKFIT_HOME') or Path.home() / '.gbkfit')


class PreferencesFile:
    """
    The file of the preferences of the user, in JSON. The file is made
    when the first preference is set.

    Parameters
    ----------
    events : Publisher
        Where the changes are published (see PreferencesChanged).
    """

    def __init__(self, events: Publisher[PreferencesChanged]):
        self._events = events
        self._path = user_folder() / _FILE

    def read(self) -> Preferences:
        """
        Return the preferences. None of them is set if there is no file.

        Raises
        ------
        Invalid
            If the file is not valid, e.g. because it was edited by
            hand. The file is kept, so that the user can mend it.
        """
        # The order is taken before the file is read, so that a change
        # in the meantime has a higher one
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
        Change some preferences, publish an event, and return all
        preferences. This must be called in the event loop.

        Parameters
        ----------
        changes : PreferenceValues
            The preferences to set. A preference that is None is
            removed. The preferences that are not given stay as they
            are.

        Raises
        ------
        Invalid
            If this machine does not have the device of the pictures, or
            if the file is not valid (see read).
        """
        if changes.pictures is not None:
            await asyncio.to_thread(
                check_device, changes.pictures, ('pictures',))
        # Nothing is awaited from here on, so that no other change can
        # come in between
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
        """Return the preferences with the given values."""
        return Preferences(file=str(self._path), order=order, values=values)
