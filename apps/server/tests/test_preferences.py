"""The preferences of the user, in their file."""

import asyncio

import pytest

from gbkfit_server.describe import devices
from gbkfit_server.errors import Invalid
from gbkfit_server.events import Events
from gbkfit_server.model import CardDriver
from gbkfit_server.preferences import (
    PreferencesFile,
    PreferenceValues,
    user_folder,
)


def preferences():
    """The file of the preferences."""
    return PreferencesFile(Events())


def values():
    """The preferences that are kept, without those that are not set."""
    return preferences().read().values.model_dump(exclude_none=True)


def update(**changes):
    """Set preferences, and return those that are kept."""
    asyncio.run(preferences().update(PreferenceValues(**changes)))
    return values()


def test_preferences_are_kept_in_the_folder_of_the_user(user_home):
    assert user_folder() == user_home
    assert preferences().read().file == str(user_home / 'preferences.json')
    # None until one is set; the folder is made then
    assert values() == {} and not user_home.exists()
    assert update(theme='clay', scheme='dark') \
        == dict(theme='clay', scheme='dark')
    # Others are kept; null removes one
    assert update(theme='glacier', scheme=None) == dict(theme='glacier')
    assert sorted(path.name for path in user_home.iterdir()) \
        == ['preferences.json']


@pytest.mark.parametrize('text', [
    '{"theme": ', '["clay"]', '{"pictures": {"type": "tpu"}}'])
def test_preferences_mended_by_hand_are_kept_until_valid(user_home, text):
    user_home.mkdir()
    (user_home / 'preferences.json').write_text(text)
    with pytest.raises(Invalid, match='mend or delete'):
        update(theme='clay')
    assert (user_home / 'preferences.json').read_text() == text


def test_the_device_of_the_pictures_is_one_of_the_machine(
        user_home, monkeypatch):
    # As it has been stored since it can be chosen: also one of another
    # machine of the user, which stays while others are set
    user_home.mkdir()
    (user_home / 'preferences.json').write_text(
        '{"pictures": {"type": "cuda", "device": 1}}')
    monkeypatch.setattr(devices, 'find_cards', list)
    kept = dict(pictures=dict(type='cuda', device=1))
    assert update(theme='clay') == kept | dict(theme='clay')
    with pytest.raises(Invalid) as refused:
        update(pictures=kept['pictures'])
    [problem] = refused.value.problems
    assert problem.path == ('pictures', 'device')
    host = dict(pictures=dict(type='host'))
    assert update(**host) == host | dict(theme='clay')
    monkeypatch.setattr(devices, 'find_cards', lambda: [devices.Device(
        name='A card', memory=None,
        driver=CardDriver(type='cuda', device=0))])
    card = dict(pictures=dict(type='cuda', device=0))
    assert update(**card) == card | dict(theme='clay')
    assert update(pictures=None) == dict(theme='clay')
