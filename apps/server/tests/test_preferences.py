"""The preferences of the user, in their file."""

import pytest

from gbkfit_server.errors import Invalid
from gbkfit_server.preferences import PreferencesFile, user_folder


def test_preferences_are_kept_in_the_folder_of_the_user(user_home):
    preferences = PreferencesFile()
    assert user_folder() == user_home
    assert preferences.read().file == str(user_home / 'preferences.json')
    # None until one is set; the folder is made then
    assert preferences.read().values == {} and not user_home.exists()
    assert preferences.update(dict(theme='clay', scheme='dark')).values \
        == dict(theme='clay', scheme='dark')
    # Others are kept; null removes one
    assert preferences.update(dict(theme='glacier', scheme=None)).values \
        == dict(theme='glacier')
    assert PreferencesFile().read().values == dict(theme='glacier')
    assert sorted(path.name for path in user_home.iterdir()) \
        == ['preferences.json']


@pytest.mark.parametrize('text', ['{"theme": ', '["clay"]'])
def test_preferences_mended_by_hand_are_kept_until_valid(user_home, text):
    user_home.mkdir()
    (user_home / 'preferences.json').write_text(text)
    with pytest.raises(Invalid, match='mend or delete'):
        PreferencesFile().update(dict(theme='clay'))
    assert (user_home / 'preferences.json').read_text() == text
