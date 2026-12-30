"""The errors of the server (see gbkfit_server.errors)."""

import pytest

from gbkfit.config import config_path
from gbkfit_server.errors import (
    Exists,
    Invalid,
    Unavailable,
    input_errors,
    plain_message,
)


@pytest.mark.parametrize('message, plain', [
    ("[disk] unknown options: 'a'", "unknown options: 'a'"),
    ("params.properties.incl: out of range", "incl: out of range"),
    ("cannot be made: ValueError: no channels", "cannot be made: no channels"),
    ("galaxies[0] [disk]: missing", "galaxies[0] [disk]: missing")])
def test_messages_leave_without_what_the_command_shows(message, plain):
    assert plain_message(message) == plain


@pytest.mark.parametrize('error, type_', [
    (ValueError("rnodes must start at 0"), Invalid),
    (MemoryError("no memory"), Unavailable),
    (PermissionError(13, "Permission denied"), Unavailable),
    (FileExistsError("there is one"), Exists)])
def test_the_errors_of_the_library_are_those_of_the_request(error, type_):
    with pytest.raises(type_), input_errors():
        raise error


def test_the_message_of_an_error_says_where_it_is():
    with pytest.raises(Invalid) as raised, input_errors(), \
            config_path('galaxies', 0):
        raise ValueError("rnodes must start at 0")
    assert str(raised.value) == "galaxies[0]: rnodes must start at 0"


def test_a_mistake_of_the_code_passes():
    with pytest.raises(TypeError), input_errors():
        raise TypeError
