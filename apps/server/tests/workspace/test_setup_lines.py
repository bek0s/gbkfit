"""The lines that the setups of a project declare."""

import os

import pytest

import gbkfit.project
import gbkfit_server.workspace.setup_lines
from gbkfit_server.workspace.setup_lines import setup_lines


@pytest.fixture
def setups(tmp_path):
    """The folder of the setups of a new project. It is empty."""
    gbkfit.project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study' / 'setups'
    folder.mkdir(exist_ok=True)
    return folder


def _rest(setups, name):
    """
    Return the rest wavelength of a line (Angstrom); None if no setup
    declares the line.
    """
    catalogue = setup_lines(gbkfit.project.open(str(setups.parent)))
    try:
        return round(catalogue.line(name).rest().to_value('Angstrom'))
    except ValueError:
        return None


def test_the_first_setup_wins_and_a_bad_one_declares_none(setups):
    (setups / 'a.yaml').write_text("lines: {mine: 5000 Angstrom}\n")
    (setups / 'b.yaml').write_text(
        "lines: {mine: 6000 Angstrom, other: 7000 Angstrom}\n")
    (setups / 'c.yaml').write_text("lines: {third: nothing}\n")
    (setups / 'd.yaml').write_text("lines: [\n")
    assert _rest(setups, 'mine') == 5000
    assert _rest(setups, 'other') == 7000
    assert _rest(setups, 'third') is None


def test_a_setup_is_read_again_only_if_it_was_written(setups, monkeypatch):
    file = setups / 'fit.yaml'
    file.write_text("lines: {mine: 5000 Angstrom}\n")
    read = []
    module = gbkfit_server.workspace.setup_lines
    monkeypatch.setattr(
        module, 'read_yaml_quietly',
        lambda path, of=module.read_yaml_quietly: (
            read.append(path), of(path))[1])
    assert _rest(setups, 'mine') == _rest(setups, 'mine') == 5000
    assert len(read) == 1
    file.write_text("lines: {mine: 5500 Angstrom}\n")
    os.utime(file, (1, 1))
    assert _rest(setups, 'mine') == 5500
    file.unlink()
    assert _rest(setups, 'mine') is None
