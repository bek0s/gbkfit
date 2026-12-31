"""
Tests for the migration of configurations (gbkfit.migration): the
loaders refuse configurations of other versions of the format, and the
migration rewrites those of older ones (files, with their comments, and
projects) and leaves the current ones as they are.
"""

import importlib
import io
import re

import numpy as np
import pytest
import ruamel.yaml
from astropy.io import fits

from gbkfit import migration, project, setup
from gbkfit.config import FORMAT_VERSION, ConfigError
from gbkfit.migration import rules
from support.migration import OBSERVATION
from support.tasks import run_task


yaml = ruamel.yaml.YAML(typ='safe')


# The current version of the format
VERSION = FORMAT_VERSION


@pytest.mark.parametrize('version, message', [
    (None, f"has no version: 'version: {VERSION}'"),
    (3, f"is of version 3 of the format, not {VERSION}"),
    (VERSION + 1,
     f"is of version {VERSION + 1} of the format, not {VERSION}")])
def test_configurations_of_other_versions_are_refused(version, message):
    config = dict(galaxies=[], observations=[], params={})
    if version is not None:
        config['version'] = version
    with pytest.raises(ConfigError, match=message) as error:
        setup.load(config)
    assert "gbkfit-cli migrate" in error.value.message


@pytest.mark.parametrize('config, from_version, message', [
    (dict(), None, "has no version"),
    (dict(version=2), 1, "is of version 2; not 1"),
    (dict(version=VERSION + 1), None,
     f"versions of the format are 1 to {VERSION}")])
def test_the_version_of_a_migration_must_be_known(
        config, from_version, message):
    with pytest.raises(ConfigError, match=message):
        migration.migrate(config, from_version)


def test_a_file_is_migrated_in_place_with_its_comments(tmp_path):
    filename = tmp_path / 'config.yaml'
    filename.write_text(
        "observations:\n"
        "- name: kmos\n"
        "  calibration: true  # the flux of the model is off\n"
        "params:\n"
        "  properties:\n"
        "    vsys: 0\n"
        "    kmos_calibration: {value: 1, min: 0.5, max: 2}  # free\n")
    result = run_task(
        tmp_path, 'migrate', dict(path=filename.name, from_version=1))
    assert result.returncode == 0, result.stderr
    assert "kmos_calibration -> kmos_flux_scale" in result.stderr
    assert filename.read_text() == (
        f"version: {VERSION}\n"
        "observations:\n"
        "- type: sky\n"
        "  name: kmos\n"
        "  flux_scale: one    # the flux of the model is off\n"
        "params:\n"
        "  properties:\n"
        "    vsys: 0\n"
        "    kmos_flux_scale: {value: 1, min: 0.5, max: 2}   # free\n")
    # A configuration of the current version is left as it is
    assert migration.migrate_file(str(filename)) == []


def test_a_project_is_migrated_across_its_pieces(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    yaml.dump(
        dict(format=project.FORMAT, version=1),
        tmp_path / 'study' / project.MARKER)
    yaml.dump(
        OBSERVATION | dict(calibration=True),
        tmp_path / 'study' / 'observations' / 'kmos.yaml')
    yaml.dump(
        dict(properties=dict(kmos_calibration=1)),
        tmp_path / 'study' / 'params' / 'flux.yaml')
    changes = migration.migrate_project(study.path)
    assert changes == {
        'observations/kmos.yaml': [
            migration.Change([], "calibration -> flux_scale: one"),
            migration.Change(
                ['observable'], "merged: type sky -> pixel_spectra")],
        'params/flux.yaml': [
            migration.Change(
                ['properties'], "kmos_calibration -> kmos_flux_scale")]}
    assert study.piece('observations', 'kmos')['flux_scale'] == 'one'
    assert study.piece('params', 'flux') == dict(
        properties=dict(kmos_flux_scale=1))
    assert yaml.load(tmp_path / 'study' / project.MARKER)['version'] == \
        FORMAT_VERSION


def test_a_project_of_the_current_version_is_left_as_it_is(tmp_path):
    study = project.create(str(tmp_path / 'study'))
    for folder in ('galaxies', 'observations', 'params', 'setups'):
        study.create_piece(folder, 'first')
    galaxy = study.piece('galaxies', 'first')
    assert migration.migrate_project(study.path) == {}
    assert study.piece('galaxies', 'first') == galaxy


def test_each_version_has_the_module_of_its_rules():
    # The rules of version N rewrite configurations of version N - 1, in
    # the order of the versions
    modules = [
        importlib.import_module(f'gbkfit.migration.v{version}')
        for version in range(2, FORMAT_VERSION + 1)]
    for version, module in enumerate(modules, 2):
        assert module.RULES
        assert {rule.version() for rule in module.RULES} == {version}
    assert migration.RULES == tuple(
        rule for module in modules for rule in module.RULES)


def test_a_file_that_cannot_be_written_is_left_as_it_was(
        tmp_path, monkeypatch):
    # It used to be emptied before it was written
    filename = tmp_path / 'config.yaml'
    text = "observations:\n- {type: sky, scale: 2}\n"
    filename.write_text(text)
    new_yaml = migration.core.config_yaml

    class Failing:
        def load(self, f):
            return new_yaml().load(f)

        def dump(self, config, f):
            f.write("observ")
            raise RuntimeError("the disk is full")

    monkeypatch.setattr(migration.core, 'config_yaml', Failing)
    with pytest.raises(RuntimeError, match="disk is full"):
        migration.migrate_file(str(filename), from_version=2)
    assert filename.read_text() == text
    assert [path.name for path in tmp_path.iterdir()] == ['config.yaml']


def test_flat_components_keep_their_comments(tmp_path):
    path = tmp_path / 'galaxy.yaml'
    path.write_text(
        'version: 7\n'
        'galaxies:\n'
        '- components:\n'
        '  - type: thin_disk  # the gas\n'
        '    density:\n'
        '      ptraits:\n'
        '        type: exponential\n'
        '    emission:  # its light\n'
        '      type: band\n'
        '      bands: [r]\n')
    migration.migrate_file(str(path))
    text = path.read_text()
    # Of the type continuum_thin_disk, of version 27
    assert 'type: continuum_thin_disk # the gas' in text
    assert 'rptraits:\n' in text and 'density' not in text
    # And the comment of a renamed option, emission -> light, on its
    # options, the component's own of version 27
    assert 'light:' not in text and 'bands: [r] # its light' in text


def test_a_key_replaced_by_its_options_keeps_the_comments():
    # Its own goes to the first of them; theirs, given, go with them
    yaml = ruamel.yaml.YAML()

    def replaced(text, comments):
        config = yaml.load(text)
        old = config['old']
        rules.replace_key(
            config, 'old', dict(old), comments=old if comments else None)
        stream = io.StringIO()
        yaml.dump(config, stream)
        # (one space for the many that align comments)
        return re.sub(' +', ' ', stream.getvalue())

    assert replaced('old: {x: 2, y: 3}  # its own\nb: 4\n', False) \
        == 'x: 2 # its own\ny: 3\nb: 4\n'
    assert replaced('old:\n  x: 2  # of x\n  y: 3\nb: 4\n', True) \
        == 'x: 2 # of x\ny: 3\nb: 4\n'


def test_a_migrated_line_of_sight_keeps_the_comments(tmp_path):
    path = tmp_path / 'fit.yaml'
    path.write_text(
        "version: 10\n"
        "observations:\n"
        "- type: sky\n"
        "  # the depth axis\n"
        "  line_of_sight: {type: grid, depth: {step: 0.5}}  # fine\n"
        "  observable: {type: pixel_brightness, size: [8, 8]}\n")
    migration.migrate_file(str(path))
    # The comment after it stays in its column
    lines = path.read_text().splitlines()
    assert lines[:4] == [
        f"version: {VERSION}", "observations:", "- type: pixel_brightness",
        "  # the depth axis"]
    assert lines[4].split() == ['depth:', '{step:', '0.5}', '#', 'fine']
    assert lines[5] == "  size: [8, 8]"


def test_a_piece_takes_the_options_of_its_data_once_it_is_current(
        tmp_path):
    # Its options that later versions removed (galaxies, version 22)
    # are gone by then: the code of today reads only the format of today
    study = project.create(str(tmp_path / 'study'))
    folder = tmp_path / 'study'
    yaml.dump(dict(format=project.FORMAT, version=20),
              folder / project.MARKER)
    fits.writeto(folder / 'data' / 'hi.fits', np.ones((6, 8)),
                 fits.Header(dict(BUNIT='Jy')))
    yaml.dump(dict(type='pixel_brightness', galaxies=['disk'],
                   dataset=dict(type='pixel_brightness', data='data/hi.fits')),
              folder / 'observations' / 'hi.yaml')
    changes = migration.migrate_project(study.path)
    assert study.piece('observations', 'hi') == dict(
        type='pixel_brightness', size=[8, 6], step=[1.0, 1.0],
        rpix=[3.5, 2.5], rota=0.0, rval=[0.0, 0.0], unit='Jy')
    assert migration.Change(['size'], "from its data") \
        in changes['observations/hi.yaml']
    assert not any(
        change.message.startswith("by hand")
        for change in changes['observations/hi.yaml'])
