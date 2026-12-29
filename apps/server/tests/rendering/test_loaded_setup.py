"""
Setups that are loaded once and evaluated with any parameters (see
LoadedSetup), as if they were loaded with them.
"""

import copy
import os
import pathlib

import numpy as np
import pytest
import ruamel.yaml

from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.rendering.fitted import evaluate_setup
from gbkfit_server.rendering.kept import KeptModels
from gbkfit_server.rendering.loaded_setup import LoadedSetup
from gbkfit_server.rendering.setup_source import SetupSource
from gbkfit_server.rendering.setups import load_setup, setup_key
from gbkfit_server.workspace.workspace import Workspace

from builders import write_data
from stand_ins import render_context


GOLDEN = pathlib.Path(__file__).parents[4] / 'tests' / 'data' / 'golden'

yaml = ruamel.yaml.YAML(typ='safe')


@pytest.fixture
def context(root):
    """The context of the renders of a worker, on the processor."""
    return render_context(Workspace(root), dict(type='host'), KeptModels())


@pytest.fixture
def disk(root):
    """The options of the setup of the project, with data."""
    write_data(root)
    for file in pathlib.Path(root).rglob('*'):
        age(file)
    path = pathlib.Path(root, 'study/setups/disk.yaml')
    return yaml.load(path.read_text(encoding='utf-8')) | dict(
        datasets=['map'])


def age(path, when=0):
    """Let a file be written long before it is read, at a time (s)."""
    os.utime(path, (when, when))


def with_values(content, **properties):
    """The options of the setup with other values of parameters."""
    return content | dict(params=['disk', dict(properties=properties)])


def evaluation_of(context, content, observation=0):
    """The setup of the project of some options, evaluated."""
    loaded, params = load_setup(context, 'study', 'disk', content)
    with input_errors():
        return loaded, evaluate_setup(
            context, loaded, params, observation, None)


def assert_same(evaluated, expected):
    """Check that two evaluations are the same, to the bit."""
    assert evaluated.facts == expected.facts
    assert evaluated.items.keys() == expected.items.keys()
    for item, kinds in expected.items.items():
        assert evaluated.items[item].keys() == kinds.keys()
        for kind, cube in kinds.items():
            np.testing.assert_array_equal(
                evaluated.items[item][kind].array, cube.array,
                err_msg=f'{item} {kind}')


# What is changed of parameters: a value, back again, one is fixed, one
# is tied, one is solved for, and one has a prior
def _changed(properties):
    """Yield the properties of the parameters of a setup, changed."""
    free = [
        name for name, value in properties.items()
        if isinstance(value, dict) and 'value' in value]
    one, other = free[:2]
    start = properties[one]['value']
    yield {one: properties[one] | dict(value=start * 1.01)}
    yield {}
    yield {one: start * 0.99}
    yield {other: f'{one} * 0.5'}
    yield {one: properties[one] | dict(
        prior=dict(type='gauss', mean=start, std=1))}
    yield {}


@pytest.mark.parametrize('case', [
    'thin_disk_moments', 'lens_foreground', 'params_features'])
def test_a_loaded_setup_is_as_one_loaded_anew(case, root):
    # A lens moves the planes that are laid out behind it
    filename = str(GOLDEN / case / 'config.yaml')
    golden = yaml.load(pathlib.Path(filename).read_text(encoding='utf-8'))
    context = render_context(Workspace(root), dict(type='host'))
    properties = golden['params']['properties']

    def source(change):
        content = copy.deepcopy(golden)
        content['params']['properties'] |= change
        for section in ('fitter', 'workers', 'bootstrap'):
            content.pop(section, None)
        return SetupSource(filename, None, content)

    def evaluated(loaded, change):
        return evaluate_setup(
            context, loaded, loaded.params(source(change)), 0, None)
    kept = LoadedSetup(source({}))
    seen = []
    for change in _changed(properties):
        expected = evaluated(LoadedSetup(source(change)), change)
        assert_same(evaluated(kept, change), expected)
        seen.append(next(iter(expected.items.values()))['model'].array)
    # They did change it
    assert not np.array_equal(seen[0], seen[1])
    assert not np.array_equal(seen[2], seen[1])


def test_a_setup_is_loaded_once_whatever_its_parameters_are(context, disk):
    loaded, _ = evaluation_of(context, disk)
    for content in (
            with_values(disk, posa=60), disk | dict(fitter=dict(type='none')),
            disk | dict(bootstrap='wrong')):
        assert setup_key('study', 'disk', content) \
            == setup_key('study', 'disk', disk)
        assert evaluation_of(context, content)[0] is loaded
    for content in (
            None, disk | dict(datasets=None),
            disk | dict(likelihoods=dict(type='gauss', weights=2))):
        assert setup_key('study', 'disk', content) \
            != setup_key('study', 'disk', disk)
        assert evaluation_of(context, content)[0] is not loaded


def test_a_setup_is_loaded_again_once_a_file_of_it_changes(
        context, root, disk):
    study = pathlib.Path(root, 'study')
    first, evaluated = evaluation_of(context, disk)
    assert evaluation_of(context, disk)[0] is first
    # Another galaxy of the same name, and data that are touched
    galaxy = study / 'galaxies/disk.yaml'
    options = yaml.load(galaxy.read_text(encoding='utf-8'))
    options['components'][0]['rnodes'] = list(range(5))
    yaml.dump(options, galaxy)
    age(galaxy, 1)
    second, other = evaluation_of(context, disk)
    assert second is not first
    model, before = (
        x.items['brightness']['model'].array for x in (other, evaluated))
    assert not np.array_equal(model, before)
    age(study / 'data/map.fits', 1)
    assert evaluation_of(context, disk)[0] is not second


def test_the_pieces_of_the_parameters_are_read_each_time(
        context, root, disk):
    loaded, before = evaluation_of(context, disk)
    piece = pathlib.Path(root, 'study/params/disk.yaml')
    options = yaml.load(piece.read_text(encoding='utf-8'))
    options['properties']['rpt_a'] = 2
    yaml.dump(options, piece)
    again, after = evaluation_of(context, disk)
    assert again is loaded
    model, half = (
        x.items['brightness']['model'].array for x in (after, before))
    np.testing.assert_allclose(model, 2 * half)
    # They are among the files that it was made of
    assert str(piece) in dict(after.files.states)


def test_parameters_with_an_error_say_it_as_a_setup_loaded_with_them(
        context, disk):
    loaded, before = evaluation_of(context, disk)
    for wrong in (
            disk | dict(params=dict(properties=dict(ypos=0))),
            with_values(disk, none=1),
            with_values(disk, posa=dict(value=1, max=0)),
            with_values(disk, posa='xpos +'),
            with_values(disk, posa=dict(solve=dict(type='gauss'))),
            disk | dict(params=['none']), disk | dict(params=None),
            {k: v for k, v in disk.items() if k != 'params'}):
        said = []
        for models in (KeptModels(), context._models):
            fresh = render_context(
                context.workspace, dict(type='host'), models)
            with pytest.raises(Invalid) as refusal:
                evaluation_of(fresh, wrong)
            said.append(str(refusal.value))
        assert said[0] == said[1]
    again, after = evaluation_of(context, disk)
    assert again is loaded
    assert_same(after, before)
