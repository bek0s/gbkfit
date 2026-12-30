"""
Setups that are loaded once and evaluated with different parameters (see
LoadedSetup). The result must be the same as that of a setup loaded with
these parameters.
"""

import copy
import pathlib

import numpy as np
import pytest
import ruamel.yaml

from gbkfit_server.errors import Invalid, input_errors
from gbkfit_server.evaluation.evaluated_setup import evaluate_setup
from gbkfit_server.evaluation.loaded_setup import (
    LoadedSetup,
    load_setup,
    setup_key,
)
from gbkfit_server.evaluation.setup_source import SetupSource
from gbkfit_server.rendering.kept import KeptModels
from gbkfit_server.workspace.workspace import Workspace

from builders import age, write_data
from loaded import assert_same
from stand_ins import PROCESSOR, render_context


GOLDEN = pathlib.Path(__file__).parents[4] / 'tests' / 'data' / 'golden'

yaml = ruamel.yaml.YAML(typ='safe')


@pytest.fixture
def context(root):
    """The context of the renders of a worker, on the processor."""
    return render_context(Workspace(root), PROCESSOR, KeptModels())


@pytest.fixture
def disk(root):
    """The options of the setup of the project, with data."""
    write_data(root)
    for file in pathlib.Path(root).rglob('*'):
        age(file)
    path = pathlib.Path(root, 'study/setups/disk.yaml')
    return yaml.load(path.read_text(encoding='utf-8')) | dict(
        datasets=['map'])


def with_values(content, **properties):
    """Return the options of the setup with other values."""
    return content | dict(params=['disk', dict(properties=properties)])


def evaluation_of(context, content, observation=0):
    """Return the loaded setup for some options, and its evaluation."""
    loaded, params = load_setup(context, 'study', 'disk', content)
    with input_errors():
        return loaded, evaluate_setup(
            context, loaded, params, observation, None)


# The changes: another value, the first value again, a fixed parameter,
# a parameter tied to another, a parameter with a prior, and the first
# value again
def _changed(properties):
    """Yield changed properties of the parameters of a setup."""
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
    # The setup with a lens is a special case: a change of the lens
    # moves the planes behind it
    filename = str(GOLDEN / case / 'config.yaml')
    golden = yaml.load(pathlib.Path(filename).read_text(encoding='utf-8'))
    context = render_context(Workspace(root), PROCESSOR)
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
    # The changes have an effect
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
    # First the galaxy has other rings, then the data only have a new
    # time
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
    # The evaluation depends on this file too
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
        for used in (render_context(context.workspace, PROCESSOR), context):
            with pytest.raises(Invalid) as refusal:
                evaluation_of(used, wrong)
            said.append(str(refusal.value))
        assert said[0] == said[1]
    again, after = evaluation_of(context, disk)
    assert again is loaded
    assert_same(after, before)
