"""
Galaxies that are loaded once and evaluated at different values, alone
or through an observation (see LoadedAlone and LoadedThrough). The
result must be the same as that of a galaxy loaded for these values.
"""

import pathlib

import numpy as np
import pytest

from gbkfit_server.errors import Invalid
from gbkfit_server.evaluation.alone import load_alone
from gbkfit_server.evaluation.subjects import evaluate
from gbkfit_server.evaluation.through import load_through, through_key
from gbkfit_server.rendering.kept import KeptModels
from gbkfit_server.workspace.subjects import GalaxyAlone, GalaxyThrough
from gbkfit_server.workspace.workspace import Workspace

from builders import RENDERED, age, write_data
from loaded import assert_same
from stand_ins import PROCESSOR, render_context


# The galaxy lies outside this field unless it is moved into it
CUBE = dict(
    type='pixel_spectra', size=[20, 10], step=2, rpix=[-10, 30],
    spectral=dict(size=30, step=5, convention='radio'),
    instrument=dict(psf=dict(type='gauss', bmaj=6, bmin=3, bpa=30)),
    noise=dict(type='gauss', rms=0.01))

# With the values WIDE the channels end within the line, which gives a
# warning. A plan gives this warning only once, but every evaluation
# must have it.
MOMENTS = dict(
    type='pixel_moments', size=[20, 10], step=2, orders=[0, 1],
    spectral=dict(size=30, step=5, convention='radio'))
WIDE = dict(gas_incl=60, gas_vpt_vt=200)


@pytest.fixture
def context(root):
    """The context of the renders of a worker, on the processor."""
    write_data(root)
    for file in pathlib.Path(root).rglob('*'):
        age(file)
    return context_of(root)


def context_of(root):
    """Return the context of a new worker."""
    return render_context(Workspace(root), PROCESSOR, KeptModels())


def through(observation, content='disk', **options):
    """Return the subject of a galaxy seen through an observation."""
    return GalaxyThrough(
        project='study', content=content, observation=observation, **options)


def evaluation_of(context, subject):
    """Return the evaluation of a galaxy."""
    return evaluate(context, subject)


@pytest.mark.parametrize('what, changes', [
    (dict(observation='image', dataset='map'), [
        {}, dict(values=dict(rpt_s=2)), dict(shift=(1, 2)), {}]),
    (dict(observation=CUBE, content=RENDERED), [
        {}, dict(shift='into-field'),
        dict(shift='into-field', values=WIDE),
        dict(shift='into-field', with_mock=True), dict(shift='into-field'),
        dict(with_mock=True, values=dict(stars_rpt_a=2)), {}]),
    (dict(observation=MOMENTS, content=RENDERED), [
        {}, dict(values=WIDE), dict(values=WIDE | dict(gas_rpt_a=2)), {}])
], ids=['data', 'noise', 'warnings'])
def test_a_loaded_galaxy_is_as_one_loaded_anew(what, changes, context, root):
    loaded = load_through(context, through(**what))
    seen, problems = [], []
    for change in changes:
        subject = through(**what, **change)
        evaluated = evaluation_of(context, subject)
        assert load_through(context, subject) is loaded
        assert_same(evaluated, evaluation_of(context_of(root), subject))
        seen.append(next(iter(evaluated.items.values()))['model'].array)
        problems += evaluated.facts.problems
    # The changes have an effect, and undoing them gives the first model
    # again
    assert not np.array_equal(seen[0], seen[1])
    assert not np.array_equal(seen[1], seen[2])
    np.testing.assert_array_equal(seen[0], seen[-1])
    assert bool(problems) is (what['observation'] is MOMENTS)


def test_a_galaxy_alone_is_loaded_for_all_its_values_and_sides(
        context, root):
    def alone(**options):
        return GalaxyAlone(
            project='study', content=RENDERED, size=32, **options)
    loaded = load_alone(context, alone())
    seen = []
    for change in (
            {}, dict(values=WIDE), dict(values=WIDE, view='edge-on'), {}):
        subject = alone(**change)
        evaluated = evaluation_of(context, subject)
        assert load_alone(context, subject) is loaded
        assert_same(evaluated, evaluation_of(context_of(root), subject))
        # The evaluation is kept for the next views
        assert evaluation_of(context, subject) is evaluated
        seen.append(evaluated.facts.spectral_axis)
    assert seen[0] != seen[1] and seen[1] != seen[2] and seen[0] == seen[3]


def test_what_is_loaded_does_not_depend_on_values():
    key = through_key(through('image', dataset='map'))
    for options in (
            dict(values=dict(rpt_s=2)), dict(shift=(1, 2)),
            dict(with_mock=True), dict(title='one')):
        assert through_key(through('image', dataset='map', **options)) == key
    for other in (
            through('image'), through(CUBE, dataset='map'),
            through('image', RENDERED, dataset='map')):
        assert through_key(other) != key


@pytest.mark.parametrize('file', [
    'galaxies/disk.yaml', 'observations/image.yaml', 'datasets/map.yaml',
    'data/map.fits'])
def test_a_galaxy_is_loaded_again_once_a_file_of_it_changes(
        file, context, root):
    subject = through('image', dataset='map')
    evaluated = evaluation_of(context, subject)
    loaded = load_through(context, subject)
    assert evaluation_of(context, subject) is evaluated
    age(pathlib.Path(root, 'study', file), 1)
    assert evaluation_of(context, subject) is not evaluated
    assert load_through(context, subject) is not loaded


def test_a_wrong_value_leaves_a_galaxy_loaded(context):
    subject = through('image')
    before = evaluation_of(context, subject)
    loaded = load_through(context, subject)
    with pytest.raises(Invalid, match='unknown parameters'):
        evaluation_of(context, through('image', values=dict(none=1)))
    assert load_through(context, subject) is loaded
    assert_same(evaluation_of(context, subject), before)
