"""Tests for the edits of YAML text (gbkfit.config.yaml_edit)."""

import copy

import pytest
import ruamel.yaml

from gbkfit.config import config_text, updated_yaml


# As written by hand: a margin of its own, aligned columns, comments
TEXT = """\
# NGC 4808
version: 32

galaxies:
    # the disks
    - name: ngc
      components:
        - type: line_thin_disk   # the gas
          rnodes: [0, 20, 40.0, 60]
        # and the stars
        - type: continuum_thin_disk
          rnodes: &rings [0, 1.50, 1e-3]
          other: *rings
params:
    properties:
        # its place
        disk_xpos: {value: 0, min: -5,   max: 5}

        disk_posa: 55   # degrees
        disk_incl: {value: 50.0,
                    min: 20, max: 80}   # from HI
"""


def edited(change):
    """
    Return the lines of TEXT that an edit of its values takes out, and
    those it puts in, checking that the text has the values.
    """
    load = ruamel.yaml.YAML(typ='safe').load
    value = load(TEXT)
    change(value, value['galaxies'][0]['components'],
           value['params']['properties'])
    text = updated_yaml(TEXT, value)
    assert load(text) == value
    old, new = TEXT.splitlines(), text.splitlines()
    return ([line for line in old if line not in new],
            [line for line in new if line not in old])


def test_text_that_does_not_change_stays():
    # Numbers are the same whatever their type: a page sends 40.0 as 40
    assert edited(lambda *_: None) == ([], [])
    assert edited(
        lambda v, disks, _: disks[0].update(rnodes=[0, 20, 40, 60])
    ) == ([], [])


def test_only_the_values_that_change_are_written():
    # One value changed wrote all its section anew: comments were lost,
    # and 22 lines became 73
    assert edited(lambda v, _, params: params.update(disk_posa=50)) == (
        ['        disk_posa: 55   # degrees'],
        ['        disk_posa: 50   # degrees'])
    assert edited(lambda v, _, params: params['disk_xpos'].update(min=-9)) == (
        ['        disk_xpos: {value: 0, min: -5,   max: 5}'],
        ['        disk_xpos: {value: 0, min: -9,   max: 5}'])


def test_new_options_and_items_take_the_margin_of_the_others():
    size = dict(value=1, min=0)
    assert edited(lambda v, _, params: params.update(disk_s=size)) == (
        [], ['        disk_s: {value: 1, min: 0}'])
    bar = dict(type='bar', rnodes=[1, 2], traits=dict(a=dict(b=1)))
    assert edited(lambda v, disks, _: disks.insert(1, bar)) == ([], [
        '        - type: bar',
        '          rnodes: [1, 2]',
        '          traits:',
        '            a: {b: 1}'])


def test_an_item_taken_out_leaves_the_comments_of_the_others():
    assert edited(lambda v, disks, _: disks.pop(0)) == ([
        '        - type: line_thin_disk   # the gas',
        '          rnodes: [0, 20, 40.0, 60]'], [])


def test_the_aliases_of_a_value_that_changes_keep_theirs():
    assert edited(lambda v, disks, _: disks[1].update(rnodes=[0, 2])) == ([
        '          rnodes: &rings [0, 1.50, 1e-3]',
        '          other: *rings'], [
        '          rnodes: [0, 2]',
        '          other: [0, 1.5, 0.001]'])


@pytest.mark.parametrize('text', ['', '# nothing\n', '[1, 2]\n'])
def test_a_text_without_options_is_written_anew(text):
    value = dict(type='gauss', sigma=[1, 2])
    assert updated_yaml(text, copy.deepcopy(value)) == config_text(value)
