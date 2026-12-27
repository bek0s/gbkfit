"""Tests of what changed between two recipes of a fit."""

import copy

from gbkfit_server.services.changes import Change, recipe_changes


RECIPE = dict(
    version=32, driver=dict(type='host'),
    galaxies=[dict(
        components=[dict(
            type='line_thin_disk', name='disk', rnodes=[0, 10, 20],
            vptraits=dict(type='arctan', direction='tan'))],
        mass=[dict(type='nfw', name='halo', rnodes=[0, 50])])],
    datasets=[dict(type='pixel_spectra', data='data/cube.fits')],
    params=dict(properties=dict(disk_incl=50, disk_vsys=dict(
        value=430, min=380, max=480))),
    fitter=dict(type='emcee', nsteps=200))


def changed(change):
    """The changes of the recipe that a function makes to a copy."""
    after = copy.deepcopy(RECIPE)
    change(after)
    return recipe_changes(RECIPE, after)


def test_an_option_that_differs_is_a_change_with_its_piece():
    def change(recipe):
        [galaxy] = recipe['galaxies']
        galaxy['components'][0]['vptraits']['direction'] = 'rad'
        recipe['params']['properties']['disk_incl'] = 60
        recipe['params']['properties']['disk_vsys']['min'] = 300
        recipe['fitter']['nwalkers'] = 8
    assert changed(change) == [
        Change(['galaxies', 0, 'components', 'disk', 'vptraits',
                'direction'],
               [None, None, None, None, 'line_thin_disk', 'arctan'],
               'tan', 'rad'),
        Change(['params', 'properties', 'disk_incl'], [None] * 3, 50, 60),
        Change(['params', 'properties', 'disk_vsys', 'min'], [None] * 4,
               380, 300),
        Change(['fitter', 'nwalkers'], [None, 'emcee'], None, 8)]


def test_a_piece_of_another_type_is_one_change():
    def change(recipe):
        recipe['galaxies'][0]['mass'][0] = dict(
            type='burkert', name='halo', rnodes=[0, 80], other=1)
    assert changed(change) == [Change(
        ['galaxies', 0, 'mass', 'halo', 'type'],
        [None, None, None, None, 'burkert'], 'nfw', 'burkert')]


def test_a_piece_more_or_less_is_one_change():
    wind = dict(type='line_cone', name='wind')

    def change(recipe):
        recipe['galaxies'][0]['components'].insert(0, wind)
        recipe['galaxies'][0]['mass'] = []
    [added, gone] = changed(change)
    assert (added.path[-1], added.before, added.after) == (
        'wind', None, wind)
    assert (gone.path[-1], gone.after) == ('halo', None)


def test_where_a_fit_runs_is_not_of_its_recipe():
    def change(recipe):
        recipe |= dict(version=33, driver=dict(type='cuda'), workers=4)
    assert changed(change) == []


def test_a_piece_beside_one_given_alone_is_one_change():
    ramp = dict(type='lramp')

    def change(recipe):
        [component] = recipe['galaxies'][0]['components']
        component['vptraits'] = [component['vptraits'], ramp]
    [added] = changed(change)
    assert (added.path[-2:], added.before, added.after) == (
        ['vptraits', 1], None, ramp)
