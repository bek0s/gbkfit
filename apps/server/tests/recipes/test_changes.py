"""The changes between two recipes of a fit."""

import copy

from gbkfit_server.recipes.changes import recipe_changes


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
    """
    Return the changes that a function makes to a copy of the recipe.
    Each has a path, the owners, and the values before and after.
    """
    after = copy.deepcopy(RECIPE)
    change(after)
    return [
        tuple(change.model_dump().values())
        for change in recipe_changes(RECIPE, after)]


def option(value):
    """Return an option that has a value, as it is in the changes."""
    return dict(value=value)


def test_an_option_that_differs_is_a_change_with_its_piece():
    def change(recipe):
        [galaxy] = recipe['galaxies']
        galaxy['components'][0]['vptraits']['direction'] = 'rad'
        recipe['params']['properties']['disk_incl'] = 60
        recipe['params']['properties']['disk_vsys']['min'] = 300
        recipe['fitter']['nwalkers'] = 8
    assert changed(change) == [
        (('galaxies', 0, 'components', 'disk', 'vptraits', 'direction'),
         (None, None, None, None, 'line_thin_disk', 'arctan'),
         option('tan'), option('rad')),
        (('params', 'properties', 'disk_incl'), (None,) * 3, option(50),
         option(60)),
        (('params', 'properties', 'disk_vsys', 'min'), (None,) * 4,
         option(380), option(300)),
        (('fitter', 'nwalkers'), (None, 'emcee'), None, option(8))]


def test_a_piece_of_another_type_is_one_change():
    def change(recipe):
        recipe['galaxies'][0]['mass'][0] = dict(
            type='burkert', name='halo', rnodes=[0, 80], other=1)
    assert changed(change) == [(
        ('galaxies', 0, 'mass', 'halo', 'type'),
        (None, None, None, None, 'burkert'), option('nfw'),
        option('burkert'))]


def test_a_piece_more_or_less_is_one_change():
    wind = dict(type='line_cone', name='wind')

    def change(recipe):
        recipe['galaxies'][0]['components'].insert(0, wind)
        recipe['galaxies'][0]['mass'] = []
    [(added, _, before, after), (gone, _, _, now)] = changed(change)
    assert (added[-1], before, after) == ('wind', None, option(wind))
    assert (gone[-1], now) == ('halo', None)


def test_an_option_that_is_null_is_as_one_that_is_absent():
    # A change still says whether the option is null or absent
    def change(recipe):
        recipe['fitter'] |= dict(moves=None, nsteps=None)
    assert changed(change) == [
        (('fitter', 'nsteps'), (None, 'emcee'), option(200), option(None))]


def test_where_a_fit_runs_is_not_of_its_recipe():
    def change(recipe):
        recipe |= dict(version=33, driver=dict(type='cuda'), workers=4)
    assert changed(change) == []


def test_a_piece_beside_one_given_alone_is_one_change():
    ramp = dict(type='lramp')

    def change(recipe):
        [component] = recipe['galaxies'][0]['components']
        component['vptraits'] = [component['vptraits'], ramp]
    [(path, _, before, after)] = changed(change)
    assert (path[-2:], before, after) == (
        ('vptraits', 1), None, option(ramp))
