"""
Tests for the options of the components of galaxies (their parts, roles
and traits), and their errors (see test_component_types for the types).
"""


import inspect

import numpy as np
import pytest
from gbkfit.config import ConfigError, error_message, strict_mode
from gbkfit.grid import Coords, Grid
from gbkfit.model import (
    ContinuumTracer, LinesTracer, View, component_parser, galaxy_parser)
from gbkfit.model.components.plan import PIXEL_CENTRES, SceneTarget
from gbkfit.model.components._nodal import HEIGHT_KINDS, TRAIT_OPTIONS
from gbkfit.model._opacity import opacity_cubes
from gbkfit.observation import Depth


EXPONENTIAL = dict(type='exponential')
SECH2 = dict(type='sech2', zmax=8)
ARCTAN = dict(type='arctan', direction='tan')
UNIFORM = dict(type='uniform')

DISK = dict(loose=False, tilted=False, rnodes=[0, 2, 4, 6, 8])

THIN = dict(rptraits=EXPONENTIAL)
THICK = dict(rptraits=EXPONENTIAL, rhtraits=SECH2)
KINEMATICS = dict(vptraits=ARCTAN, dptraits=UNIFORM)

CLOUDS = dict(type='fixed_count', nclouds=6300)

# Each kind of disk component, with its required options
COMPONENTS = dict(
    band_smdisk_thin=dict(type='continuum_thin_disk', **THIN),
    band_smdisk_thick=dict(type='continuum_thick_disk', **THICK),
    band_mcdisk=dict(type='continuum_thick_disk', clouds=CLOUDS, **THICK),
    lines_smdisk_thin=dict(type='line_thin_disk', **THIN, **KINEMATICS),
    lines_smdisk_thick=dict(type='line_thick_disk', **THICK, **KINEMATICS),
    lines_mcdisk=dict(
        type='line_thick_disk', clouds=CLOUDS, **THICK, **KINEMATICS),
    dust_smdisk=dict(type='dust_thick_disk', **THICK),
    dust_mcdisk=dict(type='dust_thick_disk', clouds=CLOUDS, **THICK))

# The options of a thick disk that a thin one does not take, with a
# value
THICK_OPTIONS = [
    ('self_absorption', dict(coefficients=UNIFORM)),
    ('clouds', CLOUDS),
    ('zptraits', dict(type='nw_uniform', zmax=1)),
    ('vhtraits', dict(type='one')),
    ('dhtraits', dict(type='one'))]

# Each kind of component with its required trait option
REQUIRED_TRAITS = [(name, 'rptraits') for name in COMPONENTS]

# Each kind of thick component (a thick disk)
THICK_COMPONENTS = [
    name for name, component in COMPONENTS.items()
    if component['type'].endswith('_thick_disk')]

# Each kind of component that emits lines
LINE_COMPONENTS = [
    name for name, component in COMPONENTS.items()
    if component['type'].startswith('line_')]

# Each kind of component of dust
DUST_COMPONENTS = [
    name for name, component in COMPONENTS.items()
    if component['type'].startswith('dust_')]


def updated(info, options):
    """
    The info with its options updated; an option set to ... is left out.
    """
    info = info | options
    return {key: value for key, value in info.items() if value is not ...}


def component_info(name, **options):
    """
    The configuration of a component of the given kind, with its options
    updated (see updated).
    """
    return updated(dict(DISK, **COMPONENTS[name]), options)


def load_error(component):
    """
    The error message of loading a galaxy with a bad component: of a
    mistake that the parsing finds (ConfigError), or a constructor
    (ValueError, TypeError).
    """
    with pytest.raises((ConfigError, ValueError, TypeError)) as error:
        galaxy_parser.load(dict(components=[component]))
    return error_message(error.value)


def component_error(name, **options):
    """
    The error message of loading a galaxy with a component of the given
    kind with bad options, at the path of the component.
    """
    message = load_error(component_info(name, **options))
    assert message.startswith("components[0]")
    return message


@pytest.mark.parametrize(
    'cls', component_parser.registered_classes().values())
def test_the_parts_of_a_type_of_component_are_options_of_it(cls):
    options = set(inspect.signature(cls.__init__).parameters)
    named = [part.option for part in cls.parts()] \
        + [part.heights for part in cls.parts() if part.heights]
    assert set(named) <= options
    assert len(set(named)) == len(named)
    # Heights are paired with the polar traits of their kind; every
    # type has the part of its role: its lines, its bands or its dust
    # law
    pairs = {
        (TRAIT_OPTIONS[polar][0], TRAIT_OPTIONS[height][0])
        for height, polar in HEIGHT_KINDS.items()}
    assert {
        (part.option, part.heights) for part in cls.parts()
        if part.heights} <= pairs
    assert len({'lines', 'bands', 'law'} & set(named)) == 1


@pytest.mark.parametrize('name', COMPONENTS)
def test_component_loads(name):
    galaxy_parser.load(dict(components=[component_info(name)]))


@pytest.mark.parametrize('name, key', REQUIRED_TRAITS)
def test_required_traits_cannot_be_missing(name, key):
    message = component_error(name, **{key: ...})
    assert f"{key}: required; give it" in message


@pytest.mark.parametrize('name, key', REQUIRED_TRAITS)
def test_required_traits_cannot_be_null(name, key):
    message = component_error(name, **{key: None})
    assert f"{key}: required; give it" in message


@pytest.mark.parametrize('name, key', REQUIRED_TRAITS)
def test_required_traits_cannot_be_empty(name, key):
    message = component_error(name, **{key: []})
    assert f"{key}: give at least one trait" in message


@pytest.mark.parametrize('key', ['vptraits', 'dptraits'])
@pytest.mark.parametrize('name', LINE_COMPONENTS)
def test_a_disk_that_moves_takes_velocity_and_dispersion_traits(name, key):
    message = component_error(name, **{key: ...})
    assert f"{key}: a component that moves takes both its velocity traits " \
        "and its dispersion traits" in message


@pytest.mark.parametrize('rhtraits', [[], [SECH2, SECH2, SECH2]])
@pytest.mark.parametrize('name', THICK_COMPONENTS)
def test_height_traits_are_one_shared_or_one_for_each(name, rhtraits):
    message = component_error(
        name, rptraits=[EXPONENTIAL, EXPONENTIAL], rhtraits=rhtraits)
    assert (
        f"rhtraits: give one trait, which every one of the rptraits shares, "
        f"or one for each of them (2); {len(rhtraits)} were given") \
        in message


@pytest.mark.parametrize('rhtraits', [SECH2, [SECH2]])
def test_one_height_trait_is_shared_by_every_polar_trait(rhtraits):
    # One trait, alone or in a list of one: one set of parameters, which
    # Studio shows with the trait; its configuration keeps one
    galaxy = galaxy_parser.load(dict(components=[component_info(
        'band_smdisk_thick', rptraits=[EXPONENTIAL, EXPONENTIAL],
        rhtraits=rhtraits)]))
    names = set(galaxy.pdescs())
    assert {'rpt_s', 'rpt2_s', 'rht_s'} <= names and 'rht2_s' not in names
    assert galaxy.param_owners()['rht_s'] == ('components', 0, 'rhtraits', 0)
    dumped = galaxy.dump()['components'][0]
    assert dumped['rhtraits'] == [SECH2]
    assert galaxy_parser.load(dict(components=[dumped])).dump() \
        == galaxy.dump()


def test_a_shared_height_trait_is_one_for_each_polar_trait(
        driver, evaluate_cases):
    # The same model as a copy of it for each polar trait, of the same
    # parameters
    rptraits = [EXPONENTIAL, dict(type='gauss')]

    def evaluate(rhtraits, values):
        disk = component_info(
            'band_smdisk_thick', rptraits=rptraits, rhtraits=rhtraits)
        case = dict(
            driver=dict(type=driver.type()), galaxy=dict(components=[disk]),
            observation=dict(
                type='pixel_brightness', size=[24, 24], step=[1, 1]),
            depth=dict(step=0.5))
        data, _ = evaluate_cases([case], dict(
            xpos=0.5, ypos=-0.5, posa=30, incl=70, rpt_a=1, rpt_s=3,
            rpt2_a=0.5, rpt2_s=2) | values)
        return data[0]['brightness'].data
    shared = evaluate(SECH2, dict(rht_s=0.7))
    each = evaluate([SECH2, SECH2], dict(rht_s=0.7, rht2_s=0.7))
    np.testing.assert_allclose(shared, each, rtol=1e-6)
    other = evaluate([SECH2, SECH2], dict(rht_s=0.7, rht2_s=1.5))
    assert not np.allclose(shared, other, rtol=1e-3)


@pytest.mark.parametrize('name', COMPONENTS)
def test_a_disk_is_thin_or_thick_by_its_type(name):
    galaxy = galaxy_parser.load(dict(components=[component_info(name)]))
    thick = name in THICK_COMPONENTS
    for spectral in (False, True):
        tracer = LinesTracer() if spectral else ContinuumTracer()
        assert galaxy.components()[0].needs_depth(
            View(spectral, tracer)) == thick


@pytest.mark.parametrize('rhtraits, message', [
    (..., "rhtraits: required; give it"),
    (None, "rhtraits: required; give it")])
@pytest.mark.parametrize('name', THICK_COMPONENTS)
def test_a_thick_disk_needs_height_traits(name, rhtraits, message):
    assert message in component_error(name, rhtraits=rhtraits)


@pytest.mark.parametrize('option, value', THICK_OPTIONS)
def test_a_thin_disk_takes_no_options_of_a_thick_disk(option, value):
    name = 'lines_smdisk_thin'
    message = component_error(name, **{option: value})
    assert (
        f"options of a thick disk (e.g. type: line_thick_disk), which a "
        f"thin disk does not take: '{option}'") in message


def test_a_thin_disk_takes_no_heights_but_its_equilibrium():
    # A thin disk takes one density height trait: its vertical
    # equilibrium, which it does not draw; see test_equilibrium
    message = component_error('lines_smdisk_thin', rhtraits=SECH2)
    assert "a thin disk takes one density height trait" in message


def test_a_lenient_thin_disk_leaves_out_the_options_of_a_thick_disk(caplog):
    component = component_info(
        'lines_smdisk_thin', dhtraits=dict(type='one'),
        zptraits=dict(type='nw_uniform', zmax=1))
    with strict_mode(False):
        galaxy = galaxy_parser.load(dict(components=[component]))
    dumped = galaxy.components()[0].dump()
    assert 'zptraits' not in dumped
    assert 'dhtraits' not in dumped
    assert "a thin disk does not take: 'dhtraits', 'zptraits'" \
        in caplog.text


@pytest.mark.parametrize('name', LINE_COMPONENTS)
def test_a_disk_of_lines_without_kinematics_is_still(name):
    # An image sees it; a spectral axis refuses it,
    # see test_component_types
    galaxy = galaxy_parser.load(dict(components=[
        component_info(name, vptraits=..., dptraits=...)]))
    assert not galaxy.components()[0].moves()


@pytest.mark.parametrize('name', COMPONENTS)
def test_a_component_has_the_light_or_the_dust_of_its_type(name):
    [component] = galaxy_parser.load(
        dict(components=[component_info(name)])).components()
    dust = name in DUST_COMPONENTS
    assert (component.light() is None) == dust
    assert (component.opacity() is not None) == dust


@pytest.mark.parametrize('option, value', [
    ('bands', ['sdss_r']), ('lines', ['halpha']),
    ('light', dict(type='continuum'))])
@pytest.mark.parametrize('name', DUST_COMPONENTS)
def test_dust_takes_no_light(name, option, value):
    # One density cannot be its light in a unit and the optical depth
    # of its dust: the dust is a component of its own
    message = component_error(name, **{option: value})
    assert f"unknown options: '{option}'" in message


@pytest.mark.parametrize('name', COMPONENTS)
def test_optional_traits_can_be_null(name):
    galaxy_parser.load(dict(components=[
        component_info(name, sptraits=None)]))


@pytest.mark.parametrize('name', ['lines_smdisk_thick', 'lines_mcdisk'])
def test_thick_disk_with_several_velocity_traits(name):
    # Rotation and radial motions, each with the default height trait.
    # The disk needs a height trait for each velocity trait to evaluate.
    from gbkfit.driver import DriverHost
    galaxy = galaxy_parser.load(dict(components=[component_info(
        name, vptraits=[ARCTAN, dict(type='nw_uniform', direction='rad')])]))
    assert {'vpt_vt', 'vpt2_vr'} <= set(galaxy.pdescs())
    params = {
        pname: np.ones(pdesc.size()) if pdesc.type() == 'vector' else 1.0
        for pname, pdesc in galaxy.pdescs().items()}
    scube = np.zeros((11, 16, 16), np.float32)
    grid = Grid((16, 16, 11), Coords(
        (1, 1, 10), (7.5, 7.5, 5), (0, 0, 0), 0), 2)
    spatial = grid.spatial()
    plan = galaxy.plan(
        SceneTarget(
            DriverHost(), spatial, grid.spectral(), np.float32,
            View(True, LinesTracer()), None, None), (0,),
        opacity_cubes(
            [galaxy], [(0,)], View(True, LinesTracer()), np.float32)[0],
        Depth(extent='legacy').axis(spatial, 0))
    plan.evaluate(params, {}, dict(scube=scube), PIXEL_CENTRES, None)
    assert scube.sum() > 0


def test_errors_have_paths():
    component = component_info('lines_smdisk_thick', vptraits=[
        ARCTAN, dict(type='nw_uniform', direction='rad', sampling='subringz')])
    assert load_error(component).startswith(
        "components[0].vptraits[1].sampling: must be")


@pytest.mark.parametrize('name, param, title', [
    ('dust_smdisk', 'rpt_a', 'Central optical depth (V)'),
    ('band_smdisk_thick', 'rpt_a', 'Central density')])
def test_the_amplitude_of_dust_is_an_optical_depth(name, param, title):
    galaxy = galaxy_parser.load(dict(components=[component_info(name)]))
    assert galaxy.pdescs()[param].title() == title


def test_at_most_max_traits_of_a_kind():
    # The native kernels take at most MAX_TRAITS traits of each kind
    from gbkfit.model.components._nodal import MAX_TRAITS
    message = component_error(
        'band_smdisk_thin', rptraits=[EXPONENTIAL] * (MAX_TRAITS + 1))
    assert f"rptraits: at most {MAX_TRAITS} traits are supported" in message


@pytest.mark.parametrize('trait, message', [
    (dict(type='nw_harmonic', order=-1), "order: must be at least 0"),
    (dict(type='nw_harmonic', order=1.5), "order: must be of type int"),
    (dict(type='mixture_gauss', nblobs=0), "nblobs: must be at least 1")])
def test_orders_and_blobs_are_checked(trait, message):
    # The kernels read the phases of the orders above 0, and the
    # parameters of each blob
    assert message in load_error(component_info(
        'band_smdisk_thin', rptraits=trait))


@pytest.mark.parametrize('zmax', [0, -1])
def test_zmax_must_be_a_positive_length(zmax):
    message = load_error(component_info(
        'band_smdisk_thick', rhtraits=dict(type='sech2', zmax=zmax)))
    assert "zmax: must be greater than 0" in message
