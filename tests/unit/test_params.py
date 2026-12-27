"""
Tests for the parameter descriptions (and the units of those of the
models), and the parsing of the keys and the expressions of parameter
properties. Their behaviour as a whole is tested in test_paramspace.py.
"""

import pathlib

import numpy as np
import pytest

import gbkfit
from gbkfit.params.expressions import Expression, InvalidExpressionError
from gbkfit.params.keys import InvalidKeyError, parse_key
from gbkfit.params.pdescs import (
    ParamScalarDesc, ParamVectorDesc, default_values, pdesc_parser)


def describe(pdesc):
    """The properties of a parameter description."""
    return (
        type(pdesc), pdesc.is_scalar(), pdesc.size(), pdesc.desc(),
        pdesc.valid_range().min, pdesc.valid_range().max)


def test_param_desc_scalar():
    pdesc = ParamScalarDesc(desc='description', min=-10)
    assert describe(pdesc) == (
        ParamScalarDesc, True, 1, 'description', -10, np.inf)
    # The dump leaves out the infinite bounds, and loads to the same
    # desc
    info = dict(type='scalar', desc='description', min=-10)
    assert pdesc.dump() == info
    assert describe(pdesc_parser.load(info)) == describe(pdesc)


def test_param_desc_vector():
    pdesc = ParamVectorDesc(5, desc='description', max=10)
    assert describe(pdesc) == (
        ParamVectorDesc, False, 5, 'description', -np.inf, 10)
    info = dict(type='vector', size=5, desc='description', max=10)
    assert pdesc.dump() == info
    assert describe(pdesc_parser.load(info)) == describe(pdesc)


def test_param_desc_default():
    # A typical value: dumped and loaded with the rest, and given for
    # each element of a vector by default_values (none for those without
    # one)
    pdesc = ParamScalarDesc(min=0, default=2)
    info = dict(type='scalar', min=0, default=2)
    assert pdesc.dump() == info
    assert pdesc_parser.load(info).default() == 2
    values = default_values(dict(
        s=pdesc, v=ParamVectorDesc(3, default=1), n=ParamScalarDesc()))
    assert list(values) == ['s', 'v']
    assert values['s'] == 2
    assert np.array_equal(values['v'], [1, 1, 1])


def test_param_desc_exclusive_bounds_and_period():
    # A scale length, above 0 (min 0 exclusive), and an azimuth, which
    # repeats every 360 degrees
    pdesc = ParamScalarDesc(min=0, min_exclusive=True, default=1)
    info = dict(type='scalar', min=0, min_exclusive=True, default=1)
    assert pdesc.dump() == info
    valid = pdesc_parser.load(info).valid_range()
    assert str(valid) == '(0, inf)'
    assert list(valid.contains([-1, 0, 1])) == [False, False, True]
    azimuth = ParamScalarDesc(unit='deg', period=360)
    assert azimuth.period() == 360 and azimuth.dump()['period'] == 360


@pytest.mark.parametrize('make, error, message', [
    (lambda: ParamVectorDesc(0), ValueError, "size: must be at least 1"),
    (lambda: ParamVectorDesc(-1), ValueError, "size: must be at least 1"),
    (lambda: ParamVectorDesc(1.5), TypeError, "size: must be of type int"),
    (lambda: ParamVectorDesc(True), TypeError, "size: must be of type int"),
    (lambda: ParamScalarDesc(min=1, max=0), ValueError,
     r"\[1, 0\], is empty"),
    (lambda: ParamScalarDesc(min=0, max=0, max_exclusive=True), ValueError,
     "is empty"),
    (lambda: ParamScalarDesc(min_exclusive=True), ValueError,
     "needs a min"),
    (lambda: ParamScalarDesc(min=0, default=-1), ValueError,
     "in its valid range"),
    (lambda: ParamScalarDesc(min=0, min_exclusive=True, default=0),
     ValueError, "in its valid range"),
    (lambda: ParamScalarDesc(period=0), ValueError, "must be finite and positive"),
    (lambda: ParamVectorDesc(2, default=np.nan), ValueError,
     "must be finite")],
    ids=['size_zero', 'size_negative', 'size_float', 'size_bool',
         'bounds_empty', 'bounds_empty_exclusive', 'exclusive_without_min',
         'default_below_min', 'default_at_exclusive_min', 'period_zero',
         'default_nan'])
def test_invalid_param_descs(make, error, message):
    with pytest.raises(error, match=message):
        make()


GOLDEN_DIR = pathlib.Path(__file__).parents[1] / 'data' / 'golden'

# Golden configurations of most kinds of parameters, each with those of
# its parameters that have no unit: the light of components whose
# emission has none (in the units of the data: the amplitudes of their
# density traits and light profiles, the flux of points), the mass per
# unit of that light, and the jitter of a noise of data of no unit
UNITLESS_PARAMS = dict(
    blobs_maps_selection={'rpt_a', 'rpt2_a', 'rpt3_a'},
    disk_cone_lines={'disk_rpt_a', 'cone_rpt_a'},
    dust_extinction_band=set(),
    equilibrium_heights_mond={'gas_rpt_a', 'mass_gas_upsilon'},
    lens_foreground={'rpt_a'},
    points_particles_band={'nucleus_flux'},
    profile_table_mass=set(),
    spiral_bar_flows={'gas_rpt_a'},
    stars_orbits={'stars_i0', 'mass_lum_upsilon'},
    upper_limits_fitted_noise={'rpt_a', 'halpha_noise_jitter_moment1'})


@pytest.mark.parametrize('case, unitless', UNITLESS_PARAMS.items())
def test_params_of_models_have_units(case, unitless):
    # Of the models and of the likelihoods
    description = gbkfit.describe(str(GOLDEN_DIR / case / 'config.yaml'))
    pdescs = description.group.pdescs() | description.likelihoods.pdescs()
    assert {name for name, pdesc in pdescs.items()
            if pdesc.unit() is None} == unitless


PDESCS = dict(a=ParamScalarDesc(), v=ParamVectorDesc(12))


@pytest.mark.parametrize('key, name, indices, element', [
    ('a', 'a', None, False),
    (' a ', 'a', None, False),
    ('v', 'v', range(12), False),
    ('v[0]', 'v', [0], True),
    ('v[-1]', 'v', [11], True),
    ('v [ 2 ]', 'v', [2], True),
    ('v[2:5]', 'v', [2, 3, 4], False),
    ('v[::4]', 'v', [0, 4, 8], False),
    ('v[1::10]', 'v', [1, 11], False),
    ('v[-2:]', 'v', [10, 11], False),
    ('v[::-5]', 'v', [11, 6, 1], False),
    ('v[[0, 5, -1]]', 'v', [0, 5, 11], False),
    ('v[[3]]', 'v', [3], False)])
def test_keys(key, name, indices, element):
    parsed = parse_key(key, PDESCS)
    assert parsed.name == name
    assert parsed.element == element
    if indices is None:
        assert parsed.indices is None
    else:
        np.testing.assert_array_equal(parsed.indices, list(indices))


def test_keys_of_unknown_parameters():
    assert parse_key('b', PDESCS) is None
    assert parse_key('b[0]', PDESCS) is None


@pytest.mark.parametrize('key, reason', [
    ('1a', "invalid syntax"),
    ('a b', "invalid syntax"),
    ('v.x', "invalid syntax"),
    ('v[0][1]', "invalid syntax"),
    ('a[0]', "scalar"),
    ('v[12]', "out of range"),
    ('v[[0, 12]]', "out of range"),
    ('v[1.5]', "integer constants"),
    ('v[a]', "integer constants"),
    ('v[[]]', "integer constants"),
    ('v[03]', "invalid syntax"),
    (3, "must be strings")])
def test_invalid_keys(key, reason):
    with pytest.raises(InvalidKeyError, match=reason):
        parse_key(key, PDESCS)


@pytest.mark.parametrize('source, value', [
    ('1 + 2 * 3 - 4 / 2 + 7 // 2 + 7 % 2 + 2 ** 3 + -1', 16),
    ('a * 2', 6),
    ('v[0] + v[-1]', 11),
    ('np.sum(v[1:3])', 3),
    ('np.pi', np.pi),
    ('np.linalg.norm(v[:2])', 1),
    ('abs(-a) + min(a, 1) + max(a, 1) + round(1.6) + len(v)', 21),
    ('sum([1, 2]) + sum((3, 4))', 10),
    ('1 if a > 2 else 0', 1),
    ('1 if a > 2 and a <= 3 or not a else 0', 1),
    ('np.mean(v, axis=0)', 5.5)])
def test_expressions(source, value):
    namespace = dict(a=3.0, v=np.arange(12.0))
    expression = Expression(source, PDESCS)
    assert expression.evaluate(namespace) == pytest.approx(value)


@pytest.mark.parametrize('source, reason', [
    ("__import__('os')", "__import__"),
    ("open('file')", "open"),
    ("a.__class__", "not allowed"),
    # numpy holds modules (e.g. os) and functions with files and state
    ("np.f2py.os.getcwd()", "cannot be called"),
    ("np.ndarray.__subclasses__()", "cannot be called"),
    ("np.sin.__class__", "not allowed"),
    ("np.add.reduce(v)", "cannot be called"),
    ("np.loadtxt", "not allowed"),
    ("np.vectorize(np.sin)", "cannot be called"),
    ("v.sum()", "cannot be called"),
    # out would write into a parameter, and where leaves values unset
    ("np.add(v, 1, out=v)", "keyword 'out'"),
    ("np.sin(v, where=v > 0)", "keyword 'where'"),
    ("'text'", "numbers"),
    ("True", "numbers"),
    ("lambda: 1", "not allowed"),
    ("[x for x in v]", "not allowed"),
    ("b + 1", "unknown name 'b'"),
    ("a[0]", "'a' is a scalar"),
    ("v[12]", "out of range"),
    ("a +", "not a valid expression")])
def test_invalid_expressions(source, reason):
    with pytest.raises(InvalidExpressionError, match=reason):
        Expression(source, PDESCS)


@pytest.mark.parametrize('source, reads', [
    ('1', {}),
    ('a', {'a': None}),
    ('v[0] + v[[2, 3]]', {'v': {0, 2, 3}}),
    ('v[1:3] + a', {'v': {1, 2}, 'a': None}),
    ('np.sum(v)', {'v': set(range(12))}),
    # An index that is not a constant can be any element
    ('v[np.int64(a)]', {'v': set(range(12)), 'a': None})])
def test_expression_reads(source, reads):
    assert Expression(source, PDESCS).reads == reads
