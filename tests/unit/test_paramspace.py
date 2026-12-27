"""
The behaviour of the parameters of the configurations: which elements
are free, tied and fixed, the values they evaluate to, and the errors.

Each case goes through the same path as a configuration file
(param_space_parser), or makes a ParamSpace in Python.
"""

import pickle
import re

import numpy as np
import pytest

from gbkfit.config import ConfigError, strict_mode
from gbkfit.config.errors import ConfigErrors
from gbkfit.params import (
    FreeElement, ParamEvaluationError, ParamFunctions, ParamKind,
    ParamModeIncrements, ParamModeOffsets, ParamScalarDesc, ParamSpace,
    ParamVectorDesc, Tied, Transformed, param_space_parser, renamed_expression,
    renamed_params)


def make_pdescs(**sizes):
    """Parameter descriptions: a scalar for None, else a vector."""
    return {
        name: ParamScalarDesc() if size is None else ParamVectorDesc(size)
        for name, size in sizes.items()}


def load_params(pdescs, properties, transforms=None):
    info = dict(properties=properties)
    if transforms:
        info['transforms'] = transforms
    return param_space_parser.load(info, pdescs=pdescs)


def evaluate(pdescs, properties, transforms=None):
    return load_params(pdescs, properties, transforms).evaluate()


def write_transforms(path, source):
    """Write a transforms function to a file, and return its config."""
    path.write_text(source)
    return dict(file=str(path), func='transforms')


S = None

# Evaluation: the parameters, their properties, and their values
EVALUATION_CASES = dict(
    scalar=(
        make_pdescs(a=S), {'a': 1.5},
        {'a': 1.5}),
    vector_from_number=(
        make_pdescs(v=3), {'v': 2},
        {'v': [2, 2, 2]}),
    vector_from_list=(
        make_pdescs(v=3), {'v': [1, 2, 3]},
        {'v': [1, 2, 3]}),
    elements=(
        make_pdescs(v=3), {'v[0]': 1, 'v[1]': 2, 'v[2]': 3},
        {'v': [1, 2, 3]}),
    negative_index_and_slice=(
        make_pdescs(v=3), {'v[-1]': 7, 'v[:-1]': [1, 2]},
        {'v': [1, 2, 7]}),
    slice_with_step=(
        make_pdescs(v=6), {'v[::2]': 1, 'v[1::2]': 2},
        {'v': [1, 2, 1, 2, 1, 2]}),
    slice_with_step_of_ten=(
        make_pdescs(v=12), {'v[::10]': 5, 'v[1:10]': 2, 'v[11]': 3},
        {'v': [5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 3]}),
    index_list=(
        make_pdescs(v=4), {'v[[0, 2]]': 1, 'v[[1, 3]]': 'v[0] + 5'},
        {'v': [1, 6, 1, 6]}),
    white_space_in_keys=(
        make_pdescs(a=S, v=2), {'a ': 1, 'v[ 0 ]': 2, 'v [1]': 3},
        {'a': 1, 'v': [2, 3]}),
    expression=(
        make_pdescs(a=S, b=S), {'a': 1, 'b': 'a + 1'},
        {'a': 1, 'b': 2}),
    expressions_in_any_order=(
        make_pdescs(a=S, b=S, c=S), {'c': 'a + b', 'a': 1, 'b': '1 + 1'},
        {'a': 1, 'b': 2, 'c': 3}),
    expressions_between_elements=(
        make_pdescs(v=3),
        {'v[0]': 1, 'v[1]': 'v[0] + 1', 'v[2]': 'v[1] * 10'},
        {'v': [1, 2, 20]}),
    scalar_expression_for_vector=(
        make_pdescs(a=S, v=3), {'a': 2, 'v': 'a * 2'},
        {'a': 2, 'v': [4, 4, 4]}),
    vector_expression=(
        make_pdescs(a=S, v=3), {'a': 2, 'v': 'a * np.arange(3)'},
        {'a': 2, 'v': [0, 2, 4]}),
    list_of_numbers_and_expressions=(
        make_pdescs(a=S, v=3), {'a': 2, 'v': [1, 'a', 'a * 3']},
        {'a': 2, 'v': [1, 2, 6]}),
    expression_of_vector=(
        make_pdescs(a=S, v=3), {'v': [1, 2, 3], 'a': 'np.sum(v)'},
        {'a': 6, 'v': [1, 2, 3]}),
    expression_of_slice=(
        make_pdescs(a=S, v=4), {'v': [1, 2, 3, 4], 'a': 'np.sum(v[1:3])'},
        {'a': 5, 'v': [1, 2, 3, 4]}),
    expression_with_numpy=(
        make_pdescs(a=S, b=S),
        {'a': 1, 'b': 'np.degrees(np.arctan(a)) + abs(-1)'},
        {'a': 1, 'b': 46}),
    value_of_fitting_properties=(
        make_pdescs(a=S, v=2),
        {'a': {'value': 1, 'min': 0, 'max': 2}, 'v': [{'value': 4}, 3]},
        {'a': 1, 'v': [4, 3]}),
    spread_fitting_properties=(
        make_pdescs(v=3), {'v': {'*value': [1, 2, 3], 'min': 0}},
        {'v': [1, 2, 3]}),
)


@pytest.mark.parametrize(
    'pdescs, properties, desired',
    EVALUATION_CASES.values(), ids=EVALUATION_CASES)
def test_evaluation(pdescs, properties, desired):
    values = evaluate(pdescs, properties)
    assert values.keys() == desired.keys()
    for name, value in desired.items():
        np.testing.assert_array_equal(values[name], value, err_msg=name)


def test_transforms(tmp_path):
    # Parameters set to None are tied by a user function
    transforms = write_transforms(
        tmp_path / 'transforms.py',
        "def transforms(params):\n"
        "    params['b'] = 2 * params['a']\n"
        "    params['v'][1:] = params['v'][0] * np.array([2, 3])\n"
        "\n"
        "import numpy as np\n")
    pdescs = make_pdescs(a=S, b=S, v=3)
    properties = {'a': 3, 'b': None, 'v[0]': 1, 'v[1:]': None}
    values = evaluate(pdescs, properties, transforms)
    assert values['a'] == 3
    assert values['b'] == 6
    np.testing.assert_array_equal(values['v'], [1, 2, 3])


def test_dump_keeps_the_transforms(tmp_path):
    transforms = write_transforms(
        tmp_path / 'transforms.py',
        "def transforms(params):\n"
        "    params['b'] = 2 * params['a']\n")
    pdescs = make_pdescs(a=S, b=S)
    info = load_params(pdescs, {'a': 3, 'b': None}, transforms).dump()
    assert info == dict(properties={'a': 3, 'b': None}, transforms=transforms)
    assert param_space_parser.load(info, pdescs=pdescs).evaluate()['b'] == 6
    # A function that is not at the top level of a file cannot be dumped
    params = ParamSpace.from_properties(
        pdescs, {'a': 3, 'b': None}, transforms=lambda p: p.update(b=1))
    with pytest.raises(TypeError, match="cannot be dumped"):
        params.dump()


def test_dump_gives_prior_objects_as_configurations():
    # Python callers can give a Prior object; result.json needs its
    # configuration, which loads back
    import json
    from gbkfit.params import PriorGauss
    pdescs = make_pdescs(a=S, v=2)
    params = ParamSpace.from_properties(pdescs, {
        'a': dict(value=1, prior=PriorGauss(1, 2)),
        'v': [dict(value=0, prior=PriorGauss(0, 1)), 2]})
    info = json.loads(json.dumps(params.dump()))
    assert info['properties']['a']['prior'] == dict(type='gauss', mean=1, std=2)
    loaded = param_space_parser.load(info, pdescs=pdescs)
    assert loaded.dump() == info


def test_the_schema_of_configurations_has_the_options_that_load_reads():
    # The schema of the section 'params' was kept apart, in setup
    import inspect
    from gbkfit.params import ParamSpaceConfig
    given = {'pdescs', 'constants', 'function_names'}
    options = inspect.signature(ParamSpace.from_properties).parameters
    assert set(ParamSpaceConfig._fields) == set(options) - given
    pdescs = make_pdescs(a=S, v=2)
    info = dict(properties=dict(a=1, v=2), modes=dict(v=dict(
        type='offsets')), priors=[], derived=dict(d='a + 1'))
    assert set(param_space_parser.load(info, pdescs=pdescs).dump()) <= set(
        ParamSpaceConfig._fields)


def test_free_elements_without_bounds_have_those_of_their_parameters():
    pdescs = dict(
        a=ParamScalarDesc(), s=ParamScalarDesc(min=0, min_exclusive=True),
        i=ParamScalarDesc(min=0, max=90), g=ParamScalarDesc(min=0),
        v=ParamVectorDesc(2, min=0))
    params = ParamSpace.from_properties(
        pdescs, dict(
            a=dict(value=1), s=dict(value=1), i=dict(value=45, max=60),
            g=dict(value=1, prior=dict(type='gauss', mean=0, std=1)),
            v=dict(value=-1)),
        modes=dict(v=ParamModeOffsets()))
    bounds = {
        name: (free.minimum(), free.maximum())
        for name, free in params.free_elements().items()}
    assert bounds == {
        'a': (-np.inf, np.inf), 's': (0, np.inf), 'i': (0, 60),
        'g': (0, np.inf),
        # Of a mode: its values are coded
        'v[0]': (-np.inf, np.inf), 'v[1]': (-np.inf, np.inf)}
    # What is given stays as given
    assert params.free_properties()['i'] == dict(value=45, max=60)
    assert params.dump()['properties']['s'] == dict(value=1)


@pytest.mark.parametrize('given, path, pattern', [
    (-1, [], r"'s' is -1.0, outside its valid range \(0, 10\]"),
    (dict(value=0), ['value'],
     r"'s' starts at 0.0, outside its valid range \(0, 10\]"),
    (dict(min=12), ['min'], r"'s', of valid range \(0, 10\]"),
    (dict(max=0), ['max'], r"'s', of valid range \(0, 10\]"),
    (dict(prior=dict(type='uniform', min=20, max=30)), ['prior'],
     r"'s', of valid range \(0, 10\]")])
def test_elements_outside_the_valid_range_are_refused(given, path, pattern):
    pdescs = dict(s=ParamScalarDesc(min=0, max=10, min_exclusive=True))
    with pytest.raises(ConfigError, match=pattern) as info:
        ParamSpace.from_properties(pdescs, dict(s=given))
    assert info.value.config_path == ['properties', 's', *path]


def test_each_element_outside_the_valid_range_is_a_problem():
    pdescs = dict(a=ParamScalarDesc(min=0), v=ParamVectorDesc(2, max=1))
    with pytest.raises(ConfigErrors) as info:
        ParamSpace.from_properties(
            pdescs, {'a': -1, 'v[0]': 0, 'v[1]': dict(value=2)})
    assert [e.config_path for e in info.value.exceptions] == [
        ['properties', 'a'], ['properties', 'v[1]', 'value']]
    # Those of one key together
    with pytest.raises(ConfigError, match=r"'v\[0\]' is 2.*1 more element"):
        ParamSpace.from_properties(pdescs, dict(a=1, v=2))


def test_element_values():
    pdescs = make_pdescs(a=S, v=2)
    params = load_params(pdescs, {'a': 1, 'v': 'a + np.arange(2)'})
    values = params.evaluate()
    assert params.element_values(values) == {'a': 1, 'v[0]': 1, 'v[1]': 2}


# Evaluation errors: the parameters, their properties, and a pattern the
# error message must contain (which names the problem)
ERROR_CASES = dict(
    missing_parameter=(
        make_pdescs(a=S, b=S), {'a': 1},
        r"properties\.b: no value; give it one"),
    bad_key=(
        make_pdescs(a=S), {'a': 1, '1a': 2},
        r"properties\.1a: "),
    scalar_with_subscript=(
        make_pdescs(a=S, b=S), {'a': 1, 'b[0]': 2},
        r"properties\.b\[0\]: "),
    index_out_of_range=(
        make_pdescs(v=3), {'v[:2]': 1, 'v[3]': 2},
        r"properties\.v\[3\]: "),
    repeated_element=(
        make_pdescs(v=3), {'v': 1, 'v[0]': 2},
        r"'v\[0\]'"),
    list_of_wrong_length=(
        make_pdescs(v=3), {'v': [1, 2]},
        r"properties\.v: a list of 2 values for 3 elements"),
    expression_syntax=(
        make_pdescs(a=S, b=S), {'a': 1, 'b': 'a +'},
        r"properties\.b: it is not a valid expression"),
    expression_with_subscript_of_scalar=(
        make_pdescs(a=S, b=S, c=S), {'a': 1, 'b': 'a + 1', 'c': 'b[0]'},
        r"b\[0\]"),
    expression_with_unknown_name=(
        make_pdescs(a=S), {'a': 'zzz + 1'},
        r"zzz"),
    expression_cycle=(
        make_pdescs(a=S, b=S), {'a': 'b', 'b': 'a'},
        r"(?i)circular|cycle"),
    expression_not_finite=(
        make_pdescs(a=S, b=S), {'a': 0, 'b': 'np.log(a)'},
        r"finite"),
    expression_of_wrong_size=(
        make_pdescs(v=3), {'v': 'np.arange(2)'},
        r"size 2.*size 3"),
    vector_expression_for_scalar=(
        make_pdescs(a=S), {'a': 'np.arange(2)'},
        r"scalar"),
    boolean_value=(
        make_pdescs(a=S), {'a': True},
        r"properties\.a: True is not a number"),
    none_without_transforms=(
        make_pdescs(a=S), {'a': None},
        r"None"),
    fitting_properties_without_value=(
        make_pdescs(a=S), {'a': {'min': 0}},
        r"'a'"),
    python_beyond_numpy=(
        make_pdescs(a=S), {'a': "__import__('os').getpid() * 0"},
        r"__import__"),
    expression_writing_into_a_parameter=(
        make_pdescs(a=S, v=3),
        {'v': [1, 2, 3], 'a': 'np.add(v, 10, out=v)[0]'},
        r"keyword 'out'"),
    subscript_of_a_prefixed_scalar=(
        make_pdescs(hi_a=S, b=S), {'hi_a': 1, 'b': 'hi_a[0]'},
        r"'hi_a' is a scalar"),
    name_of_a_builtin=(
        make_pdescs(max=S), {'max': 1},
        r"'max' has an invalid name: expressions use it"),
    name_of_a_keyword=(
        make_pdescs(**{'lambda': S}), {'lambda': 1},
        r"'lambda' has an invalid name: it is a Python keyword"),
    key_that_is_not_a_string=(
        make_pdescs(a=S), {'a': 1, 3: 2},
        r"keys must be strings"),
)


@pytest.mark.parametrize(
    'pdescs, properties, pattern',
    ERROR_CASES.values(), ids=ERROR_CASES)
def test_evaluation_error(pdescs, properties, pattern):
    with pytest.raises(Exception) as error:
        evaluate(pdescs, properties)
    assert re.search(pattern, str(error.value))


def test_expressions_and_transforms_are_exclusive(tmp_path):
    transforms = write_transforms(
        tmp_path / 'transforms.py',
        "def transforms(params):\n"
        "    params['c'] = 1\n")
    pdescs = make_pdescs(a=S, b=S, c=S)
    with pytest.raises(Exception, match="mutually exclusive"):
        evaluate(pdescs, {'a': 1, 'b': 'a', 'c': None}, transforms)


# The parameters and properties of a fit, with free parameters (their
# properties are dicts), tied parameters and fixed parameters
FIT_PDESCS = make_pdescs(a=S, b=S, c=S, v=3, w=2)

FIT_PROPERTIES = {
    'a': 1,
    'b': 'a * 2',
    'c': {'value': 1, 'min': 0, 'max': 2},
    'v': [{'value': 1}, 'v[0] * 2', 3],
    'w': {'*value': [1, 2], 'max': 5}}


def test_fit_classification():
    params = ParamSpace.from_properties(FIT_PDESCS, FIT_PROPERTIES)
    assert params.kinds() == {
        'a': ParamKind.FIXED, 'b': ParamKind.TIED, 'c': ParamKind.FREE,
        'v[0]': ParamKind.FREE, 'v[1]': ParamKind.TIED,
        'v[2]': ParamKind.FIXED, 'w[0]': ParamKind.FREE,
        'w[1]': ParamKind.FREE}
    assert params.free_properties() == {
        'c': {'value': 1, 'min': 0, 'max': 2},
        'v[0]': {'value': 1},
        'w[0]': {'value': 1, 'max': 5},
        'w[1]': {'value': 2, 'max': 5}}


def test_fit_evaluation():
    params = ParamSpace.from_properties(FIT_PDESCS, FIT_PROPERTIES)
    values = params.evaluate({'c': 1.5, 'v[0]': 2, 'w[0]': 3, 'w[1]': 4})
    assert values['a'] == 1
    assert values['b'] == 2
    assert values['c'] == 1.5
    np.testing.assert_array_equal(values['v'], [2, 4, 3])
    np.testing.assert_array_equal(values['w'], [3, 4])


@pytest.mark.parametrize('free, pattern', [
    ({'v[0]': 2, 'w[0]': 3, 'w[1]': 4}, r"'c'"),
    ({'a': 1, 'c': 1.5, 'v[0]': 2, 'w[0]': 3, 'w[1]': 4}, r"'a'")])
def test_fit_evaluation_needs_the_free_parameters(free, pattern):
    # Every free parameter must be given, and only those
    params = ParamSpace.from_properties(FIT_PDESCS, FIT_PROPERTIES)
    with pytest.raises(ValueError) as error:
        params.evaluate(free)
    assert re.search(pattern, str(error.value))


def test_evaluation_does_not_keep_state():
    # The values returned are new arrays, and changing them does not
    # change the next evaluation
    params = ParamSpace.from_properties(FIT_PDESCS, FIT_PROPERTIES)
    free = {'c': 1.5, 'v[0]': 2, 'w[0]': 3, 'w[1]': 4}
    first = params.evaluate(free)
    first['v'][:] = -1
    second = params.evaluate(free)
    np.testing.assert_array_equal(second['v'], [2, 4, 3])


def test_constants():
    # Expressions can use constants (e.g. the radial nodes of a disk)
    space = ParamSpace.from_properties(
        make_pdescs(v=3), {'v': 'rnodes * 2'},
        constants=dict(rnodes=[0, 1, 2]))
    np.testing.assert_array_equal(space.evaluate()['v'], [0, 2, 4])


def test_constants_cannot_have_the_names_of_parameters():
    with pytest.raises(ConfigError, match="constants cannot have the names"):
        ParamSpace.from_properties(
            make_pdescs(a=S), {'a': 1}, constants=dict(a=1))


def test_unknown_parameters_are_errors_or_ignored_in_lenient_mode():
    properties = {'a': 1, 'old': 2, 'old[0]': 3}
    with pytest.raises(Exception, match=r"unknown parameters: 'old'"):
        ParamSpace.from_properties(make_pdescs(a=S), properties)
    with strict_mode(False):
        assert evaluate(make_pdescs(a=S), properties) == {'a': 1}


def load_moded_params(properties, modes):
    """The params of a vector v of 4 elements and scalars s and t."""
    return param_space_parser.load(
        dict(properties=properties, modes=modes),
        pdescs=make_pdescs(v=4, s=None, t=None))


@pytest.mark.parametrize('mode, expected', [
    # Each element an offset from the value at the origin
    (dict(type='offsets', origin=1), [3, 2, 5, 6]),
    # Each element an increment over its neighbour towards the origin
    (dict(type='increments', origin=1), [3, 2, 5, 9])])
def test_modes_decode_the_values(mode, expected):
    properties = dict(v=[1, 2, 3, 4], s=0, t=0)
    params = load_moded_params(properties, dict(v=mode))
    np.testing.assert_array_equal(params.evaluate()['v'], expected)
    # The dump has the modes, and loads to the same values
    info = params.dump()
    assert info['modes'] == dict(v=mode)
    reloaded = param_space_parser.load(
        info, pdescs=make_pdescs(v=4, s=None, t=None))
    np.testing.assert_array_equal(reloaded.evaluate()['v'], expected)


def test_expressions_read_the_decoded_values():
    # The elements of v are coded, one of them tied to s, and the
    # expression of t reads the decoded values of v
    params = load_moded_params(
        dict(v=[10, 1, 2, 's * 3'], s=1, t='v[3]'),
        dict(v=dict(type='offsets')))
    values = params.evaluate()
    np.testing.assert_array_equal(values['v'], [10, 11, 12, 13])
    assert values['t'] == 13


@pytest.mark.parametrize('properties, modes, pattern', [
    (dict(), dict(s=dict(type='offsets')), "only vector parameters"),
    (dict(), dict(w=dict(type='offsets')), "modes.w: no parameter has this name"),
    (dict(), dict(v=dict(type='offsets', origin=4)),
     "an index of the 4 elements"),
    (dict(), dict(v=dict(type='offsets', origin=1.5)),
     "origin: must be of type int"),
    # An element of v cannot read v, whose decoded values need it
    (dict(v=[1, 2, 3, 'v[0]']), dict(v=dict(type='offsets')),
     "in a cycle: the mode of 'v'")])
def test_mode_errors(properties, modes, pattern):
    with pytest.raises(Exception, match=pattern):
        load_moded_params(dict(v=[1, 2, 3, 4], s=0, t=0) | properties, modes)


SOLVE = dict(type='gauss', mean=1, std=0.5, min=0)


def test_solved_elements_take_their_values_without_data_or_given():
    pdescs = dict(
        s=ParamScalarDesc(min=0), v=ParamVectorDesc(3, min=0))
    params = load_params(pdescs, {
        's': dict(solve=SOLVE),
        'v[:2]': dict(solve=SOLVE | dict(mean=-1)),
        'v[2]': 2})
    assert params.kinds() == {
        's': ParamKind.SOLVED, 'v[0]': ParamKind.SOLVED,
        'v[1]': ParamKind.SOLVED, 'v[2]': ParamKind.FIXED}
    solves = params.solves()
    assert list(solves) == ['s', 'v[0]', 'v[1]']
    assert solves['v[0]'] is solves['v[1]']
    assert params.free_properties() == {}
    # Without data, the mean, or the minimum below it
    values = params.evaluate()
    assert values['s'] == 1
    np.testing.assert_array_equal(values['v'], [0, 0, 2])
    values = params.evaluate(solved={'s': 1.5, 'v[1]': 0.5})
    assert values['s'] == 1.5
    np.testing.assert_array_equal(values['v'], [0, 0.5, 2])
    with pytest.raises(ValueError, match=r"not solved: \['v\[2\]'\]"):
        params.evaluate(solved={'v[2]': 1})
    assert load_params(pdescs, params.dump()['properties']).kinds() \
        == params.kinds()


@pytest.mark.parametrize('properties, modes, pattern', [
    (dict(s=dict(solve=SOLVE, value=1)), {}, r"its 'solve' alone"),
    (dict(s=dict(solve=dict(type='gauss', mean=1, std=0))), {},
     "std: must be greater than 0"),
    (dict(s=dict(solve=SOLVE | dict(min=-1))), {},
     r"gives values in \[-1.0, inf\], outside its valid range"),
    (dict(s=dict(solve=dict(type='gauss', mean=1, std=1))), {},
     "outside its valid range"),
    (dict(v=dict(solve=SOLVE)), dict(v=dict(type='offsets')),
     "a parameter with solved elements cannot have a mode"),
    (dict(t='s * 2'), {},
     r"properties\.t: it reads \['s'\], which have solved elements")])
def test_solved_elements_refused(properties, modes, pattern):
    pdescs = dict(
        s=ParamScalarDesc(min=0), t=ParamScalarDesc(),
        v=ParamVectorDesc(3, min=0))
    info = dict(
        properties=dict(s=dict(solve=SOLVE), t=1, v=1) | properties,
        modes=modes)
    with pytest.raises((ConfigError, ValueError), match=pattern):
        param_space_parser.load(info, pdescs=pdescs)


def test_expressions_cannot_read_solved_elements():
    params = load_params(
        dict(s=ParamScalarDesc(min=0)), dict(s=dict(solve=SOLVE)))
    with pytest.raises(ValueError, match="it has solved elements"):
        params.expression('s * 2')


def test_error_types():
    # Invalid properties are configuration errors; failed evaluations
    # are evaluation errors
    with pytest.raises(ConfigError, match="no value"):
        ParamSpace.from_properties(make_pdescs(a=S), {})
    space = ParamSpace.from_properties(
        make_pdescs(a=S, b=S), {'a': 1, 'b': 'np.inf * a'})
    with pytest.raises(ParamEvaluationError, match="finite"):
        space.evaluate()


def test_valid_ranges():
    pdescs = dict(
        s=ParamScalarDesc(min=0),
        v=ParamVectorDesc(3, min=0, max=1))
    # A fixed value outside its range is a configuration error
    with pytest.raises(ConfigError, match=r"'v\[1\]' is 2.0, outside"):
        ParamSpace.from_properties(pdescs, {'s': 1, 'v': [0, 2, 1]})
    # An evaluated one fails its evaluation
    space = ParamSpace.from_properties(
        pdescs, {'s': {'value': 1}, 'v': 's * 0.5'})
    space.evaluate()
    with pytest.raises(ParamEvaluationError, match=r"'s' is -1.0"):
        space.evaluate({'s': -1})
    # The values of a parameter with a mode are checked once decoded
    space = ParamSpace.from_properties(
        pdescs, {'s': 1, 'v': [0.5, 0.2, 0.7]},
        modes=dict(v=ParamModeOffsets()))
    with pytest.raises(ParamEvaluationError, match=r"'v\[2\]' is 1.2"):
        space.evaluate()


def test_with_values_starts_the_free_elements_there():
    # E.g. at the solution of a fit, to start another one: through
    # every form of key, leaving the fixed and tied elements alone
    pdescs = make_pdescs(a=None, b=None, v=4, w=3)
    params = ParamSpace.from_properties(pdescs, {
        'a': dict(value=1, min=0, max=5),
        'b': 'a * 2',
        'v[0]': dict(value=2),
        'v[1:]': {'value': 0, '*min': [-1, -2, -3]},
        'w': [dict(value=1), 7.0, 'w[0] + 1']})
    start = params.with_values(
        {'a': 3, 'b': 99, 'v[0]': 5, 'v[1]': 6, 'v[2]': 7, 'v[3]': 8,
         'w[0]': 4, 'w[1]': 99})
    values = start.evaluate()
    assert (values['a'], values['b']) == (3, 6)
    np.testing.assert_array_equal(values['v'], [5, 6, 7, 8])
    np.testing.assert_array_equal(values['w'], [4, 7, 5])
    # The other properties stay (the bounds, and those of the elements)
    properties = start.dump()['properties']
    assert properties['a'] == dict(value=3, min=0, max=5)
    assert properties['v[1:]'] == {
        '*min': [-1, -2, -3], '*value': [6, 7, 8]}
    assert start.free_properties()['v[3]'] == dict(value=8, min=-3)


@pytest.mark.parametrize('mode', [
    ParamModeOffsets(origin=1), ParamModeIncrements(origin=2)])
def test_with_values_codes_the_values_of_parameters_with_a_mode(mode):
    pdescs = make_pdescs(v=4)
    params = ParamSpace.from_properties(
        pdescs, {'v': {'*value': [1, 2, 3, 4]}},
        modes=dict(v=mode))
    decoded = [10, 12, 15, 11]
    start = params.with_values(
        {f'v[{i}]': value for i, value in enumerate(decoded)})
    np.testing.assert_allclose(start.evaluate()['v'], decoded)
    with pytest.raises(ValueError, match="give all its values"):
        params.with_values({'v[0]': 10})


class Functions(ParamFunctions):
    """
    Functions of a model: vcirc(R) = a R, of the parameter a, and the
    number G = 2; they count their bindings.
    """

    def __init__(self):
        self.nbinds = 0

    def names(self):
        return ('vcirc', 'G')

    def bind(self, values):
        self.nbinds += 1
        return dict(vcirc=lambda R: values['a'] * np.asarray(R), G=2.0)


def derived_params(derived, properties=None):
    """
    Parameters a and b, with derived values that can call the functions
    of Functions.
    """
    return param_space_parser.load(
        dict(properties=properties or dict(a=3, b={'value': 2}),
             derived=derived),
        pdescs=make_pdescs(a=S, b=S), function_names=Functions().names())


def test_derived_values():
    # Each derived value reads the functions, and those before it; only
    # those wanted are evaluated, with those they read, and the
    # functions are bound only for those that use them (and needed only
    # then)
    functions = Functions()
    params = derived_params(dict(
        v='vcirc(2 * b)', m='v ** 2 / G', c='a + 1',
        vs='vcirc(np.array([1, 2]))'))
    values = params.evaluate()
    derived = params.derived_values(values, functions)
    np.testing.assert_array_equal(derived.pop('vs'), [3, 6])
    assert derived == dict(v=12, m=72, c=4)
    assert params.derived_values(values, functions, ['m']) == dict(v=12, m=72)
    assert functions.nbinds == 2
    assert params.derived_values(values, names=['c']) == dict(c=4)
    with pytest.raises(ValueError, match=r"\['m', 'v'\] call functions"):
        params.derived_values(values, names=['m'])
    dumped = params.dump()
    assert dumped['derived'] == params.derived()
    assert params.with_values(dict(b=1)).derived_values(
        params.evaluate([1]), functions, ['v']) == dict(v=6)


@pytest.mark.parametrize('derived, properties, message', [
    (dict(v='vcirc(b)'), dict(a=3, b='v'),
     "'v' cannot be read here: it is a derived value"),
    (dict(v='vcirc(b)'), dict(a=3, b='vcirc(1)'),
     "'vcirc' cannot be read here: it is a function of the models"),
    (dict(m='v * 2', v='vcirc(b)'), None,
     "'v' cannot be read here: derived values can read only those before"),
    (dict(a='vcirc(b)'), None,
     "derived.a: a derived value cannot have the name of a parameter"),
    (dict(v=1), None, "derived.v: a derived value must be an expression"),
    (dict(v='unknown(b)'), None, "'unknown' cannot be called"),
])
def test_derived_values_refused(derived, properties, message):
    with pytest.raises(ConfigError, match=re.escape(message)):
        derived_params(derived, properties)


def test_expressions_read_derived_values():
    # As the priors on several parameters: not the functions, and the
    # derived values they read must be finite
    params = derived_params(dict(v='vcirc(b)', w='v * np.nan'))
    values = params.evaluate()
    np.testing.assert_array_equal(
        params.expression('v / 2', Functions())(values), [3])
    with pytest.raises(ValueError, match='derive a value with it'):
        params.expression('vcirc(1)')
    with pytest.raises(ParamEvaluationError, match="'w' is nan"):
        params.expression('w', Functions())(values)


def test_failed_derived_value():
    params = derived_params(dict(v='vcirc(b)[3]'))
    with pytest.raises(ParamEvaluationError, match="derived value 'v'"):
        params.derived_values(params.evaluate(), Functions())


def test_parameters_and_derived_values_have_units():
    # A label of their values, which stay plain numbers in it
    from gbkfit.params import ParamScalarDesc, ParamSpace
    params = ParamSpace.from_properties(
        dict(v=ParamScalarDesc(unit='km/s'), q=ParamScalarDesc()),
        dict(v=200.0, q=0.5),
        derived=dict(w='2 * v', z=dict(expr='v / 2', unit='km/s')))
    assert [params.unit(name) for name in ('v', 'v[0]', 'q', 'w', 'z')] \
        == ['km / s', 'km / s', None, None, 'km / s']
    assert params.derived_values(params.evaluate())['z'] == 100
    assert params.dump()['derived'] == dict(
        w='2 * v', z=dict(expr='v / 2', unit='km s-1'))
    with pytest.raises(ValueError, match="must be a unit"):
        ParamScalarDesc(unit='km per s')


def test_copies_evaluate_as_the_originals(tmp_path):
    # A copy for another process (a pickle) has all the parts of the
    # parameters: ties, modes, solved elements, joint priors and derived
    # values; or a transforms function of a file
    transforms = write_transforms(
        tmp_path / 'transforms.py',
        "def transforms(params):\n"
        "    params['b'] = 2 * params['a']\n")
    transformed = load_params(
        make_pdescs(a=S, b=S), {'a': {'value': 3}, 'b': None}, transforms)
    tied = param_space_parser.load(dict(
        properties=dict(
            v=[10, {'value': 1}, 2, 's * 3'], s=1, t='v[3]',
            u=dict(solve=SOLVE)),
        modes=dict(v=dict(type='offsets', origin=0)),
        priors=[dict(type='gauss', expr='t', mean=40, std=5)],
        derived=dict(d='t + v[1]')),
        pdescs=make_pdescs(v=4, s=S, t=S, u=S))
    for params in (transformed, tied):
        copy = pickle.loads(pickle.dumps(params))
        assert copy.dump() == params.dump()
        values, copied = params.evaluate([2]), copy.evaluate([2])
        assert copied.keys() == values.keys()
        for name, value in values.items():
            np.testing.assert_array_equal(copied[name], value, err_msg=name)
        assert copy.derived_values(copied) == params.derived_values(values)
        assert [p.residuals(copy)(copied) for p in copy.priors()] \
            == [p.residuals(params)(values) for p in params.priors()]


def test_elements_in_python():
    # What a configuration gives as properties, as the elements they are
    pdescs = make_pdescs(a=S, v=3)
    params = ParamSpace(pdescs, {
        'a': FreeElement(value=1, min=0, max=2),
        'v': [5.0, Tied('a * 2'), Tied('a')]})
    values = params.evaluate({'a': 1.5})
    np.testing.assert_array_equal(values['v'], [5, 3, 1.5])
    assert params.kinds() == {
        'a': ParamKind.FREE, 'v[0]': ParamKind.FIXED,
        'v[1]': ParamKind.TIED, 'v[2]': ParamKind.TIED}
    transformed = ParamSpace(
        make_pdescs(a=S, t=S), {'a': 1.0, 't': Transformed()},
        transforms=lambda values: values.update(t=values['a'] + 1))
    assert transformed.evaluate()['t'] == 2


def test_invalid_elements_in_python_are_value_errors():
    # And the same problems in properties are mistakes of a
    # configuration
    pdescs = make_pdescs(a=S, b=S)
    with pytest.raises(ValueError, match="not a valid expression") as error:
        ParamSpace(pdescs, {'a': Tied('nonsense +'), 'b': 1})
    assert not isinstance(error.value, ConfigError)
    with pytest.raises(ValueError, match="no value"):
        ParamSpace(pdescs, {'a': 1})
    with pytest.raises(ConfigError, match="not a valid expression"):
        ParamSpace.from_properties(pdescs, {'a': 'nonsense +', 'b': 1})


def test_each_problem_is_at_its_parameter():
    # And at its option, where it is of one; the elements of a parameter
    # without a value are one problem of it
    pdescs = make_pdescs(b=S, v=3, w=2) | dict(a=ParamScalarDesc(min=0))
    with pytest.raises(ExceptionGroup) as errors:
        ParamSpace.from_properties(pdescs, {
            'a': dict(value=-1, min=-3, max=2), 'b': 'zzz + 1', 'v[0]': 1})
    found = {
        tuple(e.config_path): str(e).partition(': ')[2]
        for e in errors.value.exceptions}
    assert found.keys() == {
        ('properties', 'a', 'value'), ('properties', 'b'),
        ('properties', 'v'), ('properties', 'w')}
    assert "unknown name 'zzz'" in found['properties', 'b']
    assert found['properties', 'v'] == \
        "'v[1]' has no value; give it one (and 1 more element)"


def test_options_spread_over_elements_dump_as_given():
    # Each element its own free element, in Python
    pdescs = make_pdescs(v=3)
    properties = {'v': {'*value': [1, 2, 3], '*min': [0, -1, -2], 'max': 5}}
    params = ParamSpace.from_properties(pdescs, properties)
    assert params.elements()['v'] == [
        FreeElement(value=1, min=0, max=5),
        FreeElement(value=2, min=-1, max=5),
        FreeElement(value=3, min=-2, max=5)]
    assert params.dump()['properties'] == {
        'v': {'*value': [1, 2, 3], '*min': [0, -1, -2], 'max': 5}}


def test_parameters_are_renamed_in_keys_and_expressions():
    params = dict(
        properties={
            'posa': [30, 'posa[0] + 1'], 'incl': 'posa[0] * 2',
            'vsys[0]': 10, 'disk_posa': 'np.sin(posa[0])'},
        modes=dict(posa=dict(type='offsets', origin=0)),
        derived=dict(
            warp='posa[-1] - posa[0]', ratio=dict(expr='posa[0]', unit='')),
        priors=[dict(type='smooth', expr='posa', order=2, std=1,
                     positions='rnodes')])
    names = dict(posa='gas_posa', vsys='gas_vsys', rnodes='gas_rnodes')
    renamed = renamed_params(params, names)
    assert renamed == dict(
        properties={
            'gas_posa': [30, 'gas_posa[0] + 1'], 'incl': 'gas_posa[0] * 2',
            'gas_vsys[0]': 10, 'disk_posa': 'np.sin(gas_posa[0])'},
        modes=dict(gas_posa=dict(type='offsets', origin=0)),
        derived=dict(
            warp='gas_posa[-1] - gas_posa[0]',
            ratio=dict(expr='gas_posa[0]', unit='')),
        priors=[dict(type='smooth', expr='gas_posa', order=2, std=1,
                     positions='gas_rnodes')])
    # The configuration given is not changed, and the renamed one loads
    assert params['properties']['incl'] == 'posa[0] * 2'
    pdescs = dict(
        gas_posa=ParamVectorDesc(2), incl=ParamScalarDesc(),
        gas_vsys=ParamVectorDesc(1), disk_posa=ParamScalarDesc())
    space = ParamSpace.load(
        dict(properties=renamed['properties']), pdescs=pdescs)
    assert space.evaluate()['incl'] == 60


@pytest.mark.parametrize('expression, renamed', [
    # Its text but the names: not attributes, nor parts of other names,
    # over several lines too
    ('a+b * a', 'x+b * x'),
    ('np.a(a) + b.a', 'np.a(x) + b.a'),
    ('(a +\n   ab)', '(x +\n   ab)'),
    # Not an expression: as it is, for its parsing to report
    ('a +', 'a +')])
def test_names_are_renamed_in_the_text_of_an_expression(expression, renamed):
    assert renamed_expression(expression, dict(a='x')) == renamed


@pytest.mark.parametrize('names, message', [
    (dict(posa='np'), "cannot rename to 'np'"),
    (dict(posa='1a'), "cannot rename to '1a'"),
    (dict(posa='incl'), "the properties would have the key 'incl' twice")])
def test_invalid_renames_are_refused(names, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        renamed_params(dict(properties=dict(posa=1, incl=2)), names)
