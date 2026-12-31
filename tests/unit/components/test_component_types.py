"""
Tests for the types of components: each type is a shape with the role
of its light (lines, a continuum, or dust), whose options are those of
the shape, of its kinematics and of its role, each written once in its
constructor (see roles.LineRole); these tables hold them in step.
"""

import pytest

import gbkfit
import gbkfit.params
from gbkfit.config import option_names
from gbkfit.model import component_parser
from gbkfit.params.pdescs import default_values
from support.models import group_plan


# The options of each shape, of the kinematics of each shape (of a type
# that emits; dust takes only those of the vertical equilibrium of the
# thickness of a disk), and of each role
SHAPES = dict(
    thin_disk={
        'rptraits', 'rhtraits', 'sptraits', 'loose', 'tilted', 'rnodes',
        'rstep', 'interp', 'name'},
    thick_disk={
        'rptraits', 'rhtraits', 'zptraits', 'sptraits', 'loose', 'tilted',
        'rnodes', 'rstep', 'interp', 'clouds', 'name'},
    cone={
        'rptraits', 'rhtraits', 'sptraits', 'sides', 'rnodes', 'rstep',
        'interp', 'name'},
    spheroid={'profile', 'rmax', 'shape', 'rnodes', 'interp', 'name'},
    jeans_spheroid={
        'profile', 'rmax', 'shape', 'alignment', 'anisotropy',
        'unsolved_light', 'solved_radius', 'rnodes', 'interp', 'name'},
    orbit_spheroid={
        'profile', 'rmax', 'shape', 'norbits', 'turns', 'seed', 'tolerance',
        'rnodes', 'interp', 'name'},
    thin_bar={'profile', 'rmax', 'shape', 'rnodes', 'interp', 'name'},
    thick_bar={'profile', 'rmax', 'shape', 'rnodes', 'interp', 'name'},
    point={'depth', 'name'},
    particles={'file', 'name'})
KINEMATICS = dict(
    thin_disk={'vptraits', 'dptraits', 'pressure_support', 'fluid'},
    thick_disk={
        'vptraits', 'dptraits', 'vhtraits', 'dhtraits', 'equilibrium',
        'pressure_support', 'fluid'},
    cone={'vptraits', 'dptraits', 'vhtraits', 'dhtraits'},
    spheroid={'vptraits', 'dptraits', 'vhtraits', 'rstep'},
    thin_bar={'vptraits', 'dptraits', 'rstep'},
    thick_bar={'vptraits', 'dptraits', 'vhtraits', 'rstep'},
    point={'kinematics'})
DUST_KINEMATICS = dict(thick_disk={'vptraits', 'dptraits', 'fluid'})
ROLES = dict(
    line={'lines', 'unit'}, continuum={'bands', 'unit'}, dust={'law'})
SELF_ABSORBING = (
    'line_thick_disk', 'line_cone', 'line_spheroid', 'line_thick_bar')

# Every type, by its role and shape
TYPES = {
    'line': (
        'thin_disk', 'thick_disk', 'cone', 'spheroid', 'jeans_spheroid',
        'thin_bar', 'thick_bar', 'point', 'particles'),
    'continuum': (
        'thin_disk', 'thick_disk', 'cone', 'spheroid', 'jeans_spheroid',
        'orbit_spheroid', 'thin_bar', 'thick_bar', 'point', 'particles'),
    'dust': ('thick_disk', 'cone', 'spheroid', 'thick_bar')}
ALL = [f'{role}_{shape}' for role, shapes in TYPES.items()
       for shape in shapes]


def expected_options(type_: str) -> set[str]:
    """Return the options of a type, of the tables."""
    role, shape = type_.split('_', 1)
    kinematics = DUST_KINEMATICS if role == 'dust' else KINEMATICS
    extra = {'self_absorption'} if type_ in SELF_ABSORBING else set()
    return SHAPES[shape] | kinematics.get(shape, set()) | ROLES[role] \
        | extra


def test_the_types_are_those_of_the_roles_and_shapes():
    classes = component_parser.registered_classes()
    assert sorted(classes) == sorted(ALL)
    # Each the type of its role and its shape, which have titles
    for type_, cls in classes.items():
        assert type_ == f'{cls.role_name}_{cls.shape_name}'
        assert cls.role_title and cls.shape_title


@pytest.mark.parametrize('type_', ALL)
def test_each_type_takes_the_options_of_its_shape_and_role(type_):
    cls = component_parser.registered_classes()[type_]
    assert option_names(cls) == expected_options(type_)


@pytest.mark.parametrize('type_', ALL)
def test_each_option_has_a_title_and_a_description(type_):
    [schema] = [
        item for item in gbkfit.schema()['$defs']['component']['oneOf']
        if item['properties']['type']['const'] == type_]
    for name, option in schema['properties'].items():
        if name != 'type':
            assert option.get('title') and option.get('description'), name


@pytest.mark.parametrize('type_', ALL)
def test_each_type_has_parts_of_its_own_options(type_):
    cls = component_parser.registered_classes()[type_]
    options = option_names(cls)
    parts = cls.parts()
    assert parts and all(part.option in options for part in parts)
    assert all(part.heights in options for part in parts if part.heights)


@pytest.mark.parametrize('type_', [t for t in ALL if 'particles' not in t])
def test_the_start_of_each_type_loads_and_dumps_as_it_loads(type_):
    [schema] = [
        item for item in gbkfit.schema()['$defs']['component']['oneOf']
        if item['properties']['type']['const'] == type_]
    component = component_parser.load(schema['examples'][0])
    dumped = component.dump()
    assert component_parser.load(dumped).dump() == dumped
    # Lines move, a continuum or dust do not, but Jeans and orbit
    # stars
    moves = type_.startswith('line_') or 'jeans' in type_ or 'orbit' in type_
    assert component.moves() == moves


SELF_ABSORBING_DISK = dict(
    type='line_thick_disk', rnodes=[0, 2, 4],
    rptraits=dict(type='exponential'), rhtraits=dict(type='sech2', zmax=2),
    vptraits=dict(type='arctan', direction='tan'),
    dptraits=dict(type='uniform'), lines=['hi21'], unit='K km/s',
    self_absorption=dict(coefficients=dict(hi21=dict(type='uniform'))))


def test_no_type_needs_kinematics():
    # Lines move as a spectral axis sees them; images see them still
    for item in gbkfit.schema()['$defs']['component']['oneOf']:
        assert not {'vptraits', 'dptraits', 'kinematics'} \
            & set(item.get('required', ()))


STILL_LINES = dict(
    type='line_thin_disk', name='gas', rnodes=[0, 2, 4, 6],
    rptraits=dict(type='exponential'), lines=['halpha'])


def still_lines_seen_by(observation):
    """
    Return the model of a still disk of lines seen by an observation.
    """
    case = dict(
        driver=dict(type='host'), observation=observation,
        galaxy=dict(components=[STILL_LINES]))
    plan = group_plan([case])
    pdescs = plan.group().pdescs()
    values = gbkfit.params.ParamSpace.from_properties(
        pdescs, default_values(pdescs)).evaluate()
    return plan.model_h(values)[0]


def test_an_image_sees_still_lines():
    model = still_lines_seen_by(dict(
        type='pixel_brightness', size=[12, 12], tracer=dict(type='lines')))
    assert model['brightness'].data.sum() > 0


def test_a_spectral_axis_needs_the_velocities_of_lines():
    with pytest.raises(Exception, match="it has no kinematics"):
        still_lines_seen_by(dict(
            type='pixel_spectra', size=[12, 12], spectral=dict(
                size=8, step=20, convention='optical',
                rest='6564.61 Angstrom')))


def test_self_absorption_needs_kinematics():
    still = {k: v for k, v in SELF_ABSORBING_DISK.items()
             if k not in ('vptraits', 'dptraits')}
    with pytest.raises(ValueError, match="give it kinematics"):
        component_parser.load(still)


def test_the_roles_of_a_type_are_options_of_its_own():
    component = component_parser.load(SELF_ABSORBING_DISK)
    dumped = component.dump()
    assert dumped['lines'][0]['name'] == 'hi21'
    assert dumped['unit'] == 'K km s-1'
    assert dumped['self_absorption'] == dict(
        coefficients=dict(hi21=[dict(type='uniform')]))
    assert 'light' not in dumped and 'opacity' not in dumped
    assert component.light().line_names() == ('hi21',)
    assert not component.opacity().dims_others()
    assert 'op_hi21_a' in component.pdescs()


DUST = dict(
    type='dust_thick_disk', rnodes=[0, 2, 4],
    rptraits=dict(type='exponential'))


def test_dust_moves_only_for_the_equilibrium_of_its_thickness():
    kinematics = dict(
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'))
    still = component_parser.load(
        DUST | dict(rhtraits=dict(type='sech2', zmax=2)))
    assert not still.moves() and still.opacity().dims_others()
    with pytest.raises(ValueError, match="vertical equilibrium"):
        component_parser.load(
            DUST | dict(rhtraits=dict(type='sech2', zmax=2)) | kinematics)
    balanced = component_parser.load(DUST | dict(rhtraits=dict(
        type='equilibrium', gravity='rotation', zmax=2)) | kinematics)
    # Its dispersion holds it up; it has no systemic velocity
    assert {'vpt_vt', 'dpt_a'} <= set(balanced.pdescs())
    assert 'vsys' not in balanced.pdescs()


def test_dust_of_rings_has_a_centre_per_ring_and_no_systemic_velocity():
    loose = component_parser.load(DUST | dict(
        rhtraits=dict(type='equilibrium', gravity='rotation', zmax=2),
        vptraits=dict(type='arctan', direction='tan'),
        dptraits=dict(type='uniform'), loose=True))
    pdescs = loose.pdescs()
    assert pdescs['xpos'].size() == 3 and 'vsys' not in pdescs


def test_a_thin_disk_does_not_absorb_its_lines():
    with pytest.raises(Exception, match="options of a thick disk"):
        component_parser.load(
            {k: v for k, v in SELF_ABSORBING_DISK.items()
             if k != 'rhtraits'} | dict(type='line_thin_disk'))


def test_the_coefficients_of_self_absorption_are_owned_where_they_are():
    # In their place in the configuration: of one line without a name,
    # or of each named line, each trait by its index among those of its
    # line
    unnamed = component_parser.load(
        {k: v for k, v in SELF_ABSORBING_DISK.items() if k != 'lines'}
        | dict(self_absorption=dict(coefficients=[
            dict(type='uniform'), dict(type='exponential')])))
    owners = unnamed.param_owners()
    assert owners['op_a'] == ('self_absorption', 'coefficients', 0)
    assert owners['op2_s'] == ('self_absorption', 'coefficients', 1)
    named = component_parser.load(SELF_ABSORBING_DISK | dict(
        lines=['halpha', 'nii6583'], self_absorption=dict(coefficients=dict(
            halpha=dict(type='uniform'),
            nii6583=[dict(type='uniform'), dict(type='exponential')]))))
    owners = named.param_owners()
    assert owners['op_halpha_a'] == (
        'self_absorption', 'coefficients', 'halpha', 0)
    assert owners['op2_nii6583_s'] == (
        'self_absorption', 'coefficients', 'nii6583', 1)
