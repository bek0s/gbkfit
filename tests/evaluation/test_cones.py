"""
Tests for the cones (Cone): their light, the velocity of each voxel,
their walls and sides, and the dust that dims them.
"""

import numpy as np
import pytest

from gbkfit.config import ConfigError
from gbkfit.model import galaxy_parser


UNIFORM = dict(type='uniform')

# A hollow cone of a continuum (of lines, of the type line_cone): its
# walls (smooth, within 1.5 arcsec of their mid-surface at 30 degrees
# from the axis) touch neither its axis nor the plane of its apex. Its
# density is 1 between the shells 4 and 10, linear to 0 at 3.5 and 10.5,
# and 0 within 3.5 and beyond 10.5 (its tail is that of 0).
HOLLOW_RNODES = [0, 3.5, 4, 10, 10.5]
HOLLOW_A = [0, 0, 1, 1, 0]
HOLLOW = dict(
    type='continuum_cone', rnodes=HOLLOW_RNODES,
    rptraits=dict(type='nw_uniform'),
    rhtraits=dict(type='gauss', zmax=1.5))
HOLLOW_PROPERTIES = dict(wall=30, rpt_a=HOLLOW_A, rht_s=0.5)

GEOMETRY = dict(xpos=1.5, ypos=-1, posa=30, incl=60)


def case(driver, cone, observable, components=(), depth=0.25):
    """
    A galaxy of a cone and other components, seen as the observable,
    with a depth axis of voxels of the given depth (arcsec).
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=observable,
        depth=dict(step=depth),
        galaxy=dict(components=[cone, *components]))


def image(driver, cone, **options):
    """A case of an image of 48 by 48 pixels of a cone (see case)."""
    observable = dict(type='pixel_brightness', size=[48, 48], step=[0.5, 0.5])
    return case(driver, cone, observable, **options)


def cone_frame(grid_data, xpos, ypos, posa, incl, shift=0):
    """
    The position of each voxel of an extra output on a 3d grid in the
    frame of a cone of the given apex (xpos, ypos) and axis
    (see traits): x along the major axis of the disk of the axis, on the
    side of posa (from north, +y, towards -x), y towards the far side,
    and z along the axis, away from the viewer for inclinations below 90
    degrees. That of its centre, or of the point shift (arcsec) deeper.
    """
    coords = grid_data.coords
    depth, y, x = np.meshgrid(*(
        coords.rval[axis] * (axis == 2)
        + (np.arange(size) - coords.rpix[axis]) * coords.step[axis]
        for axis, size in zip((2, 1, 0), grid_data.data.shape)),
        indexing='ij')
    p, i = np.radians(posa), np.radians(incl)
    x, y, depth = x - xpos, y - ypos, depth + shift
    major = -x * np.sin(p) + y * np.cos(p)
    far = -x * np.cos(p) - y * np.sin(p)
    return (
        major,
        far * np.cos(i) + depth * np.sin(i),
        -far * np.sin(i) + depth * np.cos(i))


@pytest.mark.parametrize('sides, nsides', [
    ('both', 2), ('positive', 1), ('negative', 1)])
def test_a_cone_has_the_light_of_its_walls_on_its_sides(
        driver, evaluate_cases, sides, nsides):
    # The density is the light per unit area of the mid-surface, and the
    # height trait its profile across the walls: a side has the light 2
    # pi sin(wall) times the integral of r a(r) (a its density at the
    # shell r) of the area of its mid-surface, exactly for walls that
    # touch neither the axis nor the plane of the apex (up to the
    # sampling of the voxels). The positive side is along +z of the
    # frame of the cone.
    cone = HOLLOW | dict(sides=sides)
    data, extra = evaluate_cases(
        [image(driver, cone)], GEOMETRY | HOLLOW_PROPERTIES)
    flux = data[0]['brightness'].data.sum() * 0.5 ** 2
    r = np.linspace(0, 11, 110001)
    moment = np.trapezoid(r * np.interp(r, HOLLOW_RNODES, HOLLOW_A), r)
    expected = nsides * 2 * np.pi * moment * np.sin(np.radians(30))
    assert flux == pytest.approx(expected, rel=5e-3)
    bdata = extra.get('bdata', component='component0')
    z = cone_frame(bdata, **GEOMETRY)[2]
    lit = bdata.data > 0
    assert lit.sum() > 1000
    assert sides != 'positive' or (z[lit] > 0).all()
    assert sides != 'negative' or (z[lit] < 0).all()


@pytest.mark.parametrize('wall', [20, 90])
def test_the_light_of_a_side_ends_at_the_plane_of_the_apex(
        driver, evaluate_cases, wall):
    # A voxel that the plane of the apex crosses has the light of each
    # side of it: the two sides of a cone add up to the cone of both,
    # and those of walls in the plane (wall = 90 degrees) have half of
    # it each, but on the lines of sight along the edge of the wall
    # within the plane
    images = {}
    for sides in ('both', 'positive', 'negative'):
        data, _ = evaluate_cases(
            [image(driver, HOLLOW | dict(sides=sides), depth=1)],
            GEOMETRY | dict(wall=wall, rpt_a=HOLLOW_A, rht_s=0.3))
        images[sides] = data[0]['brightness'].data
    peak = images['both'].max()
    np.testing.assert_allclose(
        images['positive'] + images['negative'], images['both'],
        atol=1e-5 * peak)
    if wall == 90:
        assert images['positive'].sum() == pytest.approx(
            images['both'].sum() / 2, rel=1e-3)


def test_walls_thinner_than_a_voxel(driver, evaluate_cases):
    # Walls 20 times thinner than a voxel is deep have the light, and
    # the velocities, that they have through voxels that resolve them
    cone = HOLLOW | dict(
        type='line_cone',
        vptraits=dict(type='uniform', direction='out'), dptraits=UNIFORM)
    observable = dict(
        type='pixel_spectra', size=[48, 48], step=[0.5, 0.5],
        spectral=dict(size=41, step=10, convention='relativistic'))
    coarse, fine = (
        evaluate_cases(
            [case(driver, cone, observable, depth=depth)],
            GEOMETRY | dict(
                wall=30, rpt_a=HOLLOW_A, rht_s=0.05, vsys=20, dpt_a=20,
                vpt_vo=100))[0][0]['spectra'].data
        for depth in (1, 0.02))
    assert coarse.sum() == pytest.approx(fine.sum(), rel=1e-2)
    assert np.abs(coarse - fine).sum() < 0.02 * fine.sum()


@pytest.mark.parametrize('direction, speed', [('tan', 'vt'), ('out', 'vo')])
def test_the_velocity_of_each_voxel(
        driver, evaluate_cases, direction, speed):
    # vsys plus the speed of 100 km/s around the axis (tan) or out of
    # the apex (out), projected on the line of sight: in the frame of
    # the cone, whose line of sight is (0, sin(incl), cos(incl)), 100 x
    # sin(incl) / R (R the distance from the axis) or 100 (y sin(incl) +
    # z cos(incl)) / r (r the distance from the apex). The velocity of a
    # voxel is that at the centroid of its light: within those of its
    # line of sight.
    cone = HOLLOW | dict(
        type='line_cone',
        vptraits=dict(type='uniform', direction=direction),
        dptraits=UNIFORM)
    observable = dict(
        type='pixel_spectra', size=[48, 48], step=[0.5, 0.5],
        spectral=dict(size=41, step=10, convention='relativistic'))
    _, extra = evaluate_cases(
        [case(driver, cone, observable)],
        GEOMETRY | HOLLOW_PROPERTIES | dict(vsys=20, dpt_a=10) | {
            f'vpt_{speed}': 100})
    vdata = extra.get('vdata', component='component0')
    incl = np.radians(GEOMETRY['incl'])
    speeds = []
    for shift in np.linspace(-0.125, 0.125, 21):
        x, y, z = cone_frame(vdata, **GEOMETRY, shift=shift)
        if direction == 'tan':
            speeds.append(x * np.sin(incl) / np.hypot(x, y))
        else:
            speeds.append((y * np.sin(incl) + z * np.cos(incl)) / np.sqrt(
                x ** 2 + y ** 2 + z ** 2))
    low, high = (20 + 100 * f(speeds, axis=0) for f in (np.min, np.max))
    on_cone = np.isfinite(vdata.data)
    assert on_cone.sum() > 1000
    velocity = vdata.data[on_cone]
    assert (velocity > low[on_cone] - 1e-2).all()
    assert (velocity < high[on_cone] + 1e-2).all()
    # (its light is near its centre: most walls are thicker than it)
    centre = 20 + 100 * speeds[len(speeds) // 2][on_cone]
    assert np.abs(velocity - centre).mean() < 0.2 * (
        high - low)[on_cone].mean()


def test_a_uniform_wall_is_a_hard_cone(driver, evaluate_cases):
    # The hard walls of Barolo and DysmalPy: the angles theta from the
    # axis between theta_in = 20 and theta_out = 40 degrees. The
    # distance of a point from the mid-surface at wall = 30 degrees is r
    # sin(theta - wall), so the walls are within r sin(10 degrees) of
    # it: a uniform height trait of that half-width at each node, which
    # is linear in r between them as the cone interpolates it (of the
    # hollow cone, whose density is 0 within 3.5: the half-width there
    # is that at 3.5). A voxel has light where its line of sight is in
    # the walls.
    cone = HOLLOW | dict(
        rhtraits=dict(type='uniform', zmax=2, nodewise=True))
    _, extra = evaluate_cases([image(driver, cone)], GEOMETRY | dict(
        wall=30, rpt_a=HOLLOW_A, rht_s=list(np.multiply(
            np.maximum(HOLLOW_RNODES, 3.5), np.sin(np.radians(10))))))
    bdata = extra.get('bdata', component='component0')
    inside, near = np.zeros((2, *bdata.data.shape), dtype=bool)
    for shift in np.linspace(-0.125, 0.125, 21):
        x, y, z = cone_frame(bdata, **GEOMETRY, shift=shift)
        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        theta = np.degrees(np.arctan2(np.hypot(x, y), np.abs(z)))
        # But within half a degree of the edges, as a voxel takes the
        # half-width at its middle, and within a subring and a voxel of
        # the shells 3.5 and 10.5, where the density, linear between the
        # subnodes, is not quite 0, and is that at the centroid
        inside |= (r > 4) & (r < 10) & (theta > 20.5) & (theta < 39.5)
        near |= (r > 3) & (r < 11) & (theta > 19.5) & (theta < 40.5)
    assert inside.sum() > 1000
    assert (bdata.data > 0)[inside].all()
    assert not (bdata.data > 0)[~near].any()


@pytest.mark.parametrize('evaluation', ['depth', 'transfer'])
def test_the_dust_of_the_disk_dims_the_far_cone(
        driver, evaluate_cases, force_evaluation, evaluation):
    # A face-on cone out of the plane of a thin layer of dust (that of
    # the disk the cone flows out of): its far side (positive) is behind
    # all the dust of each line of sight, its near side in front of it
    dust = dict(
        type='dust_thick_disk', name='dust', loose=False, tilted=False,
        rnodes=list(range(0, 13)),
        rptraits=dict(type='exponential'),
        rhtraits=dict(type='sech2', zmax=1))
    properties = dict(
        cone_xpos=0, cone_ypos=0, cone_posa=0, cone_incl=0, cone_wall=30,
        cone_rpt_a=HOLLOW_A, cone_rht_s=0.5, dust_xpos=0, dust_ypos=0,
        dust_posa=0,
        dust_incl=0, dust_rpt_a=0.5, dust_rpt_s=4, dust_rht_s=0.2)
    for sides, fraction in (('positive', 1), ('negative', 0)):
        cone = HOLLOW | dict(name='cone', sides=sides)
        force_evaluation(evaluation)
        group = [image(driver, cone, components=[dust])]
        clear, _ = evaluate_cases(group, properties | dict(dust_rpt_a=0))
        dimmed, extra = evaluate_cases(group, properties)
        tau = extra.get('odata', component='dust').data.sum(axis=0)
        clear, dimmed = (
            data[0]['brightness'].data for data in (clear, dimmed))
        visible = clear > 1e-3 * clear.max()
        assert tau[visible].min() > 0.05
        np.testing.assert_allclose(
            dimmed[visible] / clear[visible],
            np.exp(-fraction * tau[visible]), rtol=1e-5)


KINEMATICS = dict(
    vptraits=dict(type='uniform', direction='out'), dptraits=UNIFORM)


@pytest.mark.parametrize('options, message', [
    (dict(vptraits=dict(type='mass')),
     "a cone does not take velocity polar trait mass"),
    (dict(vptraits=dict(type='uniform', direction='rad')),
     r"a cone takes velocity traits along \['tan', 'out'\]"),
    (dict(rptraits=dict(type='mixture_gauss', nblobs=1),
          rhtraits=dict(type='gauss', zmax=1)),
     "a cone does not take density polar trait mixture_gauss"),
    (dict(rhtraits=None),
     "rhtraits: required; give it"),
    # Not the advice of a disk (to give its equilibrium a zmax)
    (dict(rhtraits=dict(type='equilibrium', gravity='rotation')),
     "a cone does not take density height trait equilibrium"),
    (dict(sides='up'), "sides: must be one of")])
def test_what_a_cone_does_not_take(options, message):
    # What disks take, but cones do not
    cone = HOLLOW | dict(type='line_cone', **KINEMATICS) | options
    with pytest.raises((ConfigError, ValueError), match=message):
        galaxy_parser.load(dict(components=[cone]))
