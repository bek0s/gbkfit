"""
Tests for galaxies that are seen from another side (Galaxy.turned). The
light and the motions of a turned galaxy are those of a rigid body: of
the small pieces of its components, each turned about the centre.
"""

import copy
from typing import Any

import numpy as np
import pytest

from gbkfit.io import write_data
from gbkfit.model import Extras, Turn, galaxy_parser, plane_frame
from gbkfit.observation import ObservationGroup, observation_parser

SIZE = 48
STEP = 0.5
CENTRE = dict(xpos=0.0, ypos=0.0)
SIDES = dict(face_on=(0, 0), edge_on=(90, 90), any_side=(200, 130))
CUBE = dict(
    type='pixel_spectra', size=[SIZE, SIZE], step=[STEP, STEP],
    dtype='float64',
    spectral=dict(size=2, step=100, convention='radio'))
IMAGE = dict(type='pixel_brightness', size=[SIZE, SIZE], step=[STEP, STEP])

# Two arms, their azimuth and their strength at each ring
RNODES = [0, 1, 2, 4, 6, 8]
ARMS = [
    dict(type='nw_harmonic', order=0), dict(type='nw_harmonic', order=2)]
ARMS_VALUES = dict(
    rpt_a=[4, 3, 2, 1, 0.5, 0],
    rpt2_a=[0, 1.5, 1.2, 0.7, 0.4, 0], rpt2_p=[0, 20, 60, 110, 140, 160])
WARP = dict(posa=[30, 30, 32, 45, 70, 90], incl=[50, 50, 52, 60, 68, 75])
HEIGHT = dict(rhtraits=dict(type='gauss', zmax=3))
# Every direction that velocities and dispersions can have
MOTION = dict(
    vptraits=[
        dict(type='uniform', direction='tan'),
        dict(type='uniform', direction='rad'),
        dict(type='uniform', direction='ver'),
        dict(type='bar')],
    dptraits=[
        dict(type='uniform', direction='rad'),
        dict(type='uniform', direction='tan'),
        dict(type='uniform', direction='ver')])
MOTION_VALUES = dict(
    vsys=30, vpt_vt=120, vpt2_vr=25, vpt3_vv=-15, vpt4_v=40, vpt4_p=35,
    vpt4_s=4, dpt_a=30, dpt2_a=20, dpt3_a=10)


def loaded(**component) -> Any:
    """Return a galaxy with one component."""
    return galaxy_parser.load(dict(components=[copy.deepcopy(component)]))


def evaluated(driver, galaxy, values, observation):
    """
    Return the data of an observation of a galaxy with one component,
    and the extra outputs of the evaluation.
    """
    group = ObservationGroup(
        [galaxy], observation_parser.load([copy.deepcopy(observation)]))
    extra = Extras()
    [data] = group.plan(driver).model_h(
        dict(values), None if 'subpixels' in observation else extra)
    return data, extra


def image_of(driver, galaxy, values, subpixels=1):
    """Return an image of a galaxy, with n x n points in each pixel."""
    data, _ = evaluated(
        driver, galaxy, values, IMAGE | dict(subpixels=subpixels))
    return np.array(data['brightness'].data, float)


def maps_of(driver, galaxy, values):
    """
    Return the light, the velocity, the dispersion and the velocity as a
    vector of a galaxy with one component, in the voxels or the pixels
    of its evaluation. They are 0 where there is no light.
    """
    _, extra = evaluated(driver, galaxy, values, CUBE)
    return {
        name: np.nan_to_num(np.array(
            extra.get(name, component='component0').data, float))
        for name in ('bdata', 'vdata', 'ddata', 'vxdata', 'vydata', 'vzdata')}


def side(posa, incl, turned_by=0.0):
    """
    Return the turn that brings a plane at 30 and 50 degrees to the
    given orientation, turned by an angle within the plane before that.
    """
    angle = np.radians(turned_by)
    within = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    return Turn(plane_frame(posa, incl).T @ within @ plane_frame(30, 50))


def test_the_angles_of_turned_rings_are_those_of_a_rigid_body():
    posa = np.interp(np.linspace(0, 5, 41), range(6), WARP['posa'])
    incl = np.interp(np.linspace(0, 5, 41), range(6), WARP['incl'])
    for turn in (side(0, 0), side(90, 90), side(200, 130, 77)):
        rings = turn.rings(posa, incl)
        truth = plane_frame(posa, incl) @ turn.rotation.T
        np.testing.assert_allclose(frames_of(rings), truth, atol=1e-6)
        # Between two rings too
        between = turn.rings((posa[1:] + posa[:-1]) / 2,
                             (incl[1:] + incl[:-1]) / 2)
        middle = type(rings)(*((x[1:] + x[:-1]) / 2 for x in rings))
        np.testing.assert_allclose(
            frames_of(middle), frames_of(between), atol=0.01)


def frames_of(rings):
    """Return the axes of the patterns of turned rings on the sky."""
    angle = np.radians(rings.theta0)
    zero = np.zeros_like(angle)
    within = np.stack([
        np.stack([np.cos(angle), -np.sin(angle), zero], axis=-1),
        np.stack([np.sin(angle), np.cos(angle), zero], axis=-1),
        np.stack([zero, zero, zero + 1], axis=-1)], axis=-2)
    return within @ plane_frame(rings.posa, rings.incl)


def pieces_of(disk, values):
    """
    Yield the light of the small pieces of a warped disk with ARMS, and
    their positions on the sky (x, y and the line of sight), a layer of
    the disk at a time: all at once would take gigabytes.
    """
    thick, displaced = 'rht_s' in values, 'zpt_a' in values
    radii = (np.arange(400) + 0.5) * 8 / 400
    theta = (np.arange(720) + 0.5) * 360 / 720
    r, t = np.meshgrid(radii, theta, indexing='ij')
    at = {
        name: np.interp(r, RNODES, value) for name, value in values.items()
        if name.startswith(('rpt', 'zpt')) and np.ndim(value)}
    light = r * (at['rpt_a'] + at['rpt2_a'] * np.cos(
        2 * np.radians(t - at['rpt2_p'])))
    midplane = at['zpt_a'] * np.cos(np.radians(t - at['zpt_p'])) \
        if displaced else 0
    # The disk interpolates its angles at its rings
    rings = np.asarray(disk.subrnodes())
    posa, incl, xpos, ypos = (
        np.interp(r, rings, np.interp(
            rings, RNODES, np.broadcast_to(values[name], len(RNODES))))
        for name in ('posa', 'incl', 'xpos', 'ypos'))
    frames = plane_frame(posa, incl)
    centres = np.stack([xpos, ypos, np.zeros_like(xpos)], axis=-1)
    for height in (np.arange(24) + 0.5) * 0.25 - 3 if thick else [0]:
        plane = np.stack([
            r * np.cos(np.radians(t)), r * np.sin(np.radians(t)),
            np.broadcast_to(height + midplane, r.shape)], axis=-1)
        position = np.einsum('...ij,...i->...j', frames, plane) + centres
        layer = np.exp(-0.5 * (height / values['rht_s']) ** 2) \
            if thick else 1
        yield (light * layer).ravel(), position.reshape(-1, 3)


@pytest.mark.parametrize('seen', SIDES)
@pytest.mark.parametrize('kind', [
    'thin', 'thick', 'displaced', 'clouds', 'loose'])
def test_a_warped_disk_with_arms_turns_as_a_rigid_body(driver, kind, seen):
    thick = kind != 'thin'
    component = dict(
        type=f'continuum_{"thick" if thick else "thin"}_disk', tilted=True,
        rnodes=RNODES, rstep=0.25, rptraits=ARMS)
    values = CENTRE | WARP | ARMS_VALUES
    if thick:
        component |= HEIGHT
        values |= dict(rht_s=0.5)
    if kind == 'displaced':
        component |= dict(
            zptraits=dict(type='nw_harmonic', order=1, zmax=2))
        values |= dict(
            zpt_a=[0, 0.2, 0.4, 0.8, 1, 1], zpt_p=[0, 10, 30, 60, 90, 120])
    if kind == 'loose':
        component |= dict(loose=True)
        values |= dict(
            xpos=[0, 0, 0.2, 0.5, 0.8, 1], ypos=[0, 0, -0.1, -0.3, 0, 0.4])
    if kind == 'clouds':
        component |= dict(clouds=dict(type='fixed_count', nclouds=300_000))
    galaxy = loaded(**component)
    # A thin ring that is exactly edge-on has no width on the sky, so no
    # pixel sees it
    posa, incl = (90, 85) if kind == 'thin' and seen == 'edge_on' \
        else SIDES[seen]
    turn = galaxy.turn_to(values, posa, incl)
    # The light of a thin disk is infinite where a warp folds on the
    # sky, so it needs many points in each pixel
    image = image_of(
        driver, galaxy.turned(turn), values, 16 if kind == 'thin' else 1)
    edges = (np.arange(SIZE + 1) - SIZE / 2) * STEP
    truth = np.zeros((SIZE, SIZE))
    for light, position in pieces_of(
            galaxy.components()[0].density_disk(), values):
        x, y, _ = turn.rotation @ position.T
        truth += np.histogram2d(y, x, (edges, edges), weights=light)[0]
    # The light in blocks of pixels, as a pixel has the light at its
    # centre, and the pieces have a size
    image, truth = (
        data.reshape(12, 4, 12, 4).sum(axis=(1, 3)) / data.sum()
        for data in (image, truth))
    np.testing.assert_allclose(image, truth, atol=0.04 * truth.max())


BAR = dict(
    profile=dict(type='ferrers'), rmax=8, shape=dict(type='boxy'),
    rnodes=RNODES, vptraits=dict(type='tanh', direction='tan'),
    dptraits=[dict(type='uniform', direction=direction)
              for direction in ('along', 'across', 'ver')])
BAR_VALUES = dict(
    i0=1, rout=7, b=2, p=0.4, c0=1, azim=25, vsys=0, omega=15, vpt_vt=120,
    vpt_rt=2, dpt_a=40, dpt2_a=20, dpt3_a=10)

SELECTION = dict(sptraits=dict(type='azrange'))
SELECTION_VALUES = dict(spt_p=80, spt_s=300)
HARMONICS = dict(
    vptraits=[
        dict(type='uniform', direction='tan'),
        dict(type='nw_harmonic', order=1, direction='tan')],
    dptraits=[
        dict(type='uniform', direction='rad'),
        dict(type='nw_harmonic', order=2, direction='tan'),
        dict(type='uniform', direction='ver')])
HARMONICS_VALUES = dict(
    vsys=30, vpt_vt=120, vpt2_a=[0, 10, 20, 30, 20, 10], vpt2_p=[15] * 6,
    dpt_a=30, dpt2_a=[20, 20, 15, 15, 10, 10], dpt2_p=[65] * 6,
    dpt3_a=15)
# Components with patterns, and the values of their parameters
PATTERNED = dict(
    thin_disk=(
        dict(type='line_thin_disk', rnodes=RNODES, rptraits=ARMS)
        | MOTION | SELECTION,
        ARMS_VALUES | MOTION_VALUES | SELECTION_VALUES),
    thick_disk=(
        dict(type='line_thick_disk', rnodes=RNODES, rptraits=ARMS,
             zptraits=dict(type='nw_harmonic', order=1, zmax=2))
        | HEIGHT | MOTION | SELECTION,
        ARMS_VALUES | MOTION_VALUES | SELECTION_VALUES | dict(
            rht_s=0.5, zpt_a=[0, 0.2, 0.4, 0.8, 1, 1], zpt_p=[40] * 6)),
    clouds=(
        dict(type='line_thick_disk', rnodes=RNODES, rptraits=ARMS,
             clouds=dict(type='fixed_count', nclouds=300_000))
        | HEIGHT | MOTION | SELECTION,
        ARMS_VALUES | MOTION_VALUES | SELECTION_VALUES | dict(rht_s=0.5)),
    cone=(
        dict(type='line_cone', rnodes=RNODES, rptraits=ARMS,
             vptraits=HARMONICS['vptraits'],
             dptraits=dict(type='nw_harmonic', order=2)) | HEIGHT | SELECTION,
        ARMS_VALUES | SELECTION_VALUES | dict(
            rht_s=0.5, wall=40, dpt_a=[20, 20, 15, 15, 10, 10],
            dpt_p=[65] * 6)
        | {name: value for name, value in HARMONICS_VALUES.items()
           if name.startswith('v')}),
    spheroid=(
        dict(type='line_spheroid', profile=dict(type='sersic'), rmax=8,
             shape=dict(type='flattened'), rnodes=RNODES) | HARMONICS,
        dict(ie=1, re=3, n=1, q=0.5) | HARMONICS_VALUES),
    thin_bar=(BAR | dict(type='line_thin_bar'), BAR_VALUES),
    thick_bar=(
        BAR | dict(type='line_thick_bar'), BAR_VALUES | dict(q=0.3)))


@pytest.mark.parametrize('shape', PATTERNED)
def test_a_turn_within_the_plane_turns_the_patterns(driver, shape):
    # The same component at the other orientation, its patterns turned
    component, values = PATTERNED[shape]
    values = CENTRE | dict(posa=30, incl=50) | values
    galaxy = loaded(**component)
    seen = maps_of(driver, galaxy.turned(side(200, 130, 77)), values)
    truth = maps_of(driver, galaxy, dict(values) | dict(
        posa=200, incl=130) | {
        name: np.asarray(value) + 77 for name, value in values.items()
        if name.endswith('_p') or name == 'azim'})
    assert np.ptp(truth['vdata']) > 100 and np.ptp(truth['ddata']) > 5
    tolerance = 1e-9
    if shape == 'clouds':
        # The clouds are others, so that only their means are the same
        seen, truth, tolerance = means_of(seen), means_of(truth), 0.03
    for name, data in truth.items():
        np.testing.assert_allclose(
            seen[name], data, atol=tolerance * np.abs(data).max(),
            err_msg=name)


def means_of(maps):
    """
    Return maps, each times the light, in blocks of 4 x 4 pixels, added
    up along the line of sight.
    """
    weighted = {
        name: data if name == 'bdata' else data * maps['bdata']
        for name, data in maps.items()}
    return {
        name: data.sum(axis=0).reshape(12, 4, 12, 4).sum(axis=(1, 3))
        for name, data in weighted.items()}


def test_motions_along_the_line_of_sight_turn_too(driver):
    # They are along the line of sight of the parameters
    galaxy = loaded(
        type='line_thin_disk', rnodes=RNODES, rptraits=ARMS[0],
        vptraits=dict(type='uniform', direction='los'),
        dptraits=dict(type='uniform'))
    values = CENTRE | dict(
        posa=30, incl=50, rpt_a=ARMS_VALUES['rpt_a'], vsys=0, vpt_vl=100,
        dpt_a=10)
    turn = side(200, 130, 77)
    seen = maps_of(driver, galaxy.turned(turn), values)
    lit = seen['bdata'] > 0
    for name, part in zip(
            ('vxdata', 'vydata', 'vzdata', 'vdata'),
            [*turn.rotation[:, 2], turn.rotation[2, 2]]):
        np.testing.assert_allclose(seen[name][lit], 100 * part, atol=1e-9)


def test_an_image_keeps_its_place_on_the_disk(driver, tmp_path):
    # A knot of light on the sky, and where it is in the plane of the
    # disk
    at_sky = {'size': [128, 128], 'step': 0.2, 'rval': [150.0, 2.0]}
    grid = observation_parser.load(
        dict(type='pixel_brightness') | at_sky).grid()
    y, x = (np.indices((128, 128)) - 63.5) * 0.2
    knot = np.exp(-0.5 * ((x - 3) ** 2 + (y - 2) ** 2) / 0.4 ** 2)
    write_data(str(tmp_path / 'knot.fits'), knot, grid.coords)
    galaxy = loaded(
        type='continuum_thin_disk', rnodes=[0, 10], rptraits=dict(
            type='image', file=str(tmp_path / 'knot.fits'), size=[200, 200],
            step=0.1))
    values = CENTRE | dict(posa=30, incl=50, rpt_a=1)
    turn = galaxy.turn_to(values, 0, 0)
    data, _ = evaluated(
        driver, galaxy.turned(turn), values,
        IMAGE | dict(rval=[150.0, 2.0]))
    image = np.array(data['brightness'].data, float)
    normal = plane_frame(30, 50)[2]
    depth = -(normal[0] * 3 + normal[1] * 2) / normal[2]
    expected = turn.vectors(3, 2, depth)[:2]
    y, x = (np.indices(image.shape) - (SIZE - 1) / 2) * STEP
    centre = [np.sum(p * image) / image.sum() for p in (x, y)]
    np.testing.assert_allclose(centre, expected, atol=0.05)


def test_particles_turn_as_a_rigid_body(driver, tmp_path):
    rng = np.random.default_rng(1)
    columns = {
        name: rng.uniform(-3, 3, 5) for name in ('x', 'y', 'z')} | {
        name: rng.uniform(-90, 90, 5) for name in ('vx', 'vy', 'vz')}
    np.savez(tmp_path / 'gas.npz', flux=np.ones(5), sigma=np.ones(5),
             **columns)
    galaxy = loaded(type='line_particles', file=str(tmp_path / 'gas.npz'))
    values = CENTRE | dict(posa=30, incl=50, vsys=30)
    turn = side(200, 130, 77)
    seen = maps_of(driver, galaxy.turned(turn), values)
    turned = turn.rotation @ plane_frame(30, 50).T
    position = turned @ [columns[name] for name in ('x', 'y', 'z')]
    velocity = turned @ [columns[name] for name in ('vx', 'vy', 'vz')]
    y, x = np.nonzero(seen['bdata'])
    found = np.stack([x, y], axis=1)
    expected = np.floor(position[:2].T / STEP + SIZE / 2)
    np.testing.assert_array_equal(
        found[np.lexsort(found.T)], expected[np.lexsort(expected.T)])
    lit = seen['bdata'] > 0
    np.testing.assert_allclose(
        np.sort(seen['vdata'][lit]), np.sort(velocity[2] + 30))


def test_a_point_turns_about_the_centre_of_the_galaxy(driver):
    galaxy = galaxy_parser.load(dict(components=[
        dict(type='continuum_thin_disk', name='disk', rnodes=RNODES,
             rptraits=ARMS[0]),
        dict(type='continuum_point', name='point', depth=True)]))
    values = dict(
        disk_xpos=1, disk_ypos=-1, disk_posa=30, disk_incl=50,
        disk_rpt_a=[0] * 6, point_xpos=1, point_ypos=-1, point_depth=4,
        point_flux=1)
    turn = galaxy.turn_to(values, 0, 0)
    group = ObservationGroup(
        [galaxy.turned(turn)], observation_parser.load([dict(IMAGE)]))
    [data] = group.plan(driver).model_h(dict(values))
    image = np.array(data['brightness'].data, float)
    y, x = (np.indices(image.shape) - (SIZE - 1) / 2) * STEP
    centre = [np.sum(p * image) / image.sum() for p in (x, y)]
    dx, dy, _ = turn.vectors(0, 0, 4)
    np.testing.assert_allclose(centre, [1 + dx, -1 + dy], atol=1e-5)


def test_the_angles_of_a_turned_galaxy_are_as_seen():
    galaxy = loaded(
        type='continuum_thin_disk', tilted=True, rnodes=RNODES,
        rptraits=ARMS)
    values = CENTRE | WARP | ARMS_VALUES
    turned = galaxy.turned(galaxy.turn_to(values, 90, 90))
    orientation = turned.plan_functions().bind(values)['orientation']
    np.testing.assert_allclose(orientation(np.zeros(1), 'posa'), 90)
    np.testing.assert_allclose(orientation(np.zeros(1), 'incl'), 90)
    assert turned.dump() == galaxy.dump()


def test_a_turned_galaxy_is_no_lens():
    galaxy = galaxy_parser.load(dict(
        mass=[dict(type='halo', name='halo', profile=dict(type='nfw'))],
        distance=dict(type='parameter')))
    with pytest.raises(ValueError, match='cannot be a lens'):
        galaxy.turned(side(0, 0)).plan_stage(sky_mass=True)
