"""
Tests for the geometry and velocity conventions of the disks.
"""

import numpy as np
import pytest


EXPONENTIAL = dict(type='exponential')


def image_case(driver, observable, **component):
    """
    An image of a galaxy with a thin smooth disk that emits in a band,
    with the given options (an exponential density by default).
    """
    disk = dict(type='continuum_thin_disk', rptraits=EXPONENTIAL)
    return dict(
        driver=dict(type=driver.type()),
        observation=observable,
        galaxy=dict(components=[disk | component]))


def spectral_cube_case(driver, **component):
    """
    A pixel_spectra observation of a galaxy with a thin smooth disk.
    """
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[32, 32], step=[1, 1],
            spectral=dict(size=41, step=10, convention='relativistic')),
        galaxy=dict(components=[dict(
            type='line_thin_disk',
            rnodes=list(range(0, 12)),
            rptraits=EXPONENTIAL,
            vptraits=dict(type='uniform', direction='tan'),
            dptraits=dict(type='uniform'),
            **component)]))


def test_loose_disk_systemic_velocity(driver, evaluate_cases):
    # A loose disk without rotation: the line-of-sight velocity of the
    # disk must be the systemic velocity everywhere, regardless of the
    # (also node-wise) centre position.
    case = spectral_cube_case(driver, loose=True, tilted=False)
    properties = dict(
        vsys=50, xpos=3, ypos=-2, posa=0, incl=45,
        rpt_a=1, rpt_s=4, vpt_vt=0, dpt_a=10)
    _, extra = evaluate_cases([case], properties)
    velocity = extra.get('vdata', component='component0').data
    on_disk = np.isfinite(velocity)
    assert on_disk.sum() > 100
    np.testing.assert_allclose(velocity[on_disk], 50, rtol=1e-6)


def thick_spectral_cube_case(driver, disk, rota, psf=None):
    """
    A spectral cube of a galaxy with one thick disk, on a grid with a
    depth axis rotated by rota, and with the given PSF.
    """
    component = dict(
        type='line_thick_disk', loose=False, tilted=False,
        rnodes=list(range(0, 16, 2)),
        rptraits=EXPONENTIAL, rhtraits=dict(type='sech2', zmax=8),
        vptraits=dict(type='arctan',
                      direction='tan'), dptraits=dict(type='uniform'))
    if disk == 'clouds':
        component['clouds'] = dict(type='fixed_count', nclouds=5_000_000)
    return dict(
        driver=dict(type=driver.type()),
        observation=dict(
            type='pixel_spectra', size=[33, 33], step=[1, 1],
            spectral=dict(size=41, step=10, convention='relativistic'),
            rota=rota, psf=psf),
        galaxy=dict(components=[component]))


@pytest.mark.parametrize('disk', ['smooth', 'clouds'])
def test_grid_rotation(driver, evaluate_cases, disk):
    # rota rotates the grid on the sky, counterclockwise like a position
    # angle, so a grid rotated by rota sees a centred disk with position
    # angle posa like an unrotated grid sees one with posa - rota
    properties = dict(
        vsys=0, xpos=0, ypos=0, incl=60,
        rpt_a=1, rpt_s=4, rht_s=1, vpt_rt=2, vpt_vt=150, dpt_a=20)

    def evaluate(posa, rota):
        data, _ = evaluate_cases(
            [thick_spectral_cube_case(driver, disk, rota)],
            properties | dict(posa=posa))
        return data[0]['spectra'].data.copy()

    rotated = evaluate(posa=70, rota=40)
    expected = evaluate(posa=30, rota=0)
    # The smooth disk is sampled at the same points; the clouds of the
    # Monte Carlo disk can land in a neighbouring pixel due to rounding
    tolerance = 1e-5 if disk == 'smooth' else 2e-3
    difference = np.linalg.norm(rotated - expected) / np.linalg.norm(expected)
    assert difference < tolerance


def test_grid_rotation_with_an_elongated_beam(driver, evaluate_cases):
    # The position angle of the PSF is on the sky too, so a grid rotated
    # by rota sees a beam with position angle posa like an unrotated
    # grid sees one with posa - rota
    properties = dict(
        vsys=0, xpos=0, ypos=0, incl=60,
        rpt_a=1, rpt_s=4, rht_s=1, vpt_rt=2, vpt_vt=150, dpt_a=20)

    def evaluate(posa, beam_posa, rota):
        beam = dict(type='gauss', sigma=1.5, ratio=0.4, posa=beam_posa)
        data, _ = evaluate_cases(
            [thick_spectral_cube_case(driver, 'smdisk', rota, beam)],
            properties | dict(posa=posa))
        return data[0]['spectra'].data.copy()

    rotated = evaluate(posa=70, beam_posa=50, rota=40)
    expected = evaluate(posa=30, beam_posa=10, rota=0)
    difference = np.linalg.norm(rotated - expected) / np.linalg.norm(expected)
    assert difference < 1e-5


def test_image_psf_matches_the_analytic_psf(driver, evaluate_cases):
    # A PSF image sampled from an analytic PSF gives the same model as
    # that PSF, on a grid that is not square (an image PSF used to be
    # transposed, and off-centre by half a pixel)
    from astropy.io import fits
    from gbkfit.instrument import PSFGauss
    gauss = dict(type='gauss', sigma=1.5, ratio=0.6, posa=30)
    image = PSFGauss(1.5, 0.6, 30).asarray((1, 1), (21, 21))
    fits.writeto('psf.fits', image)
    properties = dict(
        vsys=0, xpos=0, ypos=0, posa=60, incl=60,
        rpt_a=1, rpt_s=4, rht_s=1, vpt_rt=2, vpt_vt=150, dpt_a=20)

    def evaluate(psf):
        case = thick_spectral_cube_case(driver, 'smdisk', 0, psf)
        # The convolution pads the grid to 128 x 64
        case['observation']['size'] = [61, 17]
        data, _ = evaluate_cases([case], properties)
        return data[0]['spectra'].data.copy()

    expected = evaluate(gauss)
    actual = evaluate(dict(type='image', file='psf.fits', step=[1, 1]))
    difference = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert difference < 1e-3


def edge_disk_flux(driver, evaluate_cases, rnodes, loose):
    """
    The flux of a face-on disk of brightness 1 per arcsec^2 to its
    second last node, and linear to 0 at its last (and so of no tail).
    """
    nodes = len(rnodes)
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[80, 80], step=[0.2, 0.2]),
        loose=loose, tilted=False, rnodes=rnodes, rstep=1,
        rptraits=dict(type='nw_uniform'))
    centre = [0] * nodes if loose else 0
    properties = dict(
        xpos=centre, ypos=centre, posa=0, incl=0,
        rpt_a=[1] * (nodes - 1) + [0])
    data, _ = evaluate_cases([case], properties)
    return data[0]['brightness'].data.sum() * 0.2 * 0.2


@pytest.mark.parametrize('loose', [False, True])
@pytest.mark.parametrize('rnodes', [[0, 3, 6.7], [0, 3.5, 6]])
def test_rings_cover_the_radii_up_to_the_last_node(
        driver, evaluate_cases, rnodes, loose):
    # The rings of the disk (of width up to rstep = 1) cover exactly the
    # radii up to the last node, even when they are not a whole number
    # of rsteps: the flux is 2 pi times the integral of r times the
    # brightness, (a^2 / 2 + a l / 2 + l^2 / 6) from a = rnodes[-2] and
    # l = rnodes[-1] - a
    flux = edge_disk_flux(driver, evaluate_cases, rnodes, loose)
    a, length = rnodes[-2], rnodes[-1] - rnodes[-2]
    expected = 2 * np.pi * (a * a / 2 + a * length / 2 + length ** 2 / 6)
    assert flux == pytest.approx(expected, rel=0.01)


def test_a_flat_disk_fades_out_within_half_its_last_ring(driver):
    # Beyond its last node rl = 10, a disk of flat node-wise light fades
    # out by exp(-(r - rl) / e), e half its last ring (1): its tail
    # holds 2 pi e (rl + e), about the light of that half ring (it held
    # 4 times the light within rl). Its light moves without a jump as
    # the inclination moves its edge across the pixels (a fit sees no
    # step)
    from modelutils import group_plan
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[80, 80], step=[0.5, 0.5]),
        rnodes=[0, 2, 4, 6, 8, 10], rptraits=dict(type='nw_uniform'))
    plan = group_plan([case])

    def image(incl):
        params = dict(xpos=0, ypos=0, posa=0, incl=incl, rpt_a=[1.0] * 6)
        return plan.model_h(params)[0]['brightness'].data
    flux = image(0).sum() * 0.5 ** 2
    assert flux == pytest.approx(np.pi * (10 ** 2 + 2 * 11), rel=3e-3)
    # The edge on the minor axis, rl cos(incl), from 8.09 to 7.55
    images = np.array([image(incl) for incl in np.arange(36, 41, 0.02)])
    steps = np.abs(np.diff(images, axis=0))
    assert steps.max() < 0.01 * images.max()


@pytest.mark.parametrize('incl', [90, 120])
def test_thin_disk_seen_from_below(driver, evaluate_cases, incl):
    # A thin disk is seen from below at inclinations above 90 degrees:
    # an axisymmetric one looks as it does at 180 - incl. At 90 degrees
    # (edge-on), its light is on its major axis, and not negative (in
    # float32 the cosine of 90 degrees is negative). The edge of the
    # disk is between pixels, which the rounding of the cosines would
    # move.
    case = image_case(
        driver, dict(type='pixel_brightness', size=[33, 33]),
        loose=False, tilted=False, rnodes=[1.05 * i for i in range(14)])

    def image(incl):
        properties = dict(
            xpos=0, ypos=0, posa=0, incl=incl, rpt_a=1, rpt_s=4)
        data, _ = evaluate_cases([case], properties)
        return data[0]['brightness'].data
    below = image(incl)
    assert (below >= 0).all()
    if incl != 90:
        np.testing.assert_allclose(
            below, image(180 - incl), rtol=1e-5, atol=1e-6 * below.max())


def test_loose_disk_centres_its_rings(driver, evaluate_cases):
    # A face-on loose thin disk whose centre moves with radius, xpos =
    # 0.2 r: the ring of radius r is centred at 0.2 r, so the point at x
    # on the x axis is on the ring x / 1.2 (x > 0) or -x / 0.8 (x < 0).
    # There, the rings are 1.2 (or 0.8) times as far apart as their
    # radii: the light of a unit of the disk covers that much of the
    # sky, so the brightness is that of the radius over 1.2 (or 0.8)
    rnodes = list(range(0, 13))
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[41, 41], step=[0.5, 0.5]),
        loose=True, tilted=False, rnodes=rnodes)
    properties = dict(
        xpos=[0.2 * r for r in rnodes], ypos=[0] * len(rnodes),
        posa=0, incl=0, rpt_a=1, rpt_s=4)
    data, _ = evaluate_cases([case], properties)
    row = data[0]['brightness'].data[20]
    x = (np.arange(41) - 20) * 0.5
    radius = np.where(x > 0, x / 1.2, -x / 0.8)
    spread = np.where(x > 0, 1.2, 0.8)
    inside = (radius < 11) & (x != 0)
    np.testing.assert_allclose(
        row[inside], np.exp(-radius[inside] / 4) / spread[inside], rtol=1e-3)


# The density height traits, and the shape b of those of two parameters
HEIGHT_PROFILES = dict(
    uniform={}, exponential={}, gauss={}, ggauss=dict(rht_b=1.5),
    lorentz={}, moffat=dict(rht_b=2.0), sech2={})


@pytest.mark.parametrize('profile', HEIGHT_PROFILES)
@pytest.mark.parametrize('incl', [0, 45, 70])
def test_a_layer_thinner_than_a_voxel_keeps_its_light(
        driver, evaluate_cases, profile, incl):
    # A thick disk of a layer of scale 0.25 seen through depth steps of
    # 1 (the pixel size, the default): each voxel takes the mean of the
    # profile over the heights it spans, and the density of the disk at
    # the centroid of that light (where the layer crosses it), so that
    # the image is that of the same disk through fine steps (within
    # 0.2 %; of the density of the centre of a voxel, up to 1.7 % off),
    # and face-on, its surface density
    def image(depth):
        case = image_case(
            driver,
            dict(type='pixel_brightness', size=[41, 41], step=[1, 1]),
            rnodes=list(range(0, 31)))
        disk = case['galaxy']['components'][0]
        disk['type'] = 'continuum_thick_disk'
        disk |= dict(
            rptraits=EXPONENTIAL, rhtraits=dict(type=profile, zmax=5))
        case['depth'] = dict(step=depth)
        data, _ = evaluate_cases([case], dict(
            xpos=0, ypos=0, posa=30, incl=incl, rpt_a=1, rpt_s=6,
            rht_s=0.25) | HEIGHT_PROFILES[profile])
        return data[0]['brightness'].data
    coarse, fine = image(1.0), image(0.02)
    bright = fine > 0.05 * fine.max()
    np.testing.assert_allclose(coarse[bright], fine[bright], rtol=3e-3)
    if incl == 0:
        x = (np.arange(41) - 20) * 1.0
        np.testing.assert_allclose(
            coarse[20, 25:35], np.exp(-np.abs(x[25:35]) / 6), rtol=1e-3)


# Warps of a disk of the nodes 0, 1, ..., 30: its rings turn (tilted),
# its centre moves (loose), or its midplane is displaced (a vertical
# distortion of order 1), each by enough to change the height of the
# light per unit of depth along the line of sight by a tenth to a half
WARP_NODES = np.arange(31.0)
WARPS = dict(
    tilted=(
        dict(tilted=True),
        dict(posa=list(30 + WARP_NODES), incl=list(60 - WARP_NODES / 2))),
    loose=(
        dict(loose=True),
        dict(xpos=list(WARP_NODES / 5), ypos=list(-WARP_NODES / 10))),
    displaced=(
        dict(zptraits=dict(type='nw_harmonic', order=1, zmax=6)),
        dict(zpt_a=list(WARP_NODES * 0.15), zpt_p=[30.0] * 31)))


@pytest.mark.parametrize('warp', WARPS)
def test_a_layer_thinner_than_a_voxel_keeps_its_light_in_a_warp(
        driver, evaluate_cases, warp):
    # As test_a_layer_thinner_than_a_voxel_keeps_its_light, of a warped
    # disk: each voxel takes the mean of the profile over the heights it
    # spans, which change along the line of sight as the slant of the
    # warp there has them (not as in a flat disk), so that the voxels of
    # a line of sight take each height once, and the density of the ring
    # that passes through the centroid of that light. The layer, of
    # scale 0.1, is thinner than the heights between two voxels (about
    # 0.5), where a wrong span counts it more or less than once (by up
    # to 40 %), and the density of the centre of a voxel is up to 3.4 %
    # off (within 0.12 %)
    options, properties = WARPS[warp]

    def image(depth):
        case = image_case(
            driver,
            dict(type='pixel_brightness', size=[41, 41], step=[1, 1]),
            rnodes=list(WARP_NODES), **options)
        disk = case['galaxy']['components'][0]
        disk['type'] = 'continuum_thick_disk'
        disk |= dict(
            rptraits=EXPONENTIAL, rhtraits=dict(type='gauss', zmax=5))
        case['depth'] = dict(step=depth)
        data, _ = evaluate_cases([case], dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=6,
            rht_s=0.1) | properties)
        return data[0]['brightness'].data
    coarse, fine = image(1.0), image(0.02)
    bright = fine > 0.05 * fine.max()
    np.testing.assert_allclose(coarse[bright], fine[bright], rtol=3e-3)


# Warps near edge-on, whose lines of sight graze the layer (folds), of
# their options and of their properties of an inclination off by d
FOLDS = dict(
    # (the inclination through 90: the layer turns over)
    tilt_through_90=(
        dict(tilted=True),
        lambda d: dict(
            posa=list(30 + WARP_NODES / 2),
            incl=list(80 + WARP_NODES * 2 / 3 + d))),
    posa_warp_at_88=(
        dict(tilted=True),
        lambda d: dict(posa=list(30 + WARP_NODES), incl=[88.0 + d] * 31)),
    loose_at_89=(
        dict(loose=True),
        lambda d: dict(
            incl=89 + d, xpos=list(WARP_NODES / 5),
            ypos=list(-WARP_NODES / 10))))


@pytest.mark.parametrize('fold', FOLDS)
def test_a_thin_layer_in_a_fold_is_smooth_in_the_geometry(
        driver, evaluate_cases, fold):
    # The image of a thick disk of a layer of scale 0.3 in floats,
    # through depth steps of 1, in steps of 0.001 degrees of its
    # inclination: next to a fold, the voxels split their lines of sight
    # in parts whose heights span a sliver of the profile, whose light
    # and centroid change smoothly with the geometry (differences of the
    # CDF of the profile at the ends of a part, of the same first
    # digits, made them jump by up to 2 %), so that the image is smooth
    # too: its second differences are small against its first, to within
    # rounding (0.005 to 0.014; with the jumps, 0.11 to 0.48)
    options, properties = FOLDS[fold]

    def image(d):
        case = image_case(
            driver,
            dict(type='pixel_brightness', size=[41, 41], step=[1, 1],
                 dtype='float32'),
            rnodes=list(WARP_NODES), **options)
        disk = case['galaxy']['components'][0]
        disk['type'] = 'continuum_thick_disk'
        disk |= dict(
            rptraits=EXPONENTIAL, rhtraits=dict(type='gauss', zmax=5))
        case['depth'] = dict(step=1.0)
        data, _ = evaluate_cases([case], dict(
            xpos=0, ypos=0, posa=30, incl=60, rpt_a=1, rpt_s=6,
            rht_s=0.3) | properties(d))
        return data[0]['brightness'].data.astype(float)
    images = [image(k * 1e-3) for k in range(4)]
    bright = images[0] > 0.05 * images[0].max()
    first = np.abs(images[2] - images[0])[bright] / 2
    second = np.maximum(
        np.abs(images[2] - 2 * images[1] + images[0]),
        np.abs(images[3] - 2 * images[2] + images[1]))[bright]
    assert second.sum() < 0.05 * first.sum()


def sky_slope(radii, posa, incl, theta0, xpos, ypos, a, p, r, theta):
    """
    The change of the height above the midplane per unit of depth along
    the line of sight at the points (r, theta) of the midplane of a disk
    of the node-wise geometry and displacement
    a(r) cos(theta + theta0(r) - p(r)) (angles in degrees) given at
    radii: of the Jacobian of its map to the sky, from finite
    differences of the map.
    """
    def sky(r, theta, h):
        # (the frame of the ring to the sky, as the kernels turn it)
        def at(values):
            return np.interp(r, radii, values)
        i, q = np.radians(at(incl)), np.radians(at(posa))
        x, y = r * np.cos(theta), r * np.sin(theta)
        z = h + at(a) * np.cos(theta + np.radians(at(theta0) - at(p)))
        yr = y * np.cos(i) - z * np.sin(i)
        return np.stack([
            -x * np.sin(q) - yr * np.cos(q) + at(xpos),
            x * np.cos(q) - yr * np.sin(q) + at(ypos),
            y * np.sin(i) + z * np.cos(i)], axis=-1)
    d = 1e-5
    jacobian = np.stack([
        (sky(r + d, theta, 0) - sky(r - d, theta, 0)) / (2 * d),
        (sky(r, theta + d, 0) - sky(r, theta - d, 0)) / (2 * d),
        (sky(r, theta, d) - sky(r, theta, -d)) / (2 * d)], axis=-1)
    # dh/dz: of the inverse of the Jacobian, the row of h and the column
    # of z
    return np.linalg.inv(jacobian)[..., 2, 2]


@pytest.mark.parametrize('posa, incl, theta0, xpos, a', [
    pytest.param(30, 60, 0, 0, 0, id='flat'),
    pytest.param((30, 60), (60, 45), 0, 0, 0, id='tilted'),
    # (nearly face-on, less inclined outwards: steeper than face-on)
    pytest.param((30, 90), (30, 5), 0, 0, 0, id='steep'),
    pytest.param(30, 60, 0, (0, 6), 0, id='loose'),
    pytest.param(30, 60, 0, 0, (0, 4.5), id='displaced'),
    # (a displacement that changes its sign)
    pytest.param(30, 60, 0, 0, lambda r: 3 * np.sin(r / 5), id='wave'),
    # (the patterns of a turned disk wind around its rings)
    pytest.param(30, 60, (0, 200), 0, (0, 4.5), id='turned'),
    pytest.param(
        (30, 60), (60, 45), (0, 200), (0, 6), (0, 4.5), id='all')])
def test_the_ring_search_bounds_the_slope_of_the_heights(
        request, posa, incl, theta0, xpos, a):
    # The bound of the change of the height per unit of depth by which
    # a thick disk skips the pieces of its lines of sight far from its
    # light (see _height_slope_bound) is at least that of the disk
    # anywhere: in its rings and beyond the last, all around
    from gbkfit.model.components.disks._nodal import _height_slope_bound
    radii = np.linspace(0, 30, 21)

    def nodewise(values):
        # (from the values at the ends, or a function of the radius)
        if callable(values):
            return values(radii)
        return np.linspace(*np.broadcast_to(values, 2), len(radii))
    posa, incl, theta0, xpos, a = map(
        nodewise, (posa, incl, theta0, xpos, a))
    ypos, p = -xpos / 2, np.full_like(radii, 30.0)
    bound = _height_slope_bound(
        radii, np.radians(posa), np.radians(incl), np.radians(theta0),
        xpos, ypos, [(1, dict(a=a, p=p))], np.max(np.abs(a)))
    r, theta = np.meshgrid(
        np.linspace(0.1, 40, 400), np.linspace(0, 2 * np.pi, 360))
    slope = np.abs(sky_slope(
        radii, posa, incl, theta0, xpos, ypos, a, p, r, theta))
    assert slope.max() <= bound
    case = request.node.callspec.id
    if case == 'flat':
        assert bound == 1
    if case == 'steep':
        assert slope.max() > 1


@pytest.mark.parametrize('incl', [45, 70])
def test_a_layer_thinner_than_a_voxel_has_the_velocity_of_its_light(
        driver, evaluate_cases, incl):
    # The spectra of a rotating thick disk of a layer of scale 0.1 seen
    # through depth steps of 1: each voxel takes the light of the layer
    # where it crosses it (see
    # test_a_layer_thinner_than_a_voxel_keeps_its_light), and its
    # velocity and dispersion there, so that the flux and the mean
    # velocity of each spaxel are those of fine steps (within 0.15 % and
    # 0.12 km/s; of the centre of a voxel, up to 4.5 % and 0.9 km/s off)
    def spectra(depth):
        case = dict(
            driver=dict(type=driver.type()),
            observation=dict(
                type='pixel_spectra', size=[41, 41], step=[1, 1],
                spectral=dict(size=61, step=10, convention='relativistic'),
                depth=dict(step=depth)),
            galaxy=dict(components=[dict(
                type='line_thick_disk', rnodes=list(range(0, 31)),
                rptraits=EXPONENTIAL,
                rhtraits=dict(type='gauss', zmax=5),
                vptraits=dict(type='arctan', direction='tan'),
                dptraits=dict(type='uniform'))]))
        data, _ = evaluate_cases([case], dict(
            vsys=0, xpos=0, ypos=0, posa=30, incl=incl, rpt_a=1, rpt_s=6,
            rht_s=0.1, vpt_rt=2, vpt_vt=150, dpt_a=10))
        return data[0]['spectra'].data.copy()
    coarse, fine = spectra(1.0), spectra(0.02)
    bright = fine.sum(axis=0) > 0.05 * fine.sum(axis=0).max()
    coarse, fine = coarse[:, bright], fine[:, bright]
    # (the velocities of the channels, from any zero)
    velocities = np.arange(61) * 10.0
    np.testing.assert_allclose(
        coarse.sum(axis=0), fine.sum(axis=0), rtol=3e-3)
    np.testing.assert_allclose(
        velocities @ coarse / coarse.sum(axis=0),
        velocities @ fine / fine.sum(axis=0), atol=0.25)


def test_a_loose_thick_disk_centres_its_rings(driver, evaluate_cases):
    # The face-on disk of test_loose_disk_centres_its_rings, thick: its
    # light along the line of sight is that of the thin one (its height
    # is sampled finely: an exponential of 1 in depths of 0.05)
    rnodes = list(range(0, 13))
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[41, 41], step=[0.5, 0.5]),
        loose=True, tilted=False, rnodes=rnodes)
    disk = case['galaxy']['components'][0]
    disk['type'] = 'continuum_thick_disk'
    disk |= dict(
        rptraits=EXPONENTIAL, rhtraits=dict(type='exponential', zmax=12))
    case['depth'] = dict(step=0.05)
    properties = dict(
        xpos=[0.2 * r for r in rnodes], ypos=[0] * len(rnodes),
        posa=0, incl=0, rpt_a=1, rpt_s=4, rht_s=1)
    data, _ = evaluate_cases([case], properties)
    row = data[0]['brightness'].data[20]
    x = (np.arange(41) - 20) * 0.5
    radius = np.where(x > 0, x / 1.2, -x / 0.8)
    spread = np.where(x > 0, 1.2, 0.8)
    inside = (radius < 11) & (x != 0)
    np.testing.assert_allclose(
        row[inside], np.exp(-radius[inside] / 4) / spread[inside], rtol=2e-3)


@pytest.mark.parametrize('posa, incl', [
    ((40, 70), (60, 60)), ((40, 40), (60, 75)), ((40, 40), (60, 45)),
    ((40, 70), (60, 75))])
def test_a_warped_disk_keeps_the_flux_of_its_rings(
        driver, evaluate_cases, posa, incl):
    # A thin disk whose position angle and inclination change with
    # radius (up to 40, and as they are beyond) has the flux of its
    # rings, as one without a warp: 2 pi h^2 of an exponential disk (the
    # light of each point is its surface density over the area of the
    # sky that a unit of the disk covers there, which a warp changes; a
    # disk of clouds places its rings forward, and has it too). These
    # rings do not overlap on the sky (see the test after this one).
    rnodes = [float(r) for r in range(0, 62, 2)]
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[200, 200], step=[0.5, 0.5]),
        tilted=True, rnodes=rnodes)
    ramp = np.minimum(np.array(rnodes), 40) / 40
    properties = dict(
        xpos=0, ypos=0, rpt_a=1, rpt_s=4,
        posa=list(posa[0] + (posa[1] - posa[0]) * ramp),
        incl=list(incl[0] + (incl[1] - incl[0]) * ramp))
    flat = properties | dict(posa=posa[0], incl=incl[0])
    data, _ = evaluate_cases([case], properties)
    flux = data[0]['brightness'].data.sum() * 0.5 ** 2
    # The flat disk: the same field and sampling, to compare with
    data, _ = evaluate_cases([case], flat)
    flux_flat = data[0]['brightness'].data.sum() * 0.5 ** 2
    assert flux_flat == pytest.approx(2 * np.pi * 4 ** 2, rel=2e-3)
    assert flux == pytest.approx(flux_flat, rel=2e-3)


@pytest.mark.parametrize('thick, posa, incl', [
    (False, (40, 70), (60, 75)), (True, (40, 130), (75, 75))])
def test_rings_that_overlap_on_the_sky_add_their_light(
        driver, evaluate_cases, thick, posa, incl):
    # A warp whose position angle turns fast between the radii 4 and 20
    # makes its rings overlap on the sky: a line of sight crosses
    # several, and each adds its light, so that the disk keeps the flux
    # of its rings, 2 pi h^2 of an exponential disk (with the innermost
    # ring alone, the thin disk lost 2.5% of it, the thick one 0.5%).
    # The light of a thin disk is unbounded where its rings fold (at the
    # edges of an overlap), which its pixels take at their centres.
    rnodes = [float(r) for r in range(0, 62, 2)]
    ramp = np.clip((np.array(rnodes) - 4) / 16, 0, 1)
    properties = dict(
        xpos=0, ypos=0, rpt_a=1, rpt_s=4,
        posa=list(posa[0] + (posa[1] - posa[0]) * ramp),
        incl=list(incl[0] + (incl[1] - incl[0]) * ramp))
    component = {}
    if thick:
        component = dict(
            type='continuum_thick_disk',
            rhtraits=dict(type='gauss', zmax=4))
        properties['rht_s'] = 0.5
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[200, 200], step=[0.5, 0.5]),
        tilted=True, rnodes=rnodes, **component)
    data, _ = evaluate_cases([case], properties)
    flux = data[0]['brightness'].data.sum() * 0.5 ** 2
    assert flux == pytest.approx(2 * np.pi * 4 ** 2, rel=3e-3)


@pytest.mark.parametrize('oversampling', [7, 15])
@pytest.mark.parametrize('posa, incl', [
    ((0, 0, 25), (65, 65, 80)), ((30, 30, 30), (45, 75, 60))])
def test_a_finer_grid_keeps_the_light_of_overlapping_rings(
        driver, evaluate_cases, oversampling, posa, incl):
    # Where the rings of a warped thin disk fold on the sky, its light
    # is unbounded but its sum is not: the disk has the flux of its
    # rings, 2 pi h^2 of an exponential disk, however close to a fold
    # the points of the grid fall. That needs the area of the radii at
    # which its rings cross the lines of sight: with that of the exact
    # rings, a few points near a fold can add more light than the whole
    # disk has.
    rnodes = [float(r) for r in range(0, 62, 2)]
    properties = dict(
        xpos=0, ypos=0, rpt_a=1, rpt_s=5,
        posa=list(np.interp(rnodes, [0, 10, 30], posa)),
        incl=list(np.interp(rnodes, [0, 10, 30], incl)))
    case = image_case(
        driver,
        dict(type='pixel_brightness', size=[120, 120], step=[1, 1],
             oversampling=[oversampling, oversampling]),
        tilted=True, rnodes=rnodes)
    data, _ = evaluate_cases([case], properties)
    flux = data[0]['brightness'].data.sum()
    assert flux == pytest.approx(2 * np.pi * 5 ** 2, rel=1e-2)


@pytest.mark.parametrize('loose', [False, True])
def test_a_centre_that_is_not_a_number_gives_nan(driver, loose):
    # A centre that is not a number (e.g. of an expression out of its
    # range, if the parameters let one through) puts every point of the
    # disk in its first ring, of NaN light: it is seen (and no ring
    # beyond the last node is read), flat or loose and tilted
    from modelutils import group_plan
    case = spectral_cube_case(driver, loose=loose, tilted=loose)
    nodes = 12 if loose else 1
    params = dict(
        vsys=np.zeros(nodes), xpos=np.full(nodes, np.nan),
        ypos=np.zeros(nodes), posa=np.zeros(nodes), incl=np.full(nodes, 45),
        rpt_a=1, rpt_s=4, vpt_vt=100, dpt_a=10)
    if not loose:
        params = {k: v[0] if isinstance(v, np.ndarray) else v
                  for k, v in params.items()}
    plan = group_plan([case])
    assert np.all(np.isnan(plan.model_h(params)[0]['spectra'].data))


def test_an_azimuth_that_is_not_finite_selects_nothing(driver):
    # The selection by azimuth of a centre at an infinite angle selects
    # no point (its angles are wrapped without a loop: it ends)
    from modelutils import group_plan
    case = spectral_cube_case(driver, sptraits=dict(type='azrange'))
    params = dict(
        vsys=0, xpos=0, ypos=0, posa=0, incl=45, rpt_a=1, rpt_s=4,
        vpt_vt=100, dpt_a=10, spt_p=np.inf, spt_s=90)
    plan = group_plan([case])
    assert not np.any(plan.model_h(params)[0]['spectra'].data)
